#!/usr/bin/env python3
"""Pack a tritspeed v2 Qwen4 GGUF's routed experts into experts_ts.bin, the file the Vulkan engine reads them from.

A tritspeed v2 GGUF (layout "split_gear_fused") stores each layer's 256 experts across up to three gear tensors per
projection, `blk.N.ffn_gate_up_exps.{tq1_0,lm9,lm16}` and `blk.N.ffn_down_exps.{...}`, plus `blk.N.ffn_exp_map`
(I16 [n_expert, 2]): row 0 places each expert's gate_up, row 1 its down, as (gear id << 12) | index in that gear's
tensor. The gear ids are named by the metadata `tritspeed.exp_map_gear_ids`.

experts_ts.bin puts each expert in one record (gate_up bytes, then down bytes, exactly as the GGUF stores them),
aligned to 4096 bytes so the engine reads it with one direct read. Layout, little-endian:

  header, 4096 bytes:
    0   magic "TFVTSPK1"           8   u32 version (1)
    12  u32 n_layers               16  u32 n_experts      20 u32 d_model      24 u32 d_ff     28 u32 align (4096)
    32  u64 index_off              40  u64 index_bytes    48 u64 data_off     56 u64 file_bytes
    64  f32 codebook_lm9[9]        100 f32 codebook_lm16[16]
    164 u32 rot_in_dim             168 u32 rot_mid_dim    172 u64 rot_in_off  180 u64 rot_mid_off
    188 u8  source_sig[32]  (sha256 of the GGUF's header, metadata and tensor table; ties the pack to its GGUF)
  index at index_off: n_layers * n_experts entries of 24 bytes, layer-major:
    u64 record offset, u32 gate_up bytes, u32 down bytes, u8 gate_up gear, u8 down gear, 6 bytes zero
    (gear: 0 tq1_0, 1 ts_lm9, 2 ts_lm16, 3 ts_ptq1_0, 4 ts_ptq2_0, as ts_gears.zig's Gear)
  rotation signs (i8, +1/-1) at rot_in_off and rot_mid_off, if the GGUF has them (offset 0 when it has not)
  records from data_off: gate_up rows (2*d_ff rows of d_model weights, in the GGUF's order: the gate rows,
    then the up rows), then down rows (d_model rows of d_ff weights), zero-padded to the alignment.

Usage:
  ts_pack.py <model.gguf> <out experts_ts.bin>      pack (writes <out>.tmp, then renames)
  ts_pack.py --check <model.gguf> <experts_ts.bin>  decode every record from both files and compare
  ts_pack.py --self-test <empty dir>                synthetic GGUF -> pack -> check; leaves files for ts_pack.zig
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys

import numpy as np

MAGIC = b"TFVTSPK1"
VERSION = 1
HEADER_BYTES = 4096
ALIGN = 4096
INDEX_ENTRY = 24

# The order is ts_gears.zig's Gear enum. ptq1_0 (one ternary plane) and ptq2_0 (two ternary planes) are the
# phone's main gears; tritspeed's own split-gear GGUFs name only tq1_0, lm9 and lm16 in exp_map_gear_ids.
GEARS = ("tq1_0", "lm9", "lm16", "ptq1_0", "ptq2_0")
GEAR_GGML_TYPE = {"tq1_0": 34, "lm9": 200, "lm16": 201, "ptq1_0": 203, "ptq2_0": 204}
GEAR_BLOCK = {"tq1_0": 54, "lm9": 106, "lm16": 130, "ptq1_0": 28, "ptq2_0": 56}
GEAR_QK = {"tq1_0": 256, "lm9": 256, "lm16": 256, "ptq1_0": 128, "ptq2_0": 128}

LM9_DEFAULT = np.array([-2.2515, -1.4738, -0.9171, -0.4424, 0.0, 0.4424, 0.9171, 1.4738, 2.2515], np.float32)
LM16_DEFAULT = np.array([-2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
                         0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6180, 2.0690, 2.7326], np.float32)

# ---------------------------------------------------------------- GGUF reading (v2 and v3)
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
# byte sizes of the plain types this tool reads besides the gears: F32, F16, I8, I16, I32
_PLAIN_BYTES = {0: 4, 1: 2, 24: 1, 25: 2, 26: 4}


class Gguf:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        f = self.f
        if f.read(4) != b"GGUF":
            raise SystemExit(f"REFUSE: {path} is not a GGUF")
        self.version, = struct.unpack("<I", f.read(4))
        if self.version not in (2, 3):
            raise SystemExit(f"REFUSE: GGUF version {self.version}")
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        self.kv = {}
        for _ in range(n_kv):
            k = self._str()
            t, = struct.unpack("<I", f.read(4))
            self.kv[k] = self._val(t)
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            nd, = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            t, off = struct.unpack("<IQ", f.read(12))
            self.tensors[name] = (tuple(dims), t, off)
        align = int(self.kv.get("general.alignment", 32))
        if align <= 0 or align & (align - 1):
            raise SystemExit(f"REFUSE: general.alignment {align} is not a positive power of two")
        meta_end = f.tell()
        self.data_off = (meta_end + align - 1) // align * align
        f.seek(0)
        self.sig = hashlib.sha256(f.read(meta_end)).digest()

    def _str(self):
        n, = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n).decode("utf-8")

    def _val(self, t):
        if t == 8:
            return self._str()
        if t == 9:
            et, n = struct.unpack("<IQ", self.f.read(12))
            return [self._val(et) for _ in range(n)]
        fmt = _SCALAR.get(t)
        if fmt is None:
            raise SystemExit(f"REFUSE: unknown GGUF value type {t}")
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]

    def nbytes(self, name):
        dims, t, _ = self.tensors[name]
        n = int(np.prod(dims))
        for g, gt in GEAR_GGML_TYPE.items():
            if t == gt:
                return n // GEAR_QK[g] * GEAR_BLOCK[g]
        if t in _PLAIN_BYTES:
            return n * _PLAIN_BYTES[t]
        raise SystemExit(f"REFUSE: {name} has ggml type {t}, which this tool does not size")

    def read(self, name, start=0, length=None):
        _, _, off = self.tensors[name]
        total = self.nbytes(name)
        length = total - start if length is None else length
        if start < 0 or start + length > total:
            raise SystemExit(f"REFUSE: read past the end of {name}")
        self.f.seek(self.data_off + off + start)
        b = self.f.read(length)
        if len(b) != length:
            raise SystemExit(f"REFUSE: {self.path} is truncated inside {name}")
        return b


# ---------------------------------------------------------------- gear decoders (match ts_gears.zig and the C refs)
def _half(b):
    return np.frombuffer(b, "<f2").astype(np.float32)


def _ptq_plane(a):
    """[nb, 28] ternary planes -> float32 [nb, 128] (tritspeed's ggml_ts_dequant_ptq1_0_block order)."""
    nb = a.shape[0]
    d = _half(a[:, 26:28].tobytes())[:, None]
    pow3 = np.array([1, 3, 9, 27, 81], np.uint8)

    def trits(qs, ndig):
        q = (qs[:, None, :] * pow3[None, :ndig, None]).astype(np.uint8)
        return (((q.astype(np.uint16) * 3) >> 8).astype(np.int16) - 1).astype(np.float32)
    t = np.concatenate([trits(a[:, 0:16], 5).reshape(nb, 80), trits(a[:, 16:24], 5).reshape(nb, 40),
                        trits(a[:, 24:26], 4).reshape(nb, 8)], axis=1)
    return t * d


def decode_blocks(gear, raw, cb9=LM9_DEFAULT, cb16=LM16_DEFAULT):
    """All blocks of `raw` (bytes, a whole number of blocks) -> float32 [n_blocks * qk]."""
    bs = GEAR_BLOCK[gear]
    a = np.frombuffer(raw, np.uint8).reshape(-1, bs)
    nb = a.shape[0]
    out = np.empty((nb, GEAR_QK[gear]), np.float32)
    if gear == "ptq1_0":
        out[:] = _ptq_plane(a)
    elif gear == "ptq2_0":
        out[:] = _ptq_plane(a[:, :28]) + _ptq_plane(a[:, 28:])  # plane 1, then plane 2 added, in float32
    elif gear == "tq1_0":
        d = _half(a[:, 52:54].tobytes())[:, None]
        pow3 = np.array([1, 3, 9, 27, 81], np.uint8)

        def trits(qs, ndig):
            q = (qs[:, None, :] * pow3[None, :ndig, None]).astype(np.uint8)  # wraps mod 256 as the C does
            return (((q.astype(np.uint16) * 3) >> 8).astype(np.int16) - 1).astype(np.float32)
        t0 = trits(a[:, 0:32], 5).reshape(nb, 160)
        t1 = trits(a[:, 32:48], 5).reshape(nb, 80)
        t2 = trits(a[:, 48:52], 4).reshape(nb, 16)
        out[:] = np.concatenate([t0, t1, t2], axis=1) * d
    elif gear == "lm9":
        d = _half(a[:, 104:106].tobytes())[:, None]
        qs = a[:, :96].copy().view("<u2").astype(np.uint32)

        def digits(w):
            ds = []
            for _ in range(5):
                p = w * 9
                ds.append(p >> 16)
                w = p & 0xFFFF
            return np.stack(ds, axis=1)  # [nb, 5, m]
        dg = np.concatenate([digits(qs[:, :32]).reshape(nb, 160), digits(qs[:, 32:48]).reshape(nb, 80)], axis=1)
        qh = a[:, 96:104]
        dg = np.concatenate([dg, (qh & 15).astype(np.uint32), (qh >> 4).astype(np.uint32)], axis=1)
        dg = np.where(dg < 9, dg, 4)
        out[:] = cb9[dg] * d
    elif gear == "lm16":
        d = _half(a[:, 128:130].tobytes())[:, None]
        b = a[:, :128].reshape(nb, 8, 16)
        idx = np.concatenate([(b & 15), (b >> 4)], axis=2).reshape(nb, 256)
        out[:] = cb16[idx] * d
    else:
        raise ValueError(gear)
    return out.reshape(-1)


# ---------------------------------------------------------------- packing
def gear_table(g):
    raw = g.kv.get("tritspeed.exp_map_gear_ids")
    if raw is None:
        raise SystemExit("REFUSE: no tritspeed.exp_map_gear_ids: not a tritspeed v2 split-gear GGUF")
    ids = json.loads(raw)
    table = {}
    for name, gid in ids.items():
        if name not in GEARS or not (0 <= int(gid) <= 7) or int(gid) in table:
            raise SystemExit(f"REFUSE: tritspeed.exp_map_gear_ids {raw!r}")
        table[int(gid)] = name
    return table


def codebooks(g):
    cb9 = np.asarray(g.kv.get("tritspeed.codebook.lm9", LM9_DEFAULT), np.float32)
    cb16 = np.asarray(g.kv.get("tritspeed.codebook.lm16", LM16_DEFAULT), np.float32)
    if cb9.shape != (9,) or cb16.shape != (16,) or not (np.isfinite(cb9).all() and np.isfinite(cb16).all()):
        raise SystemExit("REFUSE: bad tritspeed codebooks")
    return cb9, cb16


def plan(g):
    """[(layer, expert, (gu_gear, gu_tensor, gu_start, gu_len), (dn_gear, ...))] in layer-major order, and dims."""
    gids = gear_table(g)
    layers = sorted(int(k.split(".")[1]) for k in g.tensors if k.endswith(".ffn_exp_map"))
    if not layers or layers != list(range(len(layers))):
        raise SystemExit(f"REFUSE: expert maps for layers {layers[:5]}..., want 0..n-1")
    d_model = d_ff = n_exp = None
    out = []
    for li in layers:
        dims, t, _ = g.tensors[f"blk.{li}.ffn_exp_map"]
        if t != 25 or len(dims) != 2 or dims[1] != 2:
            raise SystemExit(f"REFUSE: blk.{li}.ffn_exp_map must be I16 [n_expert, 2], is type {t} dims {dims}")
        ne = dims[0]
        if n_exp is None:
            n_exp = ne
        elif ne != n_exp:
            raise SystemExit("REFUSE: expert count differs between layers")
        m = np.frombuffer(g.read(f"blk.{li}.ffn_exp_map"), "<i2").reshape(2, ne)
        per_proj = []
        for row, proj in ((0, "ffn_gate_up_exps"), (1, "ffn_down_exps")):
            ents = []
            for e in range(ne):
                code = int(m[row, e])
                if code < 0:
                    raise SystemExit(f"REFUSE: blk.{li}.ffn_exp_map[{row},{e}] = {code}")
                gear = gids.get((code >> 12) & 7)
                loc = code & 0xFFF
                name = f"blk.{li}.{proj}.{gear}"
                if gear is None or name not in g.tensors:
                    raise SystemExit(f"REFUSE: blk.{li}.ffn_exp_map[{row},{e}] names a missing gear tensor")
                tdims, tt, _ = g.tensors[name]
                if tt != GEAR_GGML_TYPE[gear] or len(tdims) != 3:
                    raise SystemExit(f"REFUSE: {name} is type {tt} dims {tdims}")
                if loc >= tdims[2]:
                    raise SystemExit(f"REFUSE: blk.{li}.ffn_exp_map[{row},{e}] index {loc} >= {tdims[2]}")
                if row == 0:
                    dm, two_ff = tdims[0], tdims[1]
                    if two_ff % 2:
                        raise SystemExit(f"REFUSE: {name} has an odd gate_up row count")
                    if d_model is None:
                        d_model, d_ff = dm, two_ff // 2
                        if d_model % 256 or d_ff % 256:
                            raise SystemExit(f"REFUSE: dims {d_model}x{d_ff} are not multiples of 256 (the engine needs that)")
                    if (dm, two_ff) != (d_model, 2 * d_ff):
                        raise SystemExit(f"REFUSE: {name} dims {tdims}")
                    rows, width = 2 * d_ff, d_model
                else:
                    if (tdims[0], tdims[1]) != (d_ff, d_model):
                        raise SystemExit(f"REFUSE: {name} dims {tdims}, want [{d_ff}, {d_model}, n]")
                    rows, width = d_model, d_ff
                if width % GEAR_QK[gear]:
                    raise SystemExit(f"REFUSE: {name} rows of {width} weights are not whole blocks")
                ln = rows * (width // GEAR_QK[gear]) * GEAR_BLOCK[gear]
                if g.nbytes(name) != tdims[2] * ln:
                    raise SystemExit(f"REFUSE: {name} size")
                ents.append((gear, name, loc * ln, ln))
            per_proj.append(ents)
        # every gear-tensor slot must be used exactly once per projection
        for ents in per_proj:
            seen = {}
            for gear, name, start, _ in ents:
                if (name, start) in seen:
                    raise SystemExit(f"REFUSE: {name} slot at byte {start} is mapped twice")
                seen[(name, start)] = 1
        for e in range(n_exp):
            out.append((li, e, per_proj[0][e], per_proj[1][e]))
    return out, len(layers), n_exp, d_model, d_ff


def _align(x):
    return (x + ALIGN - 1) // ALIGN * ALIGN


def signs(g, name, dim_key):
    if name not in g.tensors:
        return None
    dims, t, _ = g.tensors[name]
    if t not in (24, 0):
        raise SystemExit(f"REFUSE: {name} is type {t}; want I8 or F32 signs")
    raw = g.read(name)
    v = np.frombuffer(raw, np.int8) if t == 24 else np.frombuffer(raw, "<f4")
    if not np.all(np.abs(v) == 1):
        raise SystemExit(f"REFUSE: {name} holds values other than +1 and -1")
    want = g.kv.get(dim_key)
    if want is not None and int(want) != v.size:
        raise SystemExit(f"REFUSE: {name} has {v.size} signs, {dim_key} says {want}")
    return v.astype(np.int8)


def pack(gguf_path, out_path):
    g = Gguf(gguf_path)
    entries, n_layers, n_exp, d_model, d_ff = plan(g)
    cb9, cb16 = codebooks(g)
    rin = signs(g, "tritspeed.rot_in_signs", "tritspeed.rot_in_dim")
    rmid = signs(g, "tritspeed.rot_mid_signs", "tritspeed.rot_mid_dim")
    index_off = HEADER_BYTES
    index_bytes = len(entries) * INDEX_ENTRY
    pos = index_off + index_bytes
    rin_off = rmid_off = 0
    if rin is not None:
        rin_off, pos = pos, pos + rin.size
    if rmid is not None:
        rmid_off, pos = pos, pos + rmid.size
    data_off = _align(pos)
    index = bytearray()
    off = data_off
    for _, _, gu, dn in entries:
        index += struct.pack("<QIIBB6x", off, gu[3], dn[3], GEARS.index(gu[0]), GEARS.index(dn[0]))
        off += _align(gu[3] + dn[3])
    file_bytes = off
    hdr = bytearray(HEADER_BYTES)
    struct.pack_into("<8sIIIIII", hdr, 0, MAGIC, VERSION, n_layers, n_exp, d_model, d_ff, ALIGN)
    struct.pack_into("<QQQQ", hdr, 32, index_off, index_bytes, data_off, file_bytes)
    struct.pack_into("<9f", hdr, 64, *cb9.tolist())
    struct.pack_into("<16f", hdr, 100, *cb16.tolist())
    struct.pack_into("<IIQQ", hdr, 164, 0 if rin is None else rin.size, 0 if rmid is None else rmid.size,
                     rin_off, rmid_off)
    hdr[188:220] = g.sig
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(index)
        if rin is not None:
            f.write(rin.tobytes())
        if rmid is not None:
            f.write(rmid.tobytes())
        f.write(b"\0" * (data_off - f.tell()))
        for _, _, gu, dn in entries:
            rec = g.read(gu[1], gu[2], gu[3]) + g.read(dn[1], dn[2], dn[3])
            f.write(rec)
            f.write(b"\0" * (_align(len(rec)) - len(rec)))
        if f.tell() != file_bytes:
            raise SystemExit("REFUSE: internal size mismatch")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)
    pack_peel_sidecar(g, n_layers, n_exp, d_model, d_ff, os.path.join(os.path.dirname(os.path.abspath(out_path)), "peel_sidecar.bin"))
    print(f"[ts_pack] {n_layers} layers x {n_exp} experts, d_model {d_model}, d_ff {d_ff} -> {out_path} "
          f"({file_bytes / 2**30:.2f} GiB)")
    return entries


def pack_peel_sidecar(g, n_layers, n_exp, d_model, d_ff, out_path):
    """If the GGUF carries blk.{li}.ffn_{gate,up,down}_exps_lr_{a,b} (F16), emit TFTSPL1 peel_sidecar.bin."""
    active = []
    for li in range(n_layers):
        ga = f"blk.{li}.ffn_gate_exps_lr_a"
        if ga not in g.tensors:
            continue
        names = [
            f"blk.{li}.ffn_gate_exps_lr_a", f"blk.{li}.ffn_gate_exps_lr_b",
            f"blk.{li}.ffn_up_exps_lr_a",   f"blk.{li}.ffn_up_exps_lr_b",
            f"blk.{li}.ffn_down_exps_lr_a", f"blk.{li}.ffn_down_exps_lr_b",
        ]
        for nm in names:
            if nm not in g.tensors:
                raise SystemExit(f"REFUSE: incomplete peel tensors at layer {li}: missing {nm}")
            if g.tensors[nm][1] != 1:  # GGML_TYPE_F16
                raise SystemExit(f"REFUSE: {nm} type {g.tensors[nm][1]} != F16 (1)")
        dims_ga = g.tensors[ga][0]
        r, e_lr = int(dims_ga[1]), int(dims_ga[2])
        if int(dims_ga[0]) != d_model or r <= 0 or e_lr <= 0 or e_lr > n_exp:
            raise SystemExit(f"REFUSE: {ga} dims {dims_ga} invalid for d_model={d_model}, n_exp={n_exp}")
        active.append((li, r, e_lr, names))
    if not active:
        return None
    rotated = bool(g.kv.get("tritspeed.peel.rotated", True))
    p1_only = bool(g.kv.get("tritspeed.peel.1p_only", False))
    gids = gear_table(g) if p1_only else None
    # Vulkan shaders index peel buffers directly by eid in [0, n_exp), so expand 1p_only layers with zeros for 2p experts.
    flags = 1 if rotated else 0
    hdr = bytearray(64)
    struct.pack_into("<8sIIIIII", hdr, 0, b"TFTSPL1\x00", 1, n_layers, n_exp, d_model, d_ff, flags)
    tbl = bytearray(n_layers * 32)
    a_chunks, b_chunks = [], []
    a_off = b_off = 0
    for li, r, e_lr, names in active:
        if p1_only or e_lr != n_exp:
            if not p1_only:
                raise SystemExit(f"REFUSE: L{li} peel e_lr={e_lr} != n_exp={n_exp} without tritspeed.peel.1p_only")
            emap = np.frombuffer(g.read(f"blk.{li}.ffn_exp_map"), "<i2").reshape(2, n_exp)
            slot_to_eid = {}
            for e in range(n_exp):
                code = int(emap[0, e])
                if gids.get((code >> 12) & 7) in ("ptq1_0", "tq1_0"):
                    slot_to_eid[code & 0xFFF] = e
            def _expand(raw_b, rows, cols):
                src = np.frombuffer(raw_b, "<f2").reshape(e_lr, rows, cols)
                dst = np.zeros((n_exp, rows, cols), dtype="<f2")
                for sl, eid in slot_to_eid.items():
                    if sl < e_lr:
                        dst[eid] = src[sl]
                return dst.tobytes()
            ga_b = _expand(g.read(names[0]), r, d_model)
            gb_b = _expand(g.read(names[1]), d_ff, r)
            ua_b = _expand(g.read(names[2]), r, d_model)
            ub_b = _expand(g.read(names[3]), d_ff, r)
            da_b = _expand(g.read(names[4]), r, d_ff)
            db_b = _expand(g.read(names[5]), d_model, r)
            e_out = n_exp
        else:
            ga_b = g.read(names[0])
            gb_b = g.read(names[1])
            ua_b = g.read(names[2])
            ub_b = g.read(names[3])
            da_b = g.read(names[4])
            db_b = g.read(names[5])
            e_out = e_lr
        struct.pack_into("<IIQQQ", tbl, li * 32, r, e_out, a_off, b_off, 0)
        a_chunks.extend([ga_b, ua_b, da_b])
        b_chunks.extend([gb_b, ub_b, db_b])
        a_off += (len(ga_b) + len(ua_b) + len(da_b)) // 2
        b_off += (len(gb_b) + len(ub_b) + len(db_b)) // 2
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(tbl)
        for ch in a_chunks:
            f.write(ch)
        for ch in b_chunks:
            f.write(ch)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)
    print(f"[ts_pack] wrote {out_path} ({len(active)}/{n_layers} peeled layers, {(a_off + b_off) * 2 / 1e6:.2f} MB)")
    return out_path


def read_pack_header(f):
    hdr = f.read(HEADER_BYTES)
    magic, ver, nl, ne, dm, dff, al = struct.unpack_from("<8sIIIIII", hdr, 0)
    if magic != MAGIC or ver != VERSION:
        raise SystemExit("REFUSE: not an experts_ts.bin v1")
    index_off, index_bytes, data_off, file_bytes = struct.unpack_from("<QQQQ", hdr, 32)
    return dict(n_layers=nl, n_experts=ne, d_model=dm, d_ff=dff, align=al, index_off=index_off,
                index_bytes=index_bytes, data_off=data_off, file_bytes=file_bytes,
                cb9=np.array(struct.unpack_from("<9f", hdr, 64), np.float32),
                cb16=np.array(struct.unpack_from("<16f", hdr, 100), np.float32), sig=bytes(hdr[188:220]))


def check(gguf_path, pack_path, expected_out=None):
    """Decode every expert from the GGUF and from the pack; they must be identical. Optionally write the decoded
    floats (layer-major, gate_up then down per expert) for ts_pack.zig's test."""
    g = Gguf(gguf_path)
    entries, n_layers, n_exp, d_model, d_ff = plan(g)
    cb9, cb16 = codebooks(g)
    sink = open(expected_out, "wb") if expected_out else None
    with open(pack_path, "rb") as f:
        h = read_pack_header(f)
        if (h["n_layers"], h["n_experts"], h["d_model"], h["d_ff"]) != (n_layers, n_exp, d_model, d_ff):
            raise SystemExit("CHECK FAILED: dims")
        if h["sig"] != g.sig:
            raise SystemExit("CHECK FAILED: the pack was made from another GGUF")
        if os.fstat(f.fileno()).st_size != h["file_bytes"]:
            raise SystemExit("CHECK FAILED: file size")
        f.seek(h["index_off"])
        idx = f.read(h["index_bytes"])
        for i, (li, e, gu, dn) in enumerate(entries):
            off, gl, dl, gg, dg = struct.unpack_from("<QIIBB", idx, i * INDEX_ENTRY)
            if (gl, dl, GEARS[gg], GEARS[dg]) != (gu[3], dn[3], gu[0], dn[0]) or off % ALIGN:
                raise SystemExit(f"CHECK FAILED: index entry layer {li} expert {e}")
            f.seek(off)
            rec = f.read(gl + dl)
            a_gu = decode_blocks(gu[0], rec[:gl], h["cb9"], h["cb16"])
            a_dn = decode_blocks(dn[0], rec[gl:], h["cb9"], h["cb16"])
            b_gu = decode_blocks(gu[0], g.read(gu[1], gu[2], gu[3]), cb9, cb16)
            b_dn = decode_blocks(dn[0], g.read(dn[1], dn[2], dn[3]), cb9, cb16)
            if a_gu.tobytes() != b_gu.tobytes() or a_dn.tobytes() != b_dn.tobytes():
                raise SystemExit(f"CHECK FAILED: layer {li} expert {e} decodes differently")
            if sink:
                sink.write(a_gu.tobytes())
                sink.write(a_dn.tobytes())
    if sink:
        sink.close()
    print(f"[ts_pack] CHECK OK: {len(entries)} experts identical in the pack and the GGUF")


# ---------------------------------------------------------------- synthetic GGUF for the self-test
def _w_str(b, s):
    s = s.encode()
    b += struct.pack("<Q", len(s)) + s


def write_synth_gguf(path, n_layers=3, n_exp=8, d_model=512, d_ff=256, seed=7):
    rng = np.random.default_rng(seed)
    gear_ids = {g: i for i, g in enumerate(GEARS)}
    kvs = [("general.architecture", 8, "qwen4exp"), ("general.alignment", 4, 32),
           ("tritspeed.format_version", 4, 2), ("tritspeed.layout", 8, "split_gear_fused"),
           ("tritspeed.exp_map_gear_ids", 8, json.dumps(gear_ids)),
           ("tritspeed.rot_in_dim", 4, d_model), ("tritspeed.rot_mid_dim", 4, d_ff),
           ("tritspeed.codebook.lm9", 9, (6, (LM9_DEFAULT * 1.01).tolist()))]
    tensors = []  # (name, dims, type, bytes)
    for li in range(n_layers):
        gu_gear = rng.integers(0, len(GEARS), n_exp)
        dn_gear = rng.integers(0, len(GEARS), n_exp)
        gu_gear[:5] = [0, 1, 2, 3, 4]  # every gear present in every layer
        dn_gear[:5] = [4, 3, 0, 1, 2]
        emap = np.zeros((2, n_exp), np.int16)
        for row, (proj, gears, rows, width) in enumerate(
                (("ffn_gate_up_exps", gu_gear, 2 * d_ff, d_model), ("ffn_down_exps", dn_gear, d_model, d_ff))):
            for gi, gname in enumerate(GEARS):
                members = [e for e in range(n_exp) if gears[e] == gi]
                rng.shuffle(members)
                if not members:
                    continue
                per = rows * (width // GEAR_QK[gname]) * GEAR_BLOCK[gname]
                raw = bytearray(rng.integers(0, 256, per * len(members), dtype=np.uint8).tobytes())
                # finite fp16 scales in every block
                bs = GEAR_BLOCK[gname]
                scale_at = (26, 54) if gname == "ptq2_0" else (bs - 2,)
                for k in range(len(raw) // bs):
                    for so in scale_at:
                        raw[k * bs + so:k * bs + so + 2] = np.float16(rng.normal() * 0.01).tobytes()
                for loc, e in enumerate(members):
                    emap[row, e] = (gi << 12) | loc
                dims = (width, rows, len(members))
                tensors.append((f"blk.{li}.{proj}.{gname}", dims, GEAR_GGML_TYPE[gname], bytes(raw)))
        tensors.append((f"blk.{li}.ffn_exp_map", (n_exp, 2), 25, emap.tobytes()))
    tensors.append(("tritspeed.rot_in_signs", (d_model,), 24, rng.choice([-1, 1], d_model).astype(np.int8).tobytes()))
    tensors.append(("tritspeed.rot_mid_signs", (d_ff,), 24, rng.choice([-1, 1], d_ff).astype(np.int8).tobytes()))

    b = bytearray(b"GGUF") + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, t, v in kvs:
        _w_str(b, k)
        b += struct.pack("<I", t)
        if t == 8:
            _w_str(b, v)
        elif t == 4:
            b += struct.pack("<I", v)
        elif t == 9:
            et, items = v
            b += struct.pack("<IQ", et, len(items)) + struct.pack(f"<{len(items)}f", *items)
    off = 0
    offs = []
    for name, dims, t, raw in tensors:
        _w_str(b, name)
        b += struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", t, off)
        offs.append(off)
        off += (len(raw) + 31) // 32 * 32
    b += b"\0" * ((-len(b)) % 32)
    for (name, dims, t, raw), o in zip(tensors, offs):
        assert len(b) % 32 == 0
        b += raw + b"\0" * ((-len(raw)) % 32)
    with open(path, "wb") as f:
        f.write(b)


def self_test(d):
    os.makedirs(d, exist_ok=True)
    if os.listdir(d):
        raise SystemExit(f"REFUSE: {d} is not empty")
    gg = os.path.join(d, "synth.gguf")
    pk = os.path.join(d, "experts_ts.bin")
    write_synth_gguf(gg)
    pack(gg, pk)
    check(gg, pk, os.path.join(d, "expected.f32"))
    # a pack must refuse a GGUF that is not its own
    other = os.path.join(d, "other.gguf")
    write_synth_gguf(other, seed=8)
    try:
        check(other, pk)
    except SystemExit as e:
        if "another GGUF" not in str(e) and "decodes differently" not in str(e):
            raise
    else:
        raise SystemExit("SELF-TEST FAILED: a foreign GGUF passed the check")
    os.remove(other)
    # a duplicated map slot must refuse
    bad = os.path.join(d, "bad.gguf")
    write_synth_gguf(bad)
    g = Gguf(bad)
    _, _, off = g.tensors["blk.0.ffn_exp_map"]
    with open(bad, "r+b") as f:
        f.seek(g.data_off + off)
        first = f.read(2)
        f.write(first)  # expert 1's gate_up now points where expert 0's does
    try:
        plan(Gguf(bad))
    except SystemExit as e:
        if "mapped twice" not in str(e):
            raise
    else:
        raise SystemExit("SELF-TEST FAILED: a duplicated map slot was accepted")
    os.remove(bad)
    print("[ts_pack] SELF-TEST OK")


def main(argv):
    if len(argv) == 3 and argv[1] == "--self-test":
        self_test(argv[2])
    elif len(argv) == 4 and argv[1] == "--check":
        check(argv[2], argv[3])
    elif len(argv) == 3 and not argv[1].startswith("-"):
        pack(argv[1], argv[2])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
