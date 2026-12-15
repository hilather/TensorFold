#!/usr/bin/env python3
"""
Requantize Qwen4's FP8 n-gram PLE table (129 shards in model files 1..6) to 4-bit NVFP4
with groups of 16 per row, shrinking the checkpoint by ~9 GB (~47 GB -> ~38 GB).

Format written (matching vulkan_m1/ple_decode.zig and zig/src/families/qwen4/weights.zig):
  - ...ngram_embedding.shard_N.weight:       U8      [rows, 64] (two E2M1 nibbles/byte, low nibble first)
  - ...ngram_embedding.shard_N.weight_scale: F8_E4M3 [rows, 8]  (one scale per 16 values)
  - ...ngram_embedding.weight_scale_2:       F32     []         (global scalar scale; old weight_scale removed)

All non-PLE tensors in rewritten shards are copied byte-identically; shards without PLE tensors
(files 7..11) are left untouched. Writes an updated model.safetensors.index.json and prints
round-trip relative MSE/RMSE plus SHA-256 of every output file.

Does NOT upload anything anywhere.

Usage:
  python3 tools/requant_ngram_nvfp4.py <in_checkpoint_dir> <out_dir> [--mode mse|amax] [--block-rows 65536]
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
from pathlib import Path
import numpy as np

PLE_STEM = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
PLE_SHARD_RE = re.compile(r"^" + re.escape(PLE_STEM) + r"\.shard_(\d+)\.weight$")
PLE_OLD_SCALE = PLE_STEM + ".weight_scale"
PLE_NEW_SCALE2 = PLE_STEM + ".weight_scale_2"


def build_fp8_e4m3_lut_full() -> np.ndarray:
    """Exact FP8 E4M3 full 256-entry LUT (signed, matching vk_engine.zig fp8E4M3)."""
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 128) else 1.0
        e = (code >> 3) & 15
        m = code & 7
        if e == 15 and m == 7:
            lut[code] = np.nan
        elif e == 0:
            lut[code] = sign * (m / 512.0)
        else:
            lut[code] = sign * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return lut


FP8_FULL_LUT = build_fp8_e4m3_lut_full()
FP8_POS_LUT = FP8_FULL_LUT[:127].copy()  # codes 0..126, strictly increasing 0.0 .. 448.0
FP8_MIDS = 0.5 * (FP8_POS_LUT[:-1] + FP8_POS_LUT[1:])

FP4_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
FP4_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
E2M1_LUT = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=np.float32)


def round_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Exact round-to-nearest-even F32 -> BF16 (matches ple_decode.zig roundBf16 bit-for-bit)."""
    x32 = np.asarray(x, dtype=np.float32)
    bits = x32.view(np.uint32)
    nan_mask = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    nan_out = ((bits >> np.uint32(16)) | np.uint32(0x40)).astype(np.uint16)
    return np.where(nan_mask, nan_out, rounded)


def decode_nvfp4_to_bf16(w_u8: np.ndarray, sc_u8: np.ndarray, scale_2: np.float32) -> np.ndarray:
    """Reference NVFP4 -> BF16 decode matching ple_decode.zig decodeNvfp4Row bit-for-bit."""
    rows, half_w = w_u8.shape
    width = half_w * 2
    groups = width // 16
    assert sc_u8.shape == (rows, groups)
    gs = (FP8_FULL_LUT[sc_u8] * np.float32(scale_2)).astype(np.float32)  # [rows, groups]
    lo = (w_u8 & np.uint8(0x0F)).reshape(rows, groups, 8)
    hi = ((w_u8 >> np.uint8(4)) & np.uint8(0x0F)).reshape(rows, groups, 8)
    vals = np.empty((rows, groups, 16), dtype=np.float32)
    vals[:, :, 0::2] = E2M1_LUT[lo] * gs[:, :, None]
    vals[:, :, 1::2] = E2M1_LUT[hi] * gs[:, :, None]
    return round_bf16_u16(vals.reshape(rows, width))


def quantize_block_nvfp4(
    mat_f32: np.ndarray,
    gs: np.float32,
    mode: str = "mse",
    mse_radius: int = 12,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Quantize [R, W] f32 block (W % 16 == 0) using fixed global scale `gs`.
    mode="amax": fast amax/6 scale selection.
    mode="mse": sweeps candidate E4M3 scale codes around the amax/6 code (radius=12 covers ~25 nearby
                FP8 scales, or pass mse_radius=126 for full 126-code sweep) to minimize per-group MSE.
    Returns (w_u8[R, W//2], sc_u8[R, W//16], sum_sq_err, sum_sq_ref).
    """
    rows, width = mat_f32.shape
    assert width % 16 == 0
    groups = width // 16
    blocks = mat_f32.reshape(rows, groups, 16).astype(np.float32, copy=False)
    abs_blocks = np.abs(blocks)
    bmax = np.max(abs_blocks, axis=2)  # [R, G]
    six_gs = np.float32(6.0) * np.float32(gs)
    s_ideal = np.where(six_gs > 0.0, bmax / six_gs, np.float32(0.0))
    base_codes = np.searchsorted(FP8_MIDS, s_ideal, side="right").astype(np.int32)
    base_codes = np.clip(base_codes, 0, 126)

    if mode == "amax":
        best_codes = base_codes.astype(np.uint8)
    else:
        # Vectorized MSE search over candidate E4M3 codes (supports full 126-code sweep or local window)
        best_codes = base_codes.copy()
        best_err = np.full((rows, groups), np.inf, dtype=np.float32)
        if mse_radius >= 63:
            # Sweep all 127 finite positive E4M3 codes (codes 0..126)
            for code in range(127):
                denom = np.float32(FP8_POS_LUT[code]) * np.float32(gs)
                if denom == 0.0:
                    err = np.sum(blocks * blocks, axis=2)
                else:
                    inv = np.float32(1.0) / denom
                    mags = np.searchsorted(FP4_MIDS, abs_blocks * inv, side="right")
                    recon_abs = FP4_POS[mags] * denom
                    diff = abs_blocks - recon_abs
                    err = np.sum(diff * diff, axis=2)
                better = err < best_err
                best_err = np.where(better, err, best_err)
                best_codes = np.where(better, code, best_codes)
        else:
            for delta in range(-mse_radius, mse_radius + 1):
                cand = np.clip(base_codes + delta, 0, 126)
                denom = (FP8_POS_LUT[cand] * np.float32(gs)).astype(np.float32)
                safe_denom = np.where(denom > 0.0, denom, np.float32(1.0))
                inv = np.where(denom > 0.0, np.float32(1.0) / safe_denom, np.float32(0.0))
                mags = np.searchsorted(FP4_MIDS, abs_blocks * inv[:, :, None], side="right")
                recon_abs = FP4_POS[mags] * denom[:, :, None]
                diff = abs_blocks - recon_abs
                err = np.sum(diff * diff, axis=2)
                better = err < best_err
                best_err = np.where(better, err, best_err)
                best_codes = np.where(better, cand, best_codes)
        best_codes = best_codes.astype(np.uint8)

    denom = (FP8_POS_LUT[best_codes] * np.float32(gs)).astype(np.float32)
    safe_denom = np.where(denom > 0.0, denom, np.float32(1.0))
    inv = np.where(denom > 0.0, np.float32(1.0) / safe_denom, np.float32(0.0))
    scaled = blocks * inv[:, :, None]
    signs = (scaled < 0.0).astype(np.uint8) << np.uint8(3)
    mags = np.searchsorted(FP4_MIDS, np.abs(scaled), side="right").astype(np.uint8)
    nibbles = (signs | mags).reshape(rows, width)
    w_u8 = (nibbles[:, 0::2] | (nibbles[:, 1::2] << np.uint8(4))).astype(np.uint8)

    recon = np.where(signs != 0, -FP4_POS[mags], FP4_POS[mags]) * denom[:, :, None]
    diff = blocks - recon
    sum_sq_err = float(np.sum(diff.astype(np.float64) ** 2))
    sum_sq_ref = float(np.sum(blocks.astype(np.float64) ** 2))
    return w_u8, best_codes, sum_sq_err, sum_sq_ref


def read_safetensors_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        return 8 + hlen, hdr


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def copy_range(src_f, dst_f, start: int, length: int) -> None:
    src_f.seek(start)
    rem = length
    buf_sz = 4 * 1024 * 1024
    while rem > 0:
        chunk = src_f.read(min(buf_sz, rem))
        if not chunk:
            raise EOFError("Unexpected EOF copying tensor")
        dst_f.write(chunk)
        rem -= len(chunk)


def requantize_checkpoint(
    in_dir: Path,
    out_dir: Path,
    mode: str = "mse",
    mse_radius: int = 12,
    block_rows: int = 65536,
) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = in_dir / "model.safetensors.index.json"
    index_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index_data["weight_map"])

    if PLE_OLD_SCALE not in weight_map:
        raise RuntimeError(f"Expected FP8 PLE scale tensor {PLE_OLD_SCALE} in index")

    # Read old global FP8 scale
    scale_shard_path = in_dir / weight_map[PLE_OLD_SCALE]
    s_base, s_hdr = read_safetensors_header(scale_shard_path)
    s_info = s_hdr[PLE_OLD_SCALE]
    with open(scale_shard_path, "rb") as f:
        f.seek(s_base + s_info["data_offsets"][0])
        old_scale = np.float32(struct.unpack("<f", f.read(4))[0])

    # Identify shards containing any PLE tensor
    ple_shard_files = set()
    ple_tensors: list[tuple[str, str]] = []
    for tname, fname in weight_map.items():
        if PLE_SHARD_RE.match(tname):
            ple_shard_files.add(fname)
            ple_tensors.append((tname, fname))
        elif tname == PLE_OLD_SCALE:
            ple_shard_files.add(fname)
    ple_shard_files_sorted = sorted(ple_shard_files)
    print(f"Found {len(ple_tensors)} PLE shards across {len(ple_shard_files_sorted)} safetensors files; old FP8 scale={float(old_scale):.8g}")

    # Pass 1: find global max |x| across all PLE shards in bounded row blocks
    global_abs_max = 0.0
    for fname in ple_shard_files_sorted:
        fpath = in_dir / fname
        base, hdr = read_safetensors_header(fpath)
        with open(fpath, "rb") as f:
            for tname, info in hdr.items():
                if not PLE_SHARD_RE.match(tname):
                    continue
                if info["dtype"] != "F8_E4M3":
                    raise RuntimeError(f"Expected F8_E4M3 for {tname}, got {info['dtype']}")
                rows, width = info["shape"]
                off0 = base + info["data_offsets"][0]
                for r0 in range(0, rows, block_rows):
                    take = min(block_rows, rows - r0)
                    f.seek(off0 + r0 * width)
                    raw = np.frombuffer(f.read(take * width), dtype=np.uint8)
                    vals = np.abs(FP8_FULL_LUT[raw]) * abs(float(old_scale))
                    bmax = float(np.max(vals))
                    if bmax > global_abs_max:
                        global_abs_max = bmax

    global_scale_2 = np.float32(global_abs_max / (448.0 * 6.0) if global_abs_max > 0.0 else 1.0)
    print(f"Pass 1 complete ({time.time() - t0:.1f}s): global_abs_max={global_abs_max:.8g}, weight_scale_2={float(global_scale_2):.8g}")

    # Pass 2: rewrite only the safetensors files touching PLE, preserving all other tensors byte-identical
    total_sq_err = 0.0
    total_sq_ref = 0.0
    new_weight_map = dict(weight_map)
    scale_shard_name = weight_map[PLE_OLD_SCALE]
    del new_weight_map[PLE_OLD_SCALE]
    new_weight_map[PLE_NEW_SCALE2] = scale_shard_name

    output_hashes: dict[str, tuple[int, str]] = {}

    for fname in ple_shard_files_sorted:
        in_path = in_dir / fname
        out_path = out_dir / fname
        base, hdr = read_safetensors_header(in_path)

        # Plan output tensor layout
        out_hdr = {}
        if "__metadata__" in hdr:
            out_hdr["__metadata__"] = dict(hdr["__metadata__"])
        plan = []  # (kind, name, src_info, rows, width)
        cur_off = 0
        for tname, info in hdr.items():
            if tname == "__metadata__":
                continue
            if tname == PLE_OLD_SCALE:
                out_hdr[PLE_NEW_SCALE2] = {"dtype": "F32", "shape": [], "data_offsets": [cur_off, cur_off + 4]}
                plan.append(("scale2", PLE_NEW_SCALE2, None, 0, 0))
                cur_off += 4
            elif PLE_SHARD_RE.match(tname):
                rows, width = info["shape"]
                if width % 16 != 0:
                    raise RuntimeError(f"PLE width {width} not divisible by 16")
                w_bytes = rows * (width // 2)
                s_bytes = rows * (width // 16)
                scale_name = tname[: -len(".weight")] + ".weight_scale"
                out_hdr[tname] = {"dtype": "U8", "shape": [rows, width // 2], "data_offsets": [cur_off, cur_off + w_bytes]}
                cur_off += w_bytes
                out_hdr[scale_name] = {"dtype": "F8_E4M3", "shape": [rows, width // 16], "data_offsets": [cur_off, cur_off + s_bytes]}
                cur_off += s_bytes
                new_weight_map[tname] = fname
                new_weight_map[scale_name] = fname
                plan.append(("ple", tname, info, rows, width))
            else:
                o0, o1 = info["data_offsets"]
                nbytes = o1 - o0
                out_hdr[tname] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [cur_off, cur_off + nbytes]}
                cur_off += nbytes
                plan.append(("copy", tname, info, 0, 0))

        hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        hdr_bytes += b" " * pad

        with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
            fout.write(struct.pack("<Q", len(hdr_bytes)))
            fout.write(hdr_bytes)
            for kind, tname, info, rows, width in plan:
                if kind == "scale2":
                    fout.write(struct.pack("<f", float(global_scale_2)))
                elif kind == "copy":
                    o0, o1 = info["data_offsets"]
                    copy_range(fin, fout, base + o0, o1 - o0)
                elif kind == "ple":
                    off0 = base + info["data_offsets"][0]
                    # Write w_u8 first in row blocks, collecting sc_u8 (only ~10 MB per 1.25M-row shard)
                    sc_parts = []
                    for r0 in range(0, rows, block_rows):
                        take = min(block_rows, rows - r0)
                        fin.seek(off0 + r0 * width)
                        raw = np.frombuffer(fin.read(take * width), dtype=np.uint8).reshape(take, width)
                        f32 = (FP8_FULL_LUT[raw] * old_scale).astype(np.float32)
                        w_u8, sc_u8, sq_err, sq_ref = quantize_block_nvfp4(f32, global_scale_2, mode=mode, mse_radius=mse_radius)
                        total_sq_err += sq_err
                        total_sq_ref += sq_ref
                        fout.write(w_u8.tobytes())
                        sc_parts.append(sc_u8)
                    for sc_u8 in sc_parts:
                        fout.write(sc_u8.tobytes())

        digest = sha256_file(out_path)
        size = out_path.stat().st_size
        output_hashes[fname] = (size, digest)
        print(f"Wrote {fname}: {size} bytes, sha256={digest}")

    new_index = dict(index_data)
    new_index["weight_map"] = new_weight_map
    out_idx_path = out_dir / "model.safetensors.index.json"
    out_idx_path.write_text(json.dumps(new_index, indent=2) + "\n", encoding="utf-8")
    idx_sha = sha256_file(out_idx_path)
    idx_sz = out_idx_path.stat().st_size
    output_hashes["model.safetensors.index.json"] = (idx_sz, idx_sha)
    print(f"Wrote model.safetensors.index.json: {idx_sz} bytes, sha256={idx_sha}")

    rel_mse = total_sq_err / max(total_sq_ref, 1e-30)
    rel_rmse = float(np.sqrt(rel_mse))
    print(f"DONE in {time.time() - t0:.1f}s | relative MSE={rel_mse:.6e} | relative RMSE={rel_rmse:.6f}")
    return {
        "global_scale_2": float(global_scale_2),
        "rel_mse": rel_mse,
        "rel_rmse": rel_rmse,
        "outputs": output_hashes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Requantize Qwen4 FP8 PLE n-gram table to 4-bit NVFP4")
    ap.add_argument("in_dir", type=Path, help="Input checkpoint directory")
    ap.add_argument("out_dir", type=Path, help="Output directory for rewritten shards + index")
    ap.add_argument("--mode", choices=["mse", "amax"], default="mse", help="Scale selection mode (default: mse)")
    ap.add_argument("--mse-radius", type=int, default=12, help="Half-width of E4M3 scale sweep around amax/6 (use 126 for full sweep)")
    ap.add_argument("--block-rows", type=int, default=65536, help="Rows processed per block")
    args = ap.parse_args()
    requantize_checkpoint(args.in_dir, args.out_dir, mode=args.mode, mse_radius=args.mse_radius, block_rows=args.block_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
