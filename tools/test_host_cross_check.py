#!/usr/bin/env python3
"""
Host cross-check test suite for the Cinder TensorFold engine fork:
  1. Thinking template test against Qwen4's actual chat_template.jinja
     (off / low / high / xhigh, invalid effort fallback, preserve_thinking=false)
  2. DRY Python reference vs Zig dry.zig on 20 diverse token sequences
  3. 4-bit NVFP4 PLE Python reference vs Zig ple_decode.zig on random [1024, 128] F32 block
     (100% bit-identical BF16 across all 131,072 elements)
  4. End-to-end synthetic safetensors checkpoint requantize + Zig Checkpoint.open +
     detectFormatAndScale (.nvfp4) + lookupPleRow bit-identical check
"""
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import requant_ngram_nvfp4 as req  # noqa: E402


def find_zig() -> str:
    if os.environ.get("ZIG"):
        return os.environ["ZIG"]
    p = shutil.which("zig")
    if p:
        return p
    out = subprocess.check_output(["mise", "where", "zig@0.17.0"], text=True).strip()
    return os.path.join(out, "zig")


def build_host_verify(zig: str, out_bin: Path) -> None:
    cmd = [
        zig, "build-exe",
        "-OReleaseSafe",
        "-lc",
        f"-femit-bin={out_bin}",
        "--dep", "qwen4",
        "--dep", "core",
        "--dep", "tokenizer",
        "--dep", "template",
        "--dep", "sys",
        "-Mroot=vulkan_m1/host_verify.zig",
        "--dep", "core", "--dep", "hybrid_ngram", "--dep", "sys",
        "-Mqwen4=zig/qwen4_family.zig",
        "-Mhybrid_ngram=zig/src/families/flashnext/ngram_geometry.zig",
        "--dep", "checkpoint_eos",
        "-Mtokenizer=zig/src/core/tokenizer/tokenizer.zig",
        "-Mcheckpoint_eos=zig/src/core/tokenizer/eos.zig",
        "--dep", "sys",
        "-Mtemplate=zig/src/core/template/template.zig",
        "--dep", "bf16_round", "--dep", "sys", "--dep", "profile", "--dep", "save_guard", "--dep", "checkpoint_config",
        "-Mcore=zig/src/core/root.zig",
        "-Mbf16_round=zig/src/core/bf16_round.zig",
        "-Msys=zig/src/platform/sys.zig",
        "-Mprofile=zig/src/core/profile.zig",
        "-Msave_guard=zig/src/core/save_guard.zig",
        "-Mcheckpoint_config=zig/src/core/checkpoint_config.zig",
    ]
    subprocess.check_call(cmd, cwd=REPO)


# ---------- 1. Thinking template test ----------
def test_thinking_template(bin_path: Path, tmp: Path) -> None:
    print("=== [1/4] Thinking template host test (real Qwen4 chat_template.jinja) ===")
    rev = "839340506dfd6c3dbfe0c9fdee2cc3704e011528"
    repo_id = "yanauto/Qwen4-35B-A3B-Heretic-NVFP4"
    cache_dir = Path("/tmp/cinder-test-qwen4-tpl")
    cache_dir.mkdir(exist_ok=True)
    tpl_path = cache_dir / "chat_template.jinja"
    tok_cfg_path = cache_dir / "tokenizer_config.json"

    for fname, dest in [("tokenizer-compat/chat_template.jinja", tpl_path), ("tokenizer_config.json", tok_cfg_path)]:
        if not dest.exists():
            url = f"https://huggingface.co/{repo_id}/resolve/{rev}/{fname}"
            urllib.request.urlretrieve(url, dest)

    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    specials = {
        "bos_token": tok_cfg.get("bos_token") or "",
        "eos_token": tok_cfg.get("eos_token") or "<|im_end|>",
    }
    specials_path = tmp / "specials.json"
    specials_path.write_text(json.dumps(specials), encoding="utf-8")

    # Multi-turn history with an old reasoning_content that MUST be dropped (preserve_thinking=false)
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "reasoning_content": "OLD_SECRET_THOUGHT_MUST_NOT_APPEAR", "content": "First answer."},
        {"role": "user", "content": "Second question"},
    ]
    msgs_path = tmp / "messages.json"
    msgs_path.write_text(json.dumps(messages), encoding="utf-8")

    rendered = {}
    for effort in ("off", "low", "high", "xhigh", "invalid_value"):
        res = subprocess.run(
            [str(bin_path), "think", str(tpl_path), str(specials_path), str(msgs_path), effort],
            capture_output=True, text=True, check=True,
        )
        rendered[effort] = res.stdout

    # preserve_thinking=false must strip OLD_SECRET_THOUGHT_MUST_NOT_APPEAR at EVERY effort level
    for effort, txt in rendered.items():
        assert "OLD_SECRET_THOUGHT_MUST_NOT_APPEAR" not in txt, f"old reasoning leaked at {effort}"
        assert "First answer." in txt and "Second question" in txt, f"missing turns at {effort}"

    # Invalid effort must fall back identically to 'off'
    assert rendered["invalid_value"] == rendered["off"], "invalid effort did not fall back to off"

    # 'off' ends with empty <think>\n\n</think>\n\n (thinking suppressed), whereas low/high/xhigh open <think>
    assert rendered["off"].rstrip().endswith("</think>"), f"off did not close think block: {rendered['off'][-80:]!r}"
    for lvl in ("low", "high", "xhigh"):
        assert rendered[lvl] != rendered["off"], f"{lvl} matched off!"
        assert "<think>" in rendered[lvl][-120:], f"{lvl} missing <think> opener: {rendered[lvl][-120:]!r}"
        assert not rendered[lvl].rstrip().endswith("</think>"), f"{lvl} closed think block early!"
        # Effort token / instruction differs between low, high, xhigh
    assert len({rendered["low"], rendered["high"], rendered["xhigh"]}) == 3, (
        f"low/high/xhigh prompts not distinct!\nlow={rendered['low'][-100:]!r}\nhigh={rendered['high'][-100:]!r}\nxhigh={rendered['xhigh'][-100:]!r}"
    )
    print("  PASS: off/low/high/xhigh distinct, invalid->off fallback verified, preserve_thinking=false verified")


# ---------- 2. DRY Python reference vs Zig dry.zig on 20 sequences ----------
def python_dry_reference(history, breakers, mult, base, allowed, last_n):
    if mult <= 0.0 or not math.isfinite(mult) or base < 1.0 or allowed < 1 or last_n == 0:
        return []
    win = history[-min(len(history), last_n, 4096):]
    if len(win) < allowed + 1:
        return []
    brk_set = set(breakers)
    if win[-1] in brk_set:
        return []

    # Max breaker-free suffix length ending at win[-1]
    max_pat = 0
    for k in range(len(win)):
        if win[len(win) - 1 - k] in brk_set:
            break
        max_pat += 1
    if max_pat < allowed:
        return []

    cand_max_len = {}
    # Naive O(N^2) exact reference: for every earlier end index `pos` in 0..len(win)-2
    for pos in range(len(win) - 1):
        cand = win[pos + 1]
        if cand in brk_set:
            continue
        mlen = 0
        while mlen < max_pat and (pos - mlen) >= 0 and win[pos - mlen] == win[len(win) - 1 - mlen]:
            mlen += 1
        if mlen >= allowed:
            prev = cand_max_len.get(cand, 0)
            if mlen > prev:
                cand_max_len[cand] = mlen

    if not cand_max_len:
        return []

    items = []
    for tid, mlen in cand_max_len.items():
        raw = float(mult) * (float(base) ** (mlen - allowed))
        pen = 1.0e6 if (not math.isfinite(raw) or raw > 1.0e6) else float(np.float32(raw))
        items.append((tid, pen))

    if len(items) > 64:
        items.sort(key=lambda x: (-x[1], x[0]))
        items = items[:64]
    items.sort(key=lambda x: x[0])
    return items


def test_dry_20_sequences(bin_path: Path) -> None:
    print("=== [2/4] DRY Python-reference vs Zig dry.zig (20 sequences) ===")
    rng = random.Random(20261214)
    cases = [
        # (mult, base, allowed, last_n, breakers, tokens)
        (0.0, 1.75, 8, 1024, [10], [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8]),
        (0.70, 1.75, 8, 1024, [10], [1, 2, 3, 4, 5, 6, 7, 8, 99, 1, 2, 3, 4, 5, 6, 7, 8]),
        (0.70, 1.75, 4, 1024, [10], [5, 6, 7, 8, 99, 5, 6, 7, 8, 100, 5, 6, 7, 8]),
        (0.70, 1.75, 3, 1024, [7], [5, 6, 7, 8, 99, 5, 6, 7, 8]),  # breaker inside suffix
        (0.70, 1.75, 3, 1024, [8], [5, 6, 7, 8, 99, 5, 6, 7, 8]),  # breaker at very end
        (0.70, 1.75, 3, 1024, [99], [5, 6, 7, 8, 99, 5, 6, 7, 8]), # candidate is a breaker
        (0.70, 1.75, 2, 1024, [], [42] * 30),                      # overlapping identical tokens
        (0.80, 1.75, 2, 1024, [], [1, 2] * 40),                    # periodic ababab -> high exponent + clamp
        (1.00, 2.00, 2, 1024, [], [7] * 60),                       # penalty overflow clamp to 1e6
        (0.70, 1.75, 8, 12, [], [1, 2, 3, 4, 5, 6, 7, 8, 99, 50, 51, 52, 1, 2, 3, 4, 5, 6, 7, 8]),  # last_n cutoff
        (0.70, 1.75, 1, 1024, [], [x for i in range(80) for x in (999, 1000 + i)] + [999]),          # >64 candidates cap
        (0.50, 1.50, 5, 512, [0, 1], [2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5, 6, 9, 2, 3, 4, 5, 6]),
    ]
    # Add 8 randomized stress sequences with repeated n-grams & breakers
    for idx in range(8):
        vocab = 6 + idx
        seq = [rng.randint(1, vocab) for _ in range(120 + idx * 35)]
        # Plant a couple of repeats of length 4..10
        pat = seq[-8:]
        seq = seq[:-8] + pat + [500 + idx] + seq[-20:-8] + pat
        breakers = [1, 2] if idx % 2 == 0 else [vocab]
        cases.append((0.70, 1.75, 3 + (idx % 5), 256 + idx * 64, breakers, seq))

    assert len(cases) == 20
    for idx, (mult, base, allowed, last_n, breakers, tokens) in enumerate(cases):
        ref = python_dry_reference(tokens, breakers, mult, base, allowed, last_n)
        brk_csv = ",".join(map(str, breakers)) if breakers else "-"
        tok_csv = ",".join(map(str, tokens)) if tokens else "-"
        res = subprocess.run(
            [str(bin_path), "dry", str(mult), str(base), str(allowed), str(last_n), brk_csv, tok_csv],
            capture_output=True, text=True, check=True,
        )
        got = []
        for line in res.stdout.strip().splitlines():
            if not line:
                continue
            tid_s, pen_s = line.split(":")
            got.append((int(tid_s), float(pen_s)))

        assert len(got) == len(ref), f"seq {idx}: count mismatch got={len(got)} ref={len(ref)}"
        for (gt, gp), (rt, rp) in zip(got, ref):
            assert gt == rt, f"seq {idx}: token mismatch got={gt} ref={rt}"
            tol = max(1e-4, abs(rp) * 1e-5)
            assert abs(gp - rp) <= tol, f"seq {idx} tok {gt}: penalty mismatch got={gp} ref={rp}"
    print("  PASS: 20/20 sequences matched Python reference exactly")


# ---------- 3. 4-bit PLE Python vs Zig on random [1024, 128] F32 block ----------
def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even matching ple_decode.roundBf16."""
    bits = arr.astype(np.float32).view(np.uint32)
    is_nan = (bits & np.uint32(0x7FFF_FFFF)) > np.uint32(0x7F80_0000)
    rounded = ((bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    nan_out = ((bits >> np.uint32(16)) | np.uint32(0x40)).astype(np.uint16)
    return np.where(is_nan, nan_out, rounded)


def test_ple_4bit_bit_identical(bin_path: Path, tmp: Path) -> None:
    print("=== [3/4] 4-bit NVFP4 PLE Python vs Zig bit-identical BF16 test ([1024, 128]) ===")
    rng = np.random.default_rng(42)
    x = rng.normal(loc=0.0, scale=0.35, size=(1024, 128)).astype(np.float32)
    # Include edge values: zeros, negatives, larger outliers
    x[0, :] = 0.0
    x[1, :16] = np.linspace(-3.0, 3.0, 16, dtype=np.float32)

    amax = float(np.max(np.abs(x)))
    scale_2 = np.float32(amax / (6.0 * 448.0))
    packed, scales, sse, ssr = req.quantize_block_nvfp4(x, scale_2, mode="mse")
    py_bf16 = req.decode_nvfp4_to_bf16(packed, scales, scale_2)

    q4_path = tmp / "ple_q4.bin"
    sc_path = tmp / "ple_sc.bin"
    out_path = tmp / "ple_zig_bf16.bin"
    q4_path.write_bytes(packed.tobytes())
    sc_path.write_bytes(scales.tobytes())

    subprocess.check_call([
        str(bin_path), "ple-decode", str(q4_path), str(sc_path), f"{float(scale_2):.10e}", "1024", str(out_path)
    ])
    zig_bf16 = np.frombuffer(out_path.read_bytes(), dtype=np.uint16).reshape(1024, 128)
    mismatches = int(np.sum(py_bf16 != zig_bf16))
    assert mismatches == 0, f"BF16 mismatch count: {mismatches}"
    rel_rmse = math.sqrt(sse / ssr)
    print(f"  PASS: 131,072/131,072 BF16 values bit-identical (quantization rel_rmse={rel_rmse:.4f})")


# ---------- 4. End-to-end synthetic safetensors checkpoint requantize + Zig reader ----------
def write_safetensors(path: Path, tensors: dict) -> None:
    header = {}
    body = bytearray()
    for name, (dtype, shape, raw_bytes) in tensors.items():
        start = len(body)
        body.extend(raw_bytes)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(body)]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(body)


def test_requant_script_end_to_end(bin_path: Path, tmp: Path) -> None:
    print("=== [4/4] Requantize script synthetic checkpoint + Zig Checkpoint.open + lookupPleRow ===")
    in_dir = tmp / "in_ckpt"
    out_dir = tmp / "out_ckpt"
    in_dir.mkdir()

    rng = np.random.default_rng(99)
    # Build synthetic FP8 PLE shards (2 shards of 64 rows x 128 cols) + non-PLE BF16 tensor
    stem = req.PLE_STEM
    s0_fp8 = rng.integers(0, 255, size=(64, 128), dtype=np.uint8)
    # Avoid FP8 NaN codes 0x7F and 0xFF
    s0_fp8 = np.where((s0_fp8 & 0x7F) == 0x7F, np.uint8(0x7E), s0_fp8)
    s1_fp8 = rng.integers(0, 255, size=(64, 128), dtype=np.uint8)
    s1_fp8 = np.where((s1_fp8 & 0x7F) == 0x7F, np.uint8(0x7E), s1_fp8)
    w_scale = np.array(0.025, dtype=np.float32)
    other_w = rng.integers(0, 65535, size=(32, 32), dtype=np.uint16)

    shard_file = "model-00001-of-00001.safetensors"
    write_safetensors(in_dir / shard_file, {
        f"{stem}.shard_0.weight": ("F8_E4M3", [64, 128], s0_fp8.tobytes()),
        f"{stem}.shard_1.weight": ("F8_E4M3", [64, 128], s1_fp8.tobytes()),
        f"{stem}.weight_scale": ("F32", [], w_scale.tobytes()),
        "model.language_model.norm.weight": ("BF16", [32, 32], other_w.tobytes()),
    })
    index = {
        "metadata": {"total_size": 0},
        "weight_map": {
            f"{stem}.shard_0.weight": shard_file,
            f"{stem}.shard_1.weight": shard_file,
            f"{stem}.weight_scale": shard_file,
            "model.language_model.norm.weight": shard_file,
        },
    }
    (in_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    # Run tools/requant_ngram_nvfp4.py
    subprocess.check_call([
        sys.executable, str(REPO / "tools" / "requant_ngram_nvfp4.py"),
        str(in_dir), str(out_dir), "--mode", "mse", "--block-rows", "32",
    ])

    # Verify updated index JSON and non-PLE tensor byte-identity
    out_index = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = out_index["weight_map"]
    assert f"{stem}.weight_scale" not in wm, "old FP8 weight_scale still in weight_map"
    assert f"{stem}.weight_scale_2" in wm, "weight_scale_2 missing from weight_map"
    assert f"{stem}.shard_0.weight_scale" in wm, "shard_0.weight_scale missing"
    assert f"{stem}.shard_1.weight_scale" in wm, "shard_1.weight_scale missing"

    data_off, hdr = req.read_safetensors_header(out_dir / shard_file)
    assert hdr[f"{stem}.shard_0.weight"]["dtype"] == "U8"
    assert hdr[f"{stem}.shard_0.weight"]["shape"] == [64, 64]
    assert hdr[f"{stem}.shard_0.weight_scale"]["dtype"] == "F8_E4M3"
    assert hdr[f"{stem}.shard_0.weight_scale"]["shape"] == [64, 8]
    assert hdr[f"{stem}.weight_scale_2"]["dtype"] == "F32"

    # Non-PLE tensor must be byte-identical
    o0, o1 = hdr["model.language_model.norm.weight"]["data_offsets"]
    with open(out_dir / shard_file, "rb") as f:
        f.seek(data_off + o0)
        copied_other = f.read(o1 - o0)
    assert copied_other == other_w.tobytes(), "non-PLE tensor was altered!"

    # Verify Zig Reader + ple_decode.detectFormatAndScale + lookupPleRow across both shards
    rows_to_check = [0, 1, 31, 63, 64, 65, 100, 127]
    zig_out = tmp / "ckpt_rows_bf16.bin"
    res = subprocess.run([
        str(bin_path), "ple-checkpoint", str(out_dir), stem, "128",
        ",".join(map(str, rows_to_check)), str(zig_out),
    ], capture_output=True, text=True, check=True)
    assert "format=nvfp4" in res.stdout, f"Zig did not detect nvfp4: {res.stdout!r}"

    # Reconstruct expected BF16 in Python from the written safetensors
    with open(out_dir / shard_file, "rb") as f:
        def read_t(name):
            a, b = hdr[name]["data_offsets"]
            f.seek(data_off + a)
            return f.read(b - a)
        sc2 = np.frombuffer(read_t(f"{stem}.weight_scale_2"), dtype=np.float32)[0]
        q4_all = np.vstack([
            np.frombuffer(read_t(f"{stem}.shard_0.weight"), dtype=np.uint8).reshape(64, 64),
            np.frombuffer(read_t(f"{stem}.shard_1.weight"), dtype=np.uint8).reshape(64, 64),
        ])
        sc_all = np.vstack([
            np.frombuffer(read_t(f"{stem}.shard_0.weight_scale"), dtype=np.uint8).reshape(64, 8),
            np.frombuffer(read_t(f"{stem}.shard_1.weight_scale"), dtype=np.uint8).reshape(64, 8),
        ])
    py_rows = req.decode_nvfp4_to_bf16(q4_all[rows_to_check], sc_all[rows_to_check], sc2)
    zig_rows = np.frombuffer(zig_out.read_bytes(), dtype=np.uint16).reshape(len(rows_to_check), 128)
    assert np.array_equal(py_rows, zig_rows), "Zig checkpoint lookupPleRow did not match Python decode!"
    print("  PASS: synthetic FP8->NVFP4 checkpoint requantized, non-PLE byte-identical, Zig auto-detected nvfp4 & matched bit-for-bit")


def main() -> None:
    zig = find_zig()
    with tempfile.TemporaryDirectory(prefix="cinder-host-verify-") as td:
        tmp = Path(td)
        bin_path = tmp / "host_verify"
        print(f"Building host_verify with {zig}...")
        build_host_verify(zig, bin_path)
        test_thinking_template(bin_path, tmp)
        test_dry_20_sequences(bin_path)
        test_ple_4bit_bit_identical(bin_path, tmp)
        test_requant_script_end_to_end(bin_path, tmp)
    print("\nALL 4 ENGINE HOST CROSS-CHECK SUITES PASSED!")


if __name__ == "__main__":
    main()
