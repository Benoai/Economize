"""
demo_gguf_and_sandbox.py — Verifies Pure-Python GGUF v3 binary header inspection, closed-form SVD
Orthogonal Procrustes cross-model subspace alignment, Windows x64 machine-code GGML fast-filter stub,
and the sub-millisecond filename-filtered Python bytecode sandbox.

Usage:
    python examples/demo_gguf_and_sandbox.py [--gguf /optional/path/to/model.gguf]
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), os.environ.get("ECONOMIZE_VENDOR_DIR", "")):
    if _p and Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from economize import (
    GGMLTensor,
    build_x64_prefix_filter_stub,
    evaluate_procrustes_alignment,
    parse_gguf_header,
    probe_python_function,
)


def _write_synthetic_gguf(path: Path) -> None:
    """Create a minimal spec-compliant GGUF v3 header with 1 Q4_K tensor for self-contained testing."""
    key = b"general.architecture"
    val = b"qwen4exp"
    tname = b"blk.0.ffn_gate_exps.weight"
    buf = bytearray()
    buf += struct.pack("<4sIQQ", b"GGUF", 3, 1, 1)
    buf += struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(val)) + val
    buf += struct.pack("<Q", len(tname)) + tname + struct.pack("<IQQQIQ", 3, 2048, 512, 8, 12, 0)
    buf += bytes(-len(buf) % 32)
    path.write_bytes(bytes(buf))


def main() -> None:
    parser = argparse.ArgumentParser(description="Economize White-Box GGUF, Procrustes & Sandbox Demo")
    parser.add_argument("--gguf", type=str, default="", help="Optional path to a real .gguf file to inspect.")
    args = parser.parse_args()

    # 1. Pure-Python GGUF v3 Header & Tensor Offset Inspection
    t0 = time.perf_counter()
    if args.gguf and Path(args.gguf).exists():
        gguf_info = parse_gguf_header(args.gguf)
        gguf_source = args.gguf
    else:
        with tempfile.TemporaryDirectory() as td:
            syn_p = Path(td) / "synthetic_test.gguf"
            _write_synthetic_gguf(syn_p)
            gguf_info = parse_gguf_header(syn_p)
            gguf_source = "synthetic_in_memory_gguf_v3"
    gguf_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Closed-Form SVD Orthogonal Procrustes Cross-Model Subspace Alignment
    # Simulate N=640 token hidden states across d=256 dimensions (or low-rank semantic manifold + orthogonal basis rotation)
    torch.manual_seed(42)
    d = 256
    n_total, n_train = 640, 512
    device = "cuda" if torch.cuda.is_available() else "cpu"
    q_rand, _ = torch.linalg.qr(torch.randn(d, d, device=device, dtype=torch.float64))
    q_rand = q_rand.float()
    latent = torch.randn(n_total, 64, device=device) @ torch.randn(64, d, device=device)
    h_teacher_all = latent + 0.03 * torch.randn(n_total, d, device=device)
    h_student_all = latent @ q_rand + 0.03 * torch.randn(n_total, d, device=device)
    proc_metrics = evaluate_procrustes_alignment(
        h_teacher_all[:n_train], h_student_all[:n_train], h_teacher_all[n_train:], h_student_all[n_train:]
    )

    # 3. Windows x64 Machine-Code Fast-Filter Stub Verification (if on Windows x64)
    x64_stub_verified = None
    if os.name == "nt":
        cb_type = C.CFUNCTYPE(C.c_bool, C.c_void_p, C.c_bool, C.c_void_p)
        hits = [0]

        def _py_target(ptr, ask, user):
            hits[0] += 1
            return True

        py_cb = cb_type(_py_target)
        stub_addr, _ = build_x64_prefix_filter_stub((b"ffn_", b"hc_m", b"hc_i", b"resu"))
        stub_fn = cb_type(stub_addr)
        fn_box = (C.c_void_p * 1)(C.cast(py_cb, C.c_void_p).value)

        t_skip = GGMLTensor()
        t_skip.name = b"blk.0.attn_q"
        t_hit = GGMLTensor()
        t_hit.name = b"ffn_moe_out-0"

        r_skip = bool(stub_fn(C.byref(t_skip), True, C.cast(fn_box, C.c_void_p)))
        r_hit = bool(stub_fn(C.byref(t_hit), True, C.cast(fn_box, C.c_void_p)))
        x64_stub_verified = (r_skip is False) and (r_hit is True) and (hits[0] == 1)
        if not x64_stub_verified:
            raise AssertionError("Windows x64 machine-code fast-filter stub check failed!")

    # 4. Sub-Millisecond Filename-Filtered Bytecode Sandbox Verification
    good_code = """
from collections import deque

def bfs_shortest_steps(grid: list[list[int]]) -> int:
    if not grid or not grid[0]:
        return 0
    q = deque([(0, 0, 0)])
    seen = {(0, 0)}
    R, C = len(grid), len(grid[0])
    while q:
        r, c, d = q.popleft()
        if r == R - 1 and c == C - 1:
            return d
        for nr, nc in ((r + 1, c), (r, c + 1), (r - 1, c), (r, c - 1)):
            if 0 <= nr < R and 0 <= nc < C and (nr, nc) not in seen and grid[nr][nc] == 0:
                seen.add((nr, nc))
                q.append((nr, nc, d + 1))
    return -1
"""
    loop_code = """
def broken_infinite_loop(nums: list[int]) -> int:
    i = 0
    while True:
        i += 1
    return i
"""
    ts0 = time.perf_counter()
    good_res = probe_python_function(good_code)
    good_ms = (time.perf_counter() - ts0) * 1000.0

    ts1 = time.perf_counter()
    loop_res = probe_python_function(loop_code)
    loop_ms = (time.perf_counter() - ts1) * 1000.0

    if not (good_res["syntax_ok"] and good_res["valid_probes"] == 5 and not good_res["timed_out"]):
        raise AssertionError(f"Expected 5/5 valid probes on good_code, got {good_res}")
    if not loop_res["timed_out"]:
        raise AssertionError(f"Expected infinite-loop timeout on loop_code, got {loop_res}")

    report = {
        "gguf_inspector": {
            "source": gguf_source,
            "parse_time_ms": round(gguf_ms, 3),
            "gguf_version": gguf_info["version"],
            "kv_count": gguf_info["kv_count"],
            "tensor_count": gguf_info["tensor_count"],
            "architecture": gguf_info["metadata"].get("general.architecture"),
            "sample_tensors": gguf_info["tensors"][:3],
        },
        "orthogonal_procrustes": {
            "raw_test_cosine": round(proc_metrics["raw_test_cosine"], 4),
            "aligned_test_cosine": round(proc_metrics["aligned_test_cosine"], 4),
            "orthogonality_fro_error": round(proc_metrics["orthogonality_fro_error"], 7),
        },
        "win64_machine_code_ggml_filter_verified": x64_stub_verified,
        "bytecode_sandbox": {
            "valid_deque_bfs_probes": f"{good_res['valid_probes']}/5",
            "valid_deque_bfs_ms": round(good_ms, 3),
            "fingerprint": good_res["fingerprint"],
            "infinite_loop_intercepted": loop_res["timed_out"],
            "infinite_loop_intercept_ms": round(loop_ms, 3),
        },
    }
    print("=== Economize GGUF Inspector, Procrustes & Sandbox Verification ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
