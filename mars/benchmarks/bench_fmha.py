#!/usr/bin/env python3
"""bench_fmha — GPU attention 吞吐基准（委派路径 vs 直调 vs SDPA）。

口径（mars-hpcc-github §6A.15）：
  - 第一基线 = SDK 同口径算子库：本项目的 GPU attention 委派目标 flash_attn
    （flash-attention-mars，FA2 2.6.3）——xformers 委派路径与其同 kernel，
    对照口径 = flash_attn 直调（委派开销应近零）。
  - 基线不是上限：记录绝对值（TFLOPS）+ 测试条件（卡/负载/dtype/shape/迭代）。
  - torch SDPA 作跨口径参照（hcPyTorch math/flash 路径）。

用法：
  python mars/benchmarks/bench_fmha.py --json-out mars/benchmarks/data/fmha.json
环境变量：HPCC_PATH（必需）、CUDA_VISIBLE_DEVICES（钉卡）。
FLOPs 口径：fwd = 4·B·H·S²·D（causal ≈ 一半）；bwd ≈ 2.5× fwd。
"""
import argparse
import json
import os
import time

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--json-out", default=None)
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--warmup", type=int, default=5)
args = ap.parse_args()

assert torch.cuda.is_available(), "GPU required"
import xformers.ops  # noqa: E402,F401
from xformers.ops import memory_efficient_attention  # noqa: E402
from flash_attn import flash_attn_func  # noqa: E402

torch.manual_seed(1234)
dev = "cuda"


def time_fn(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


SHAPES = [
    # (B, S, H, D)
    (2, 1024, 8, 64),
    (2, 2048, 8, 64),
    (1, 4096, 8, 64),
    (2, 1024, 8, 128),
    (1, 2048, 8, 128),
]
DTYPES = [torch.float16, torch.bfloat16]

results = []
for B, S, H, D in SHAPES:
    for dt in DTYPES:
        q = torch.randn((B, S, H, D), dtype=dt, device=dev)
        k = torch.randn((B, S, H, D), dtype=dt, device=dev)
        v = torch.randn((B, S, H, D), dtype=dt, device=dev)
        flops_fwd = 4.0 * B * H * S * S * D

        t_x = time_fn(lambda: memory_efficient_attention(q, k, v), args.iters, args.warmup)
        t_f = time_fn(lambda: flash_attn_func(q, k, v), args.iters, args.warmup)
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        t_s = time_fn(lambda: F.scaled_dot_product_attention(qt, kt, vt), args.iters, args.warmup)

        rec = {
            "shape": [B, S, H, D], "dtype": str(dt).split(".")[-1],
            "flops_fwd": flops_fwd,
            "xformers_delegated": {"sec": t_x, "tflops": flops_fwd / t_x / 1e12},
            "flash_attn_direct": {"sec": t_f, "tflops": flops_fwd / t_f / 1e12},
            "torch_sdpa": {"sec": t_s, "tflops": flops_fwd / t_s / 1e12},
            "delegation_overhead_ratio": t_x / t_f,
        }
        results.append(rec)
        print(f"[BENCH] B{B} S{S} H{H} D{D} {rec['dtype']}: "
              f"xformers={rec['xformers_delegated']['tflops']:.2f} "
              f"flash={rec['flash_attn_direct']['tflops']:.2f} "
              f"sdpa={rec['torch_sdpa']['tflops']:.2f} TFLOPS "
              f"(overhead={rec['delegation_overhead_ratio']:.3f}x)", flush=True)

out = {
    "bench": "fmha_delegation_throughput",
    # 设备名泛称（原始硬件名含型号标识，不入仓）
    "device": "Mars GPU",
    "capability": list(torch.cuda.get_device_capability(0)),
    "torch": torch.__version__,
    "iters": args.iters, "warmup": args.warmup,
    "flops_formula": "fwd=4*B*H*S^2*D",
    "results": results,
}
print(json.dumps({"summary": {"points": len(results),
                              "peak_tflops_xformers": max(r["xformers_delegated"]["tflops"] for r in results),
                              "peak_tflops_flash": max(r["flash_attn_direct"]["tflops"] for r in results)}}, indent=1))
if args.json_out:
    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    with open(args.json_out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"saved: {args.json_out}")
