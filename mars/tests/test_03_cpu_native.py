#!/usr/bin/env python3
"""test_03 — CPU native 算子（_C 纯 CPU C++ 构建产物）。

覆盖：
  - masked_matmul：bool / additive 掩码 × CPU / CUDA（CUDA 经 ATen 通用核）
  - sputnik 稀疏算子：sddmm / spmm / sparse_softmax（+backward）vs 手写参考
  - SwiGLU：CPU fp32/fp16/bf16 + CUDA fp32（eager 回退路径）vs 分解参考
运行条件：CPU 即可；有 CUDA 时额外跑 GPU 分支（无 CUDA 自动降级）。
退出码：0=全部符合预期；1=存在意外失败。
"""
import argparse
import json
import os
import sys
import traceback

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--json-out", default=None)
args = ap.parse_args()

RESULTS = []
HAVE_CUDA = torch.cuda.is_available()


def case(name, fn):
    try:
        info = fn() or {}
        RESULTS.append({"name": name, "status": "PASS", "info": info})
        print(f"[PASS] {name} :: {info}")
    except Exception as e:  # noqa: BLE001
        RESULTS.append({"name": name, "status": "FAIL", "error": f"{type(e).__name__}: {e}"})
        print(f"[FAIL] {name} :: {type(e).__name__}: {e}")
        traceback.print_exc()


import xformers.ops  # noqa: E402,F401  (op registration)
from xformers.ops import masked_matmul, SwiGLU  # noqa: E402

torch.manual_seed(1234)

# ---------- masked_matmul ----------
for device in (["cpu", "cuda"] if HAVE_CUDA else ["cpu"]):
    a = torch.randn((4, 8, 16), device=device)
    b = torch.randn((4, 16, 12), device=device)

    def _mm_bool(device=device):
        m = torch.zeros((4, 8, 12), dtype=torch.bool, device=device)
        m[:, :, 5:] = True
        out = masked_matmul(a, b, m)
        ref = (a @ b).masked_fill(~m, float("-inf"))
        md = (out - ref).abs()[torch.isfinite(ref)].max().item()
        neg_ok = bool(torch.isinf(out[~m & (out != 0)]).all()) if (~m).any() else True
        assert md <= 1e-5, f"bool masked_matmul diff {md}"
        assert neg_ok, "masked positions not -inf"
        return {"device": device, "mask": "bool", "max_abs_diff": md}

    def _mm_add(device=device):
        m = torch.randn((4, 8, 12), device=device) * 0.1
        out = masked_matmul(a, b, m)
        ref = a @ b + m
        md = (out - ref).abs().max().item()
        assert md <= 1e-5, f"additive masked_matmul diff {md}"
        return {"device": device, "mask": "additive", "max_abs_diff": md}

    case(f"masked_matmul_bool_{device}", _mm_bool)
    case(f"masked_matmul_add_{device}", _mm_add)

# ---------- sputnik CPU 稀疏算子 ----------
ri = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
ro = torch.tensor([0, 2, 3, 4], dtype=torch.int32)
ci = torch.tensor([2, 0, 1, 2], dtype=torch.int32)
a3 = torch.randn((2, 3, 4))
b3 = torch.randn((2, 4, 4))
vals3 = torch.randn((2, 4))


def _sddmm():
    out = torch.ops.xformers.sddmm_sputnik(a3, b3, ri, ro, ci)
    row_of_j = []
    for j in range(ci.shape[0]):
        for i in range(len(ro) - 1):
            if ro[i] <= j < ro[i + 1]:
                row_of_j.append(i)
    ref = torch.zeros((2, ci.shape[0]))
    for bb in range(2):
        for j in range(ci.shape[0]):
            ref[bb, j] = (a3[bb, row_of_j[j]] * b3[bb, ci[j].item()]).sum()
    md = (out - ref).abs().max().item()
    assert md <= 1e-5, f"sddmm diff {md}"
    return {"op": "sddmm_sputnik", "max_abs_diff": md}


def _spmm():
    out = torch.ops.xformers.spmm_sputnik(b3, ri, vals3, ro, ci, 3)
    ref = torch.zeros((2, 3, b3.shape[2]))
    for bb in range(2):
        for i in range(3):
            for l in range(ro[i].item(), ro[i + 1].item()):
                ref[bb, i] += vals3[bb, l] * b3[bb, ci[l].item()]
    md = (out - ref).abs().max().item()
    assert md <= 1e-5, f"spmm diff {md}"
    return {"op": "spmm_sputnik", "max_abs_diff": md}


def _sparse_softmax():
    out = torch.ops.xformers.sparse_softmax_sputnik(3, 4, ri, vals3, ro, ci)
    rowsum_ok = True
    for bb in range(2):
        for i in range(3):
            seg = out[bb, ro[i].item():ro[i + 1].item()]
            if seg.numel() > 0 and abs(seg.sum().item() - 1.0) > 1e-4:
                rowsum_ok = False
    ref = torch.zeros_like(out)
    for bb in range(2):
        for i in range(3):
            s, e = ro[i].item(), ro[i + 1].item()
            if e > s:
                ref[bb, s:e] = torch.softmax(vals3[bb, s:e], dim=0)
    md = (out - ref).abs().max().item()
    assert rowsum_ok, "row-sum != 1"
    assert md <= 1e-5, f"sparse_softmax diff {md}"
    return {"op": "sparse_softmax_sputnik", "rowsum_ok": rowsum_ok, "max_abs_diff": md}


def _sparse_softmax_bwd():
    grad = torch.randn((2, 4))
    vals = torch.randn((2, 4))
    out = torch.ops.xformers.sparse_softmax_backward_sputnik(3, 4, ri, vals, grad, ro, ci)
    assert torch.isfinite(out).all(), "bwd non-finite"
    return {"op": "sparse_softmax_backward_sputnik", "finite": True}


case("sddmm_sputnik_cpu", _sddmm)
case("spmm_sputnik_cpu", _spmm)
case("sparse_softmax_sputnik_cpu", _sparse_softmax)
case("sparse_softmax_bwd_sputnik_cpu", _sparse_softmax_bwd)

# ---------- SwiGLU ----------
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    def _sw_cpu(dtype=dtype):
        torch.manual_seed(7)
        mod = SwiGLU(64, 128, 32).to(device="cpu", dtype=dtype)
        x = torch.randn((8, 64), dtype=dtype)
        out = mod(x)
        w1, w2 = mod.w12.weight.chunk(2, dim=0)
        b1, b2 = mod.w12.bias.chunk(2, dim=0)
        ref = F.linear(F.silu(F.linear(x, w1, b1)) * F.linear(x, w2, b2), mod.w3.weight, mod.w3.bias)
        md = (out.float() - ref.float()).abs().max().item()
        lim = 1e-5 if dtype == torch.float32 else 1e-3
        assert md <= lim, f"swiglu cpu {dtype} diff {md}"
        return {"device": "cpu", "dtype": str(dtype).split(".")[-1], "max_abs_diff": md}

    case(f"swiglu_cpu_{str(dtype).split('.')[-1]}", _sw_cpu)

if HAVE_CUDA:
    def _sw_gpu_fp32():
        # GPU fp32 走 eager 回退路径（fused CUDA 核未构建——文档化口径）
        torch.manual_seed(7)
        mod = SwiGLU(64, 128, 32).to(device="cuda", dtype=torch.float32)
        x = torch.randn((8, 64), device="cuda")
        out = mod(x)
        w1, w2 = mod.w12.weight.chunk(2, dim=0)
        b1, b2 = mod.w12.bias.chunk(2, dim=0)
        ref = F.linear(F.silu(F.linear(x, w1, b1)) * F.linear(x, w2, b2), mod.w3.weight, mod.w3.bias)
        md = (out.float() - ref.float()).abs().max().item()
        assert md <= 1e-5, f"swiglu gpu fp32 diff {md}"
        return {"device": "cuda", "dtype": "float32", "path": "eager_fallback", "max_abs_diff": md}

    case("swiglu_gpu_fp32_eager", _sw_gpu_fp32)

npass = sum(1 for r in RESULTS if r["status"] == "PASS")
nfail = sum(1 for r in RESULTS if r["status"] == "FAIL")
summary = {"total": len(RESULTS), "pass": npass, "fail": nfail}
print(f"SUMMARY {summary}")
if args.json_out:
    with open(args.json_out, "w") as f:
        json.dump({"suite": "test_03_cpu_native", "summary": summary, "cases": RESULTS}, f, indent=1, default=str)
sys.exit(1 if nfail else 0)
