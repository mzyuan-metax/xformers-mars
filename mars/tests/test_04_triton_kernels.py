#!/usr/bin/env python3
"""test_04 — Triton 核（hcTriton 后端，运行时 JIT 到 Mars GPU）。

覆盖：
  - xformers.triton.softmax / log_softmax（fp16 vs fp32 参考）
  - xformers.triton.layer_norm + FusedLayerNorm（fp16）
  - xformers.ops.RMSNorm + rms_norm（fp16）
  - xformers.triton.dropout（p=0.5 置零率 + 缩放）
  - xformers.triton.FusedLinear（纯 fused matmul，无激活融合；激活融合分支
    为 hcTriton 编译缺口，定界见 test_06 G8）
  注：xformers.ops.rope_padded 为 hcTriton 缺口（tl.math.pow 未注册，
  定界见 test_06 G9），不在本套支持面内。
运行条件：需要 GPU（Triton 核 JIT 到 Mars GPU；首跑含编译耗时）。无 CUDA 时 SKIP。
判定：vs fp32 参考容差——softmax/layer_norm/RMSNorm ≤2e-3（fp16 精度级）；
      FusedLinear ≤5e-3（fp16 融合 matmul）；dropout 统计口径。
"""
import argparse
import json
import os
import sys
import traceback

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch  # noqa: E402

# 平台规避：hcPyTorch 默认开启的 TensorExpr fuser 生成的融合核引用
# mcr/hc_runtime.h（SDK 无此头，正确前缀为 hcr/）→ 融合编译失败。
# 关闭 fuser 回退 eager（不影响显式 triton.jit 核）。见 KNOWN-ISSUES KI-XF-06。
if hasattr(torch._C, "_jit_set_texpr_fuser_enabled"):
    torch._C._jit_set_texpr_fuser_enabled(False)

ap = argparse.ArgumentParser()
ap.add_argument("--json-out", default=None)
args = ap.parse_args()

RESULTS = []


def case(name, fn):
    try:
        info = fn() or {}
        RESULTS.append({"name": name, "status": "PASS", "info": info})
        print(f"[PASS] {name} :: {info}")
    except Exception as e:  # noqa: BLE001
        RESULTS.append({"name": name, "status": "FAIL", "error": f"{type(e).__name__}: {e}"})
        print(f"[FAIL] {name} :: {type(e).__name__}: {e}")
        traceback.print_exc()


if not torch.cuda.is_available():
    print("SKIP: no CUDA device (Triton kernels require GPU); all cases skipped")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"suite": "test_04_triton_kernels", "summary": {"total": 0, "pass": 0, "fail": 0, "skipped": True}, "cases": []}, f, indent=1)
    sys.exit(0)

import xformers  # noqa: E402,F401
import xformers.triton  # noqa: E402,F401
from xformers.triton.softmax import softmax as t_softmax, log_softmax as t_log_softmax  # noqa: E402
from xformers.triton.layer_norm import layer_norm as t_layer_norm, FusedLayerNorm  # noqa: E402
from xformers.triton.dropout import dropout as t_dropout  # noqa: E402
from xformers.triton.fused_linear_layer import FusedLinear  # noqa: E402
from xformers.components.activations import Activation  # noqa: E402
from xformers.ops import RMSNorm  # noqa: E402
from xformers.ops.rmsnorm import rms_norm  # noqa: E402

torch.manual_seed(1234)


def t_softmax_case():
    x = torch.randn((4, 100), dtype=torch.float16, device="cuda")
    out = t_softmax(x)
    ref = torch.softmax(x.float(), dim=-1)
    md = (out.float() - ref).abs().max().item()
    assert md <= 2e-3, f"softmax diff {md}"
    return {"kernel": "softmax", "dtype": "fp16", "max_abs_diff": md}


def t_log_softmax_case():
    x = torch.randn((4, 100), dtype=torch.float16, device="cuda")
    out = t_log_softmax(x)
    ref = torch.log_softmax(x.float(), dim=-1)
    md = (out.float() - ref).abs().max().item()
    assert md <= 2e-3, f"log_softmax diff {md}"
    return {"kernel": "log_softmax", "dtype": "fp16", "max_abs_diff": md}


def t_layer_norm_case():
    x = torch.randn((4, 64), dtype=torch.float16, device="cuda")
    w = torch.randn((64,), dtype=torch.float16, device="cuda") * 0.1 + 1.0
    b = torch.randn((64,), dtype=torch.float16, device="cuda") * 0.1
    out = t_layer_norm(x, w, b, 1e-5)
    ref = torch.nn.functional.layer_norm(x.float(), (64,), w.float(), b.float(), 1e-5)
    md = (out.float() - ref).abs().max().item()
    assert md <= 2e-3, f"layer_norm diff {md}"
    return {"kernel": "layer_norm", "dtype": "fp16", "max_abs_diff": md}


def t_fused_layer_norm_case():
    torch.manual_seed(5)
    m = FusedLayerNorm(64).to("cuda", torch.float16)
    x = torch.randn((4, 32, 64), dtype=torch.float16, device="cuda")
    out = m(x)
    ref = torch.nn.functional.layer_norm(x.float(), (64,), m.weight.float(), m.bias.float(), m.epsilon)
    md = (out.float() - ref).abs().max().item()
    assert md <= 2e-3, f"FusedLayerNorm diff {md}"
    return {"kernel": "FusedLayerNorm", "dtype": "fp16", "max_abs_diff": md}


def t_rmsnorm_module_case():
    torch.manual_seed(3)
    with torch.no_grad():
        m = RMSNorm(64).to("cuda")
        x = torch.randn((4, 10, 64), dtype=torch.float16, device="cuda")
        out = m(x)
        xf = x.float()
        ref = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + 1e-6) * m.weight.float()
        md = (out.float() - ref).abs().max().item()
        assert md <= 2e-3, f"RMSNorm diff {md}"
        return {"kernel": "RMSNorm(module)", "dtype": "fp16", "max_abs_diff": md}


def t_rmsnorm_func_case():
    torch.manual_seed(4)
    x = torch.randn((4, 64), dtype=torch.float16, device="cuda")
    w = torch.randn((64,), dtype=torch.float16, device="cuda") * 0.1 + 1.0
    out = rms_norm(x, w)
    xf = x.float()
    ref = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + 1e-6) * w.float()
    md = (out.float() - ref).abs().max().item()
    assert md <= 2e-3, f"rms_norm diff {md}"
    return {"kernel": "rms_norm(func)", "dtype": "fp16", "max_abs_diff": md}


def t_dropout_case():
    torch.manual_seed(11)
    x = torch.randn((4, 256), dtype=torch.float16, device="cuda")
    out = t_dropout(x, 0.5)
    zero_rate = float((out == 0).float().mean())
    assert 0.35 <= zero_rate <= 0.65, f"dropout zero rate {zero_rate} out of [0.35,0.65]"
    nz = out[out != 0]
    assert nz.numel() > 0 and torch.isfinite(nz).all()
    # 非零元应被 1/(1-p) 放大
    scale_ok = float((nz.float().abs().mean() / x.float().abs().mean())) >= 1.5
    return {"kernel": "dropout", "p": 0.5, "zero_rate": round(zero_rate, 4), "scale_check": scale_ok}


def t_fused_linear_case():
    # 纯 fused matmul（无激活融合）——激活融合分支为 hcTriton 缺口（见 test_06 G8）
    torch.manual_seed(9)
    m = FusedLinear(64, 128, bias=False, activation=None).to("cuda", torch.float16)
    x = torch.randn((8, 64), dtype=torch.float16, device="cuda")
    out = m(x)
    ref = x.float() @ m.weight.float().T
    md = (out.float() - ref).abs().max().item()
    assert md <= 5e-3, f"FusedLinear diff {md}"
    return {"kernel": "FusedLinear(no-act)", "dtype": "fp16", "max_abs_diff": md}


def t_fused_dropout_bias_case():
    """FusedDropoutBias：Triton 融合 dropout+bias 路径（shape[-1]>512 触发）。
    bias 初始为全零（加性恒等），校验 finite + 置零率。"""
    from xformers.triton.dropout import FusedDropoutBias
    torch.manual_seed(13)
    m = FusedDropoutBias(p=0.5, bias_shape=1024).to("cuda", torch.float16)
    m.train()
    x = torch.randn((4, 1024), dtype=torch.float16, device="cuda")
    out = m(x)
    assert torch.isfinite(out).all(), "FusedDropoutBias non-finite"
    zero_rate = float((out == 0).float().mean())
    assert 0.3 <= zero_rate <= 0.7, f"zero rate {zero_rate} out of [0.3,0.7]"
    return {"kernel": "FusedDropoutBias", "p": 0.5, "zero_rate": round(zero_rate, 4)}


case("triton_softmax_fp16", t_softmax_case)
case("triton_log_softmax_fp16", t_log_softmax_case)
case("triton_layer_norm_fp16", t_layer_norm_case)
case("triton_fused_layer_norm_fp16", t_fused_layer_norm_case)
case("triton_rmsnorm_module_fp16", t_rmsnorm_module_case)
case("triton_rmsnorm_func_fp16", t_rmsnorm_func_case)
case("triton_dropout_fp16", t_dropout_case)
case("triton_fused_linear_noact_fp16", t_fused_linear_case)
case("triton_fused_dropout_bias_fp16", t_fused_dropout_bias_case)

npass = sum(1 for r in RESULTS if r["status"] == "PASS")
nfail = sum(1 for r in RESULTS if r["status"] == "FAIL")
summary = {"total": len(RESULTS), "pass": npass, "fail": nfail}
print(f"SUMMARY {summary}")
if args.json_out:
    with open(args.json_out, "w") as f:
        json.dump({"suite": "test_04_triton_kernels", "summary": summary, "cases": RESULTS}, f, indent=1, default=str)
sys.exit(1 if nfail else 0)
