#!/usr/bin/env python3
"""test_02 — GPU attention 委派路径三方对拍（核心）。

三方：
  A. xformers.ops.memory_efficient_attention（经 xformers.ops.fmha.flash 委派 flash_attn）
  B. flash_attn.flash_attn_func 直接调用（FA2 公共 API）
  C. torch.nn.functional.scaled_dot_product_attention（torch 参考，[B,H,S,D] 布局转置）

判定口径：
  - fp16/bf16 fwd/causal：A vs B 应近位级（同一 kernel 路径，≤1e-3）；A vs C ≤2e-2
  - fp32 fwd/causal：A 内部经 fp32→bf16 转换计算（参考 wheel 语义复刻），vs C ≤5e-2；
    B 的 fp32 支持随 flash_attn 版本，探测性记录不作硬断言
  - bwd：梯度全 finite（硬）；fp16/bf16 A vs B 梯度 ≤5e-2（软，记录实测）
  - 3D 输入 / head_dim=128 / S=1024 形状面
运行条件：需要 GPU（CUDA_VISIBLE_DEVICES 钉卡）。无 CUDA 时全部 SKIP（退出码 0）。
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
    print("SKIP: no CUDA device (GPU required); all fmha delegation cases skipped")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"suite": "test_02_fmha_flash", "summary": {"total": 0, "pass": 0, "fail": 0, "skipped": True}, "cases": []}, f, indent=1)
    sys.exit(0)

import xformers.ops  # noqa: E402
from xformers.ops import memory_efficient_attention, LowerTriangularMask  # noqa: E402

try:
    from flash_attn import flash_attn_func
    HAVE_FLASH = True
except Exception as e:  # noqa: BLE001
    print(f"WARN: flash_attn not importable ({e}); direct-comparison cases will skip")
    HAVE_FLASH = False

torch.manual_seed(1234)


def sdpa_ref(q, k, v, causal=False):
    """torch 参考：[B,S,H,D] -> [B,H,S,D] -> SDPA -> 还原。"""
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if causal:
        S = q.shape[1]
        mask = torch.tril(torch.ones(S, S, device=q.device, dtype=torch.bool))
        out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask)
    else:
        out = F.scaled_dot_product_attention(qt, kt, vt)
    return out.transpose(1, 2)


def make(B=2, S=128, H=8, D=64, dtype=torch.float16):
    q = torch.randn((B, S, H, D), dtype=dtype, device="cuda")
    k = torch.randn((B, S, H, D), dtype=dtype, device="cuda")
    v = torch.randn((B, S, H, D), dtype=dtype, device="cuda")
    return q, k, v


def three_way_fwd(dtype, causal, tag):
    q, k, v = make(dtype=dtype)
    bias = LowerTriangularMask() if causal else None
    out_a = memory_efficient_attention(q, k, v, attn_bias=bias)
    out_c = sdpa_ref(q, k, v, causal=causal)
    d_ac = (out_a.float() - out_c.float()).abs().max().item()
    info = {"dtype": str(dtype).split(".")[-1], "causal": causal,
            "max_abs_diff_vs_sdpa": d_ac, "dtype_out": str(out_a.dtype).split(".")[-1]}
    # 输出 dtype 保持
    assert out_a.dtype == dtype, f"dtype not preserved: {out_a.dtype} vs {dtype}"
    if HAVE_FLASH:
        try:
            out_b = flash_attn_func(q, k, v, causal=causal)
            d_ab = (out_a.float() - out_b.float()).abs().max().item()
            d_bc = (out_b.float() - out_c.float()).abs().max().item()
            info["max_abs_diff_vs_flash_direct"] = d_ab
            info["max_abs_diff_flash_vs_sdpa"] = d_bc
        except Exception as e:  # noqa: BLE001
            # fp32 直调支持性随 flash_attn 版本——探测性记录，不作硬断言
            info["flash_direct_probe"] = f"{type(e).__name__}: {e}"
    # 判定
    lim_ac = 5e-2 if dtype == torch.float32 else 2e-2
    assert d_ac <= lim_ac, f"A vs C diff {d_ac} > {lim_ac}"
    if HAVE_FLASH and dtype != torch.float32 and "max_abs_diff_vs_flash_direct" in info:
        assert info["max_abs_diff_vs_flash_direct"] <= 1e-3, (
            f"A vs B diff {info['max_abs_diff_vs_flash_direct']} > 1e-3"
        )
    return info


def three_way_bwd(dtype, causal, tag):
    q, k, v = make(dtype=dtype)
    bias = LowerTriangularMask() if causal else None
    qr, kr, vr = (t.clone().requires_grad_(True) for t in (q, k, v))
    out_a = memory_efficient_attention(qr, kr, vr, attn_bias=bias)
    out_a.sum().backward()
    finite = all(torch.isfinite(g).all().item() for g in (qr.grad, kr.grad, vr.grad))
    assert finite, "non-finite gradients (xformers path)"
    info = {"dtype": str(dtype).split(".")[-1], "causal": causal, "grads_finite": True}
    if HAVE_FLASH and dtype != torch.float32:
        qr2, kr2, vr2 = (t.clone().requires_grad_(True) for t in (q, k, v))
        out_b = flash_attn_func(qr2, kr2, vr2, causal=causal)
        out_b.sum().backward()
        d = max((ga.grad - gb.grad).abs().max().item() for ga, gb in
                ((qr, qr2), (kr, kr2), (vr, vr2)))
        info["max_abs_grad_diff_vs_flash_direct"] = d
        assert d <= 5e-2, f"grad diff A vs B {d} > 5e-2"
    return info


for dt in (torch.float16, torch.bfloat16, torch.float32):
    tag = str(dt).split(".")[-1]
    case(f"fmha_fwd_{tag}", lambda dt=dt: three_way_fwd(dt, False, "fwd"))
    case(f"fmha_causal_{tag}", lambda dt=dt: three_way_fwd(dt, True, "causal"))
    case(f"fmha_bwd_{tag}", lambda dt=dt: three_way_bwd(dt, False, "bwd"))
    case(f"fmha_bwd_causal_{tag}", lambda dt=dt: three_way_bwd(dt, True, "bwd_causal"))


def fmha_3d():
    """3D 输入 = BMK 遗留格式（[batch, seqlen, K]，无 head 维；
    xformers 内部 unsqueeze(2) → [B, M, 1, K] 单头）。"""
    q = torch.randn((32, 16, 64), dtype=torch.float16, device="cuda")
    k = torch.randn((32, 16, 64), dtype=torch.float16, device="cuda")
    v = torch.randn((32, 16, 64), dtype=torch.float16, device="cuda")
    out = memory_efficient_attention(q, k, v)
    assert out.shape == (32, 16, 64)
    # 参考：BMK → unsqueeze(2) → [B,M,1,K] → transpose(1,2) → [B,1,M,K] → SDPA
    qt = q.unsqueeze(2).transpose(1, 2)
    kt = k.unsqueeze(2).transpose(1, 2)
    vt = v.unsqueeze(2).transpose(1, 2)
    ref = F.scaled_dot_product_attention(qt, kt, vt).transpose(1, 2).squeeze(2)
    d = (out.float() - ref.float()).abs().max().item()
    assert d <= 2e-2, f"3D(BMK) diff {d}"
    return {"format": "BMK(batch,seqlen,K)", "shape": list(out.shape),
            "max_abs_diff_vs_sdpa": d}


def fmha_hdim128():
    q, k, v = make(B=1, S=256, H=4, D=128, dtype=torch.float16)
    out = memory_efficient_attention(q, k, v)
    ref = sdpa_ref(q, k, v)
    d = (out.float() - ref.float()).abs().max().item()
    assert d <= 2e-2, f"hdim128 diff {d}"
    return {"head_dim": 128, "max_abs_diff_vs_sdpa": d}


def fmha_seqlen1024():
    q, k, v = make(B=1, S=1024, H=8, D=64, dtype=torch.float16)
    out = memory_efficient_attention(q, k, v)
    ref = sdpa_ref(q, k, v)
    d = (out.float() - ref.float()).abs().max().item()
    assert d <= 2e-2, f"S1024 diff {d}"
    return {"seqlen": 1024, "max_abs_diff_vs_sdpa": d}


case("fmha_3d_fp16", fmha_3d)
case("fmha_hdim128_fp16", fmha_hdim128)
case("fmha_seqlen1024_fp16", fmha_seqlen1024)

npass = sum(1 for r in RESULTS if r["status"] == "PASS")
nfail = sum(1 for r in RESULTS if r["status"] == "FAIL")
summary = {"total": len(RESULTS), "pass": npass, "fail": nfail}
print(f"SUMMARY {summary}")
if args.json_out:
    with open(args.json_out, "w") as f:
        json.dump({"suite": "test_02_fmha_flash", "summary": summary, "cases": RESULTS}, f, indent=1, default=str)
sys.exit(1 if nfail else 0)
