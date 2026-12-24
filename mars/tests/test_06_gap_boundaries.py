#!/usr/bin/env python3
"""test_06 — 文档化缺口定界（预期行为 = 缺口确认）。

本套件的判定口径与其他套件相反：**PASS = 文档化缺口行为被确认**（调用按文档
抛出异常/不可用）；若调用意外成功，说明行为面变化，需要重新评估清单。

缺口清单（与 AGENTS.md §7 / mars/docs/KNOWN-ISSUES.md 一致）：
  G1 cutlass FMHA FwOp 直接调用（GPU fp16）：schema 注册、无 CUDA 实现
     ——参考 wheel 蓝图本身不含（其 GPU attention 委派 flash_attn）→ 诚实缺口非缺陷
  G2 swiglu GPU fp16/bf16：派发选中缺失的 CUDA 核且不回退（参考 wheel 同缺陷）
  G3 indexing 算子（index_select/scaled_index_addF/B）：仅 schema、无实现
     （上游实现为 CUDA-only .cu，未随本构建提供；参考 wheel 同样不可用）
  G4 sputnik 稀疏算子 CUDA 后端：仅 CPU 实现（参考 wheel 同）
  G5 blocksparse attention 组件：triton.ops.blocksparse 缺失（import 链已守护）
  G6 decoder fmha op：无 CUDA 实现（另需 BlockDiagonal 系 bias）
  G7（平台边界，非 xformers 缺口）hcPyTorch 默认 TensorExpr fuser 生成的融合核
     引用 mcr/hc_runtime.h（SDK 无此头，正确前缀 hcr/）→ eager 元素级链融合编译失败；
     规避 = torch._C._jit_set_texpr_fuser_enabled(False)（test_04/05 已内置）
  G8 FusedLinear 激活融合分支（GeLU 等）：hcTriton CompilationError（纯 fused
     matmul 路径可用，见 test_04）——初判不支持（待深挖）
  G9 xformers.ops.rope_padded：hcTriton 未注册 tl.math.pow → kernel 编译失败
     ——初判不支持（待深挖）
  G10 LocalAttention 组件 GPU 路径：掩码构建经 sddmm_sputnik（仅 CPU 实现）
     → GPU 级联 NotImplementedError（CPU 路径可用，见 test_05）
运行条件：需要 GPU（缺口均在 GPU 路径上定义）。无 CUDA 时 SKIP。
"""
import argparse
import json
import os
import sys
import traceback

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--json-out", default=None)
args = ap.parse_args()

RESULTS = []


def gap_case(name, fn, expect_exc=(Exception,)):
    """fn() 应抛出 expect_exc 之一（缺口确认）；意外成功或异常类型不符 → FAIL。"""
    try:
        fn()
    except expect_exc as e:
        RESULTS.append({"name": name, "status": "PASS",
                        "info": {"gap_confirmed": f"{type(e).__name__}: {str(e)[:120]}"}})
        print(f"[PASS] {name} :: gap confirmed :: {type(e).__name__}: {str(e)[:120]}")
        return
    except Exception as e:  # noqa: BLE001
        RESULTS.append({"name": name, "status": "FAIL",
                        "error": f"unexpected exception type {type(e).__name__}: {e}"})
        print(f"[FAIL] {name} :: unexpected exception :: {type(e).__name__}: {e}")
        traceback.print_exc()
        return
    RESULTS.append({"name": name, "status": "FAIL",
                    "error": "call succeeded unexpectedly (gap behavior changed?)"})
    print(f"[FAIL] {name} :: call succeeded unexpectedly")


if not torch.cuda.is_available():
    print("SKIP: no CUDA device (gap boundaries defined on GPU path); all cases skipped")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"suite": "test_06_gap_boundaries", "summary": {"total": 0, "pass": 0, "fail": 0, "skipped": True}, "cases": []}, f, indent=1)
    sys.exit(0)

import xformers.ops  # noqa: E402,F401
from xformers.ops import SwiGLU, LowerTriangularMask  # noqa: E402

torch.manual_seed(1234)
q = torch.randn((2, 128, 8, 64), dtype=torch.float16, device="cuda")
k = torch.randn((2, 128, 8, 64), dtype=torch.float16, device="cuda")
v = torch.randn((2, 128, 8, 64), dtype=torch.float16, device="cuda")


def g1_cutlass_fwop():
    from xformers.ops.fmha import cutlass
    from xformers.ops.fmha.common import Inputs
    inp = Inputs(query=q, key=k, value=v, p=0.0, attn_bias=None, scale=None)
    cutlass.FwOp.apply(inp, False)


def g2_swiglu_gpu_fp16():
    torch.manual_seed(7)
    mod = SwiGLU(64, 128, 32).to(device="cuda", dtype=torch.float16)
    x = torch.randn((8, 64), dtype=torch.float16, device="cuda")
    mod(x)


def g2_swiglu_gpu_bf16():
    torch.manual_seed(7)
    mod = SwiGLU(64, 128, 32).to(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((8, 64), dtype=torch.bfloat16, device="cuda")
    mod(x)


def g3_index_select():
    output = torch.zeros((4, 8), device="cuda")
    source = torch.randn((6, 8), device="cuda")
    index = torch.tensor([0, 2, 4], device="cuda")
    torch.ops.xformers.index_select(output, source, index)


def g3_scaled_index_addF():
    output = torch.zeros((4, 8), device="cuda")
    source = torch.randn((3, 8), device="cuda")
    index = torch.tensor([0, 2, 3], device="cuda")
    torch.ops.xformers.scaled_index_addF(output, None, source, index, None, 1.0)


def g4_sputnik_cuda():
    ri = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    ro = torch.tensor([0, 2, 3, 4], dtype=torch.int32, device="cuda")
    ci = torch.tensor([2, 0, 1, 2], dtype=torch.int32, device="cuda")
    a3 = torch.randn((2, 3, 4), device="cuda")
    b3 = torch.randn((2, 4, 4), device="cuda")
    torch.ops.xformers.sddmm_sputnik(a3, b3, ri, ro, ci)


def g5_blocksparse():
    from xformers.components.attention import build_attention
    build_attention({"name": "blocksparse", "query_rows": 16, "key_rows": 16,
                     "block_columns": 8, "block_rows": 8, "causal": False,
                     "inner": None, "dropout": 0.0})


def g6_decoder_fwop():
    from xformers.ops.fmha import decoder
    from xformers.ops.fmha.common import Inputs
    from xformers.ops.fmha.attn_bias import BlockDiagonalMask
    bias = BlockDiagonalMask.from_seqlens(q_seqlen=[64, 64], kv_seqlen=[64, 64])
    inp = Inputs(query=q, key=k, value=v, p=0.0, attn_bias=bias, scale=None)
    decoder.FwOp.apply(inp, False)


def g7_texpr_fuser():
    """平台边界探针：fuser 开启（hcPyTorch 默认态）下 RotaryEmbedding 的
    元素级链被 TensorExpr fuser 融合 → 编译引用 mcr/hc_runtime.h 失败。
    （确定性复现：test_05 c_rotary 在 fuser 关闭后通过。）"""
    from xformers.components.positional_embedding.rotary import RotaryEmbedding
    torch._C._jit_set_texpr_fuser_enabled(True)
    try:
        rot = RotaryEmbedding(dim_model=32).to("cuda")
        xq = torch.randn((2, 16, 32), device="cuda")
        xk = torch.randn((2, 16, 32), device="cuda")
        rot(xq, xk)
        torch.cuda.synchronize()
    finally:
        torch._C._jit_set_texpr_fuser_enabled(False)


def g8_fused_linear_gelu():
    from xformers.triton.fused_linear_layer import FusedLinear
    from xformers.components.activations import Activation
    torch.manual_seed(9)
    m = FusedLinear(64, 128, bias=False, activation=Activation.GeLU).to("cuda", torch.float16)
    x = torch.randn((8, 64), dtype=torch.float16, device="cuda")
    m(x)


def g9_rope_padded():
    from xformers.ops.fmha.attn_bias import BlockDiagonalCausalWithOffsetPaddedKeysMask
    from xformers.ops.rope_padded import rope_padded
    from xformers.ops.fmha.attn_bias import _PaddedSeqLenInfo

    q_seqlen, kv_seqlen, kv_padding = [2, 3], [2, 3], 4
    mask = BlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens(
        q_seqlen=q_seqlen, kv_padding=kv_padding, kv_seqlen=kv_seqlen
    )
    n_q = sum(q_seqlen)
    cache_len = _PaddedSeqLenInfo.from_seqlens_padded(kv_seqlen, kv_padding).seqstart_py[-1]
    H, D = 2, 64
    xq = torch.randn((1, n_q, H, D), dtype=torch.float16, device="cuda")
    xk = torch.randn((1, n_q, H, D), dtype=torch.float16, device="cuda")
    xv = torch.randn((1, n_q, H, D), dtype=torch.float16, device="cuda")
    cache_k = torch.zeros((1, cache_len, H, D), dtype=torch.float16, device="cuda")
    cache_v = torch.zeros((1, cache_len, H, D), dtype=torch.float16, device="cuda")
    with torch.no_grad():
        rope_padded(xq, xk, xv, cache_k, cache_v, mask)


def g10_local_attention_gpu():
    from xformers.components.attention import build_attention
    att = build_attention({"name": "local", "window_size": 5, "causal": False, "dropout": 0.0})
    att = att.to("cuda")
    q = torch.randn((2, 16, 32), device="cuda")
    k = torch.randn((2, 16, 32), device="cuda")
    v = torch.randn((2, 16, 32), device="cuda")
    att(q, k, v)


gap_case("G1_cutlass_fwop_direct", g1_cutlass_fwop)
gap_case("G2_swiglu_gpu_fp16", g2_swiglu_gpu_fp16)
gap_case("G2_swiglu_gpu_bf16", g2_swiglu_gpu_bf16)
gap_case("G3_index_select", g3_index_select)
gap_case("G3_scaled_index_addF", g3_scaled_index_addF)
gap_case("G4_sputnik_cuda", g4_sputnik_cuda)
gap_case("G5_blocksparse_component", g5_blocksparse)
gap_case("G6_decoder_fwop", g6_decoder_fwop)
gap_case("G7_platform_texpr_fuser", g7_texpr_fuser)
gap_case("G8_fused_linear_gelu", g8_fused_linear_gelu)
gap_case("G9_rope_padded", g9_rope_padded)
gap_case("G10_local_attention_gpu", g10_local_attention_gpu)

npass = sum(1 for r in RESULTS if r["status"] == "PASS")
nfail = sum(1 for r in RESULTS if r["status"] == "FAIL")
summary = {"total": len(RESULTS), "pass": npass, "fail": nfail}
print(f"SUMMARY {summary}")
if args.json_out:
    with open(args.json_out, "w") as f:
        json.dump({"suite": "test_06_gap_boundaries", "summary": summary, "cases": RESULTS}, f, indent=1, default=str)
sys.exit(1 if nfail else 0)
