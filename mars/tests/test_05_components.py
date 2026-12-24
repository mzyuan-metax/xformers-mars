#!/usr/bin/env python3
"""test_05 — 组件面（components：激活/MLP/attention 构建/位置编码/residual）。

覆盖：
  - build_activation(GeLU/GELU 系) vs torch 参考（数值）
  - MLP 前向 vs 手写分解参考（数值）
  - build_attention(local) 构建 + 前向（形状/finite；local 窗口掩码路径）
  - SinePositionalEmbedding / RotaryEmbedding 前向（形状/finite + rotary 数值对照）
  - ResidualAttentionBlock（若可轻量构建则前向冒烟）
  - factory 模块 import（hydra 配置路径为文档化缺口，不入本套断言）
运行条件：CPU 即可（有 GPU 时组件在 GPU 上跑）。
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


import xformers.components  # noqa: E402,F401
from xformers.components.activations import Activation, build_activation  # noqa: E402
from xformers.components.feedforward import MLP  # noqa: E402
from xformers.components.attention import build_attention  # noqa: E402
from xformers.components.positional_embedding.sine import SinePositionalEmbedding  # noqa: E402
from xformers.components.positional_embedding.rotary import RotaryEmbedding, apply_rotary_pos_emb  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1234)


def c_activation_gelu():
    act = build_activation(Activation.GeLU)
    x = torch.randn((4, 8), device=dev)
    out = act(x)
    ref = F.gelu(x)
    md = (out - ref).abs().max().item()
    assert md <= 1e-5, f"GeLU diff {md}"
    return {"component": "build_activation(GeLU)", "max_abs_diff": md}


def c_activation_relu():
    act = build_activation(Activation.ReLU)
    x = torch.randn((4, 8), device=dev)
    out = act(x)
    md = (out - F.relu(x)).abs().max().item()
    assert md <= 1e-6, f"ReLU diff {md}"
    return {"component": "build_activation(ReLU)", "max_abs_diff": md}


def c_mlp():
    m = MLP(dim_model=32, dropout=0.0, activation=Activation.GeLU,
            hidden_layer_multiplier=2).to(dev)
    x = torch.randn((4, 32), device=dev)
    out = m(x)
    assert out.shape == (4, 32)
    # 手写参考：MLP 内部为 Sequential(Linear, GeLU, Dropout, Linear, Dropout)
    ref = m.mlp[3](F.gelu(m.mlp[0](x)))
    md = (out - ref).abs().max().item()
    assert md <= 1e-5, f"MLP diff {md}"
    return {"component": "MLP", "shape": list(out.shape), "max_abs_diff": md}


def c_attention_local():
    # window_size 必须为奇数（self-attention + 两侧 wings）；输入 BMK 3D [B,S,D]。
    # 强制 CPU：local attention 掩码构建经 sddmm_sputnik，该核仅 CPU 实现
    # （GPU 路径为级联缺口，定界见 test_06 G10）。
    att = build_attention({"name": "local", "window_size": 5, "causal": False, "dropout": 0.0})
    att = att.to("cpu")
    q = torch.randn((2, 16, 32))
    k = torch.randn((2, 16, 32))
    v = torch.randn((2, 16, 32))
    out = att(q, k, v)
    assert out.shape == (2, 16, 32)
    assert torch.isfinite(out).all(), "local attention non-finite"
    return {"component": "build_attention(local)", "device": "cpu", "out_shape": list(out.shape)}


def c_sine_pos():
    pe = SinePositionalEmbedding(dim_model=32).to(dev)
    x = torch.randn((2, 16, 32), device=dev)
    out = pe(x)
    assert out.shape == x.shape and torch.isfinite(out).all()
    return {"component": "SinePositionalEmbedding", "shape": list(out.shape)}


def c_rotary():
    rot = RotaryEmbedding(dim_model=32).to(dev)
    # rotary 输入为 4D [B, H, S, D]（cos/sin 表 [1,1,S,D] 广播语义）
    q = torch.randn((2, 4, 16, 32), device=dev)
    k = torch.randn((2, 4, 16, 32), device=dev)
    # RotaryEmbedding.forward 返回 (rotated_q, rotated_k)，形状保持
    rq, rk = rot(q, k)
    assert rq.shape == q.shape and rk.shape == k.shape
    assert torch.isfinite(rq).all() and torch.isfinite(rk).all()
    # 数值对照：手工重建 cos/sin 表 + apply_rotary_pos_emb
    rot._update_cos_sin_tables(k, seq_dimension=-2)
    manual_q = apply_rotary_pos_emb(q, rot._cos_cached, rot._sin_cached)
    md = (rq - manual_q).abs().max().item()
    assert md <= 1e-5, f"rotary diff {md}"
    return {"component": "RotaryEmbedding", "max_abs_diff_vs_manual": md}


def c_pre_norm():
    """PreNorm + 单子层（覆盖 FusedLayerNorm/triton 或 nn.LayerNorm 分发路径）。"""
    from xformers.components.residual import PreNorm, NormalizationType
    lin = torch.nn.Linear(32, 32).to(dev)
    pn = PreNorm(32, sublayer=lin, normalization=NormalizationType.LayerNorm).to(dev)
    x = torch.randn((2, 16, 32), device=dev)
    out = pn([x])
    assert out.shape == x.shape and torch.isfinite(out).all()
    norm_type = type(pn.norm).__name__
    return {"component": "PreNorm(LayerNorm)", "shape": list(out.shape), "norm_module": norm_type}


def c_factory_import():
    import xformers.factory  # noqa: F401
    return {"component": "xformers.factory import"}


case("components_activation_gelu", c_activation_gelu)
case("components_activation_relu", c_activation_relu)
case("components_mlp", c_mlp)
case("components_attention_local", c_attention_local)
case("components_sine_pos", c_sine_pos)
case("components_rotary", c_rotary)
case("components_pre_norm", c_pre_norm)
case("factory_import", c_factory_import)

npass = sum(1 for r in RESULTS if r["status"] == "PASS")
nfail = sum(1 for r in RESULTS if r["status"] == "FAIL")
summary = {"total": len(RESULTS), "pass": npass, "fail": nfail}
print(f"SUMMARY {summary}")
if args.json_out:
    with open(args.json_out, "w") as f:
        json.dump({"suite": "test_05_components", "summary": summary, "cases": RESULTS}, f, indent=1, default=str)
sys.exit(1 if nfail else 0)
