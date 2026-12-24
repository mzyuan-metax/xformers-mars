#!/usr/bin/env python3
"""attention_mea demo — memory_efficient_attention 三方对拍。

三方：xformers 委派（flash_attn 后端）vs flash_attn 直调 vs torch SDPA。
fp16/bf16 应位级一致（同一 kernel 路径）；fp32 经 bf16 转换路径（~1e-2 级）。
运行：python demo.py（需 GPU + HPCC_PATH）
"""
import os

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch
import torch.nn.functional as F
import xformers.ops
from xformers.ops import memory_efficient_attention, LowerTriangularMask

dev = "cuda"
torch.manual_seed(1234)


def sdpa_ref(q, k, v, causal=False):
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if causal:
        S = q.shape[1]
        mask = torch.tril(torch.ones(S, S, device=q.device, dtype=torch.bool))
        out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask)
    else:
        out = F.scaled_dot_product_attention(qt, kt, vt)
    return out.transpose(1, 2)


# 设备名泛称输出（原始硬件名含型号标识，不入仓）
print(f"device: Mars GPU (capability {list(torch.cuda.get_device_capability(0))})")
print(f"xformers: {xformers.ops.memory_efficient_attention.__module__}")

try:
    from flash_attn import flash_attn_func
    have_flash = True
except ImportError:
    have_flash = False
    print("flash_attn not available — direct comparison skipped")

for dt in (torch.float16, torch.bfloat16, torch.float32):
    q = torch.randn((2, 512, 8, 64), dtype=dt, device=dev)
    k = torch.randn((2, 512, 8, 64), dtype=dt, device=dev)
    v = torch.randn((2, 512, 8, 64), dtype=dt, device=dev)

    out_x = memory_efficient_attention(q, k, v)
    out_s = sdpa_ref(q, k, v)
    d_xs = (out_x.float() - out_s.float()).abs().max().item()
    line = f"[{str(dt).split('.')[-1]:>9}] fwd vs SDPA: max_diff={d_xs:.3e}"

    if have_flash:
        try:
            out_f = flash_attn_func(q, k, v)
            d_xf = (out_x.float() - out_f.float()).abs().max().item()
            line += f" | vs flash_attn direct: {d_xf:.3e}"
        except RuntimeError as e:
            line += f" | flash direct: {str(e)[:40]}"

    out_c = memory_efficient_attention(q, k, v, attn_bias=LowerTriangularMask())
    ref_c = sdpa_ref(q, k, v, causal=True)
    d_c = (out_c.float() - ref_c.float()).abs().max().item()
    line += f" | causal vs SDPA: {d_c:.3e}"
    print(line)

print("DEMO_DONE")
