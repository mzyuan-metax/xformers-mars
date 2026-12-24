#!/usr/bin/env python3
"""triton_kernels demo — hcTriton 核示例（softmax / layer_norm / RMSNorm / dropout）。

各核 vs fp32 参考对拍（fp16 精度级容差）。运行：python demo.py（需 GPU + HPCC_PATH）
"""
import os

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch
import xformers
import xformers.triton
from xformers.triton.softmax import softmax as t_softmax
from xformers.triton.layer_norm import layer_norm as t_layer_norm
from xformers.ops import RMSNorm
from xformers.triton.dropout import dropout as t_dropout

dev = "cuda"
torch.manual_seed(1234)
# 设备名泛称输出（原始硬件名含型号标识，不入仓）
print(f"device: Mars GPU (capability {list(torch.cuda.get_device_capability(0))})")
print(f"triton: {xformers.triton.__name__} (hcTriton backend)")

# softmax
x = torch.randn((4, 256), dtype=torch.float16, device=dev)
out = t_softmax(x)
ref = torch.softmax(x.float(), dim=-1)
print(f"[softmax]    fp16 vs fp32 ref: max_diff={(out.float() - ref).abs().max().item():.3e}")

# layer_norm
w = torch.randn((64,), dtype=torch.float16, device=dev) * 0.1 + 1.0
b = torch.randn((64,), dtype=torch.float16, device=dev) * 0.1
xn = torch.randn((4, 64), dtype=torch.float16, device=dev)
out = t_layer_norm(xn, w, b, 1e-5)
ref = torch.nn.functional.layer_norm(xn.float(), (64,), w.float(), b.float(), 1e-5)
print(f"[layer_norm] fp16 vs fp32 ref: max_diff={(out.float() - ref).abs().max().item():.3e}")

# RMSNorm
with torch.no_grad():
    m = RMSNorm(64).to(dev)
    xr = torch.randn((4, 16, 64), dtype=torch.float16, device=dev)
    out = m(xr)
    xf = xr.float()
    ref = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + 1e-6) * m.weight.float()
    print(f"[RMSNorm]    fp16 vs fp32 ref: max_diff={(out.float() - ref).abs().max().item():.3e}")

# dropout
torch.manual_seed(11)
xd = torch.randn((4, 512), dtype=torch.float16, device=dev)
out = t_dropout(xd, 0.5)
print(f"[dropout]    p=0.5 zero_rate={float((out == 0).float().mean()):.4f}")

print("DEMO_DONE")
