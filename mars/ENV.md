# ENV — 真机环境快照

本仓验证所用真机环境口径（不含内网 IP/凭据）。编译复现对照本文件；
约束与踩坑见根目录 AGENTS.md。

## 硬件

- Mars GPU ×2（ht-smi 确认空闲后使用；GPU 排队 `flock /home/test/.gpu-test.lock -w 7200`）
- 本仓验证用 GPU1（`CUDA_VISIBLE_DEVICES=1`；GPU0 为外部服务保留）

## 软件栈

| 组件 | 版本 | 说明 |
|---|---|---|
| HTHPCC SDK | 3.10.2.6 | `/opt/hpcc`（htcc 工具链 + cu-bridge + hc* 库） |
| PyTorch（hpcc 版） | 2.13.1 | `torch.cuda` 映射面；device capability 报告 (8, 0) |
| Triton（hcTriton） | 3.6.0 | mars 后端 JIT；`triton.ops.blocksparse` 不存在（Triton 3.x 移除） |
| flash_attn | 2.6.3 | GPU attention 委派目标（flash-attention-mars 构建） |
| Python | 3.12 | venv：`/home/test/venv-xformers`（本仓）/ `venv-xformers-vendor`（厂商参照，只读） |

## 环境变量集合

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HPCC_PATH=/opt/hpcc
export CUDA_VISIBLE_DEVICES=1
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export MAX_JOBS=16
# 构建：
export XFORMERS_MARS_CPU_ONLY=1
export BUILD_VERSION=0.0.22+xformers0.0.22-hpcc3.10.2.6
```

`mars/tests/run_all.sh` 自动 export 运行集（HPCC_PATH/LD_LIBRARY_PATH/CUDA_VISIBLE_DEVICES/
HTCC_TOOLCHAIN_PROGRAM_TIMEOUT），无需手工设置。

## 编译器包装

本仓 native 为纯 C++（g++ 直编，`XFORMERS_MARS_CPU_ONLY=1`）——**不经过** cu-bridge
（cu-bridge 仅 CUDA 扩展面需要；本仓无 .cu 编译）。Triton 核运行时经 hcTriton
mars driver JIT（依赖 `HPCC_PATH` 定位 include/lib）。

## 依赖安装来源

air-gapped 离线：依赖 wheel 预下载带入，`pip install --no-index --find-links <wheelhouse>`；
安装脚本 [scripts/install_deps.sh](scripts/install_deps.sh)（离线感知）。
依赖单一事实源：[requirements.txt](requirements.txt)。

## 平台已知边界（与本仓相关）

- hcPyTorch TensorExpr fuser 默认开启，融合核引用 `mcr/hc_runtime.h`（SDK 无此头）
  → 规避见 KNOWN-ISSUES KI-XF-09；
- hcTriton 3.6：`tl.math.pow` 未注册（KI-XF-11）、fused matmul 激活内联编译缺口（KI-XF-10）；
- 硬件门控：本版本线无量化核面；FP8/FP4 非本硬件世代支持。
