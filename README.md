# xformers-mars

## 概述

xFormers 是 Meta AI Research 开源的可组合 Transformer 算子与组件库：提供
memory-efficient attention（`xformers.ops.memory_efficient_attention`）、可插拔
attention 组件（blocksparse / local / global tokens / lambda / linformer / nystrom /
favor 等）、feedforward（MLP / SwiGLU / MoE）、位置编码（rotary / sine / vocab）、
checkpoint 工具，以及一批 Triton 加速核（softmax / layer_norm / RMSNorm / dropout /
fused linear）。本仓库是 xformers 0.0.22 在 Mars HTHPCC 软件栈上的源码移植：
Python 算子面与组件面完整保留，native 扩展按目标栈能力裁剪构建，GPU attention
经 `flash_attn` 包委派实现。

> 上游源：[facebookresearch/xformers](https://github.com/facebookresearch/xformers)（BSD 许可证）。
> **Mars 版本**：`xformers0.0.22-hpcc3.10.2.6` —— 本仓发布版本标识；其余版本线信息见
> tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- `xformers.ops.memory_efficient_attention`（前向 / causal / 反向）：GPU 上经
  `flash_attn` 包委派执行，fp16 / bf16 / fp32 输入（fp32 输入按 bf16 计算后还原 fp32 输出）
- CPU native 算子（`xformers._C`，纯 C++ 构建）：`masked_matmul`（CPU+CUDA，经
  ATen 通用核）、sputnik 稀疏算子 `sddmm_sputnik` / `spmm_sputnik` /
  `sparse_softmax_sputnik`（+backward，CPU）
- Triton 核（hcTriton 后端）：`softmax` / `layer_norm` / `RMSNorm` / `dropout` /
  `fused_linear` 等（`xformers.triton.*`、`xformers.ops.rmsnorm`、`xformers.ops.rope_padded`）
- SwiGLU：CPU 全 dtype；GPU fp32（eager 回退路径）
- 完整 Python API 面：`components`（attention / feedforward / positional_embedding /
  residual 等组件与 factory 注册体系）、`ops`、`triton`、`sparse`、`checkpoint`、
  `profiler`、`helpers`
- fp16 / bf16 / fp32 计算 dtype；INT8 / FP16 / BF16 规格内（本版本线无量化核面）

**不支持 / 已知限制**：
- cutlass FMHA CUDA 核（SM80 32-lane MMA 范式）：不移植，GPU attention 委派
  `flash_attn`（与上游"dispatch 到其他库"的设计一致）
- swiglu fused / packed-weight CUDA 核：GPU fp16/bf16 swiglu 不可用（fp32 走 eager）
- indexing 算子（`index_select` / `scaled_index_add`）：仅有 schema、无实现（上游
  CUDA-only 实现未随本构建提供）
- sputnik 稀疏算子的 CUDA 后端：仅 CPU 实现
- blocksparse attention 组件：依赖的 `triton.ops.blocksparse` 在当前 Triton 版本不存在
- `xformers.factory` 的 hydra 配置路径需另行安装 `hydra-core`（上游未声明该依赖）
- FP8 / FP4：非硬件支持（后续世代专属），本版本线无相关核面

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.0.22 | 当前版本线：CPU-only native + flash_attn 委派 + hcTriton 核 |
| `0.0.22` | 0.0.22 | 与 main 同内容（版本分支） |

## 编译

前置条件：Mars HTHPCC 软件栈（SDK + 编译器）+ hpcc 版 PyTorch + 构建 venv；
native 扩展为纯 C++ 编译（`XFORMERS_MARS_CPU_ONLY=1` 门控），无需 CUDA 工具链。

```bash
export XFORMERS_MARS_CPU_ONLY=1
export BUILD_VERSION=<mars 版本标识，见 AGENTS.md §1>
python setup.py bdist_wheel
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python verify_xformers.py --outdir <结果目录>
```

测试条件：Mars GPU；环境需 `flash_attn`（GPU attention 委派）与 Triton 运行时
（`HPCC_PATH` 等，见 AGENTS.md §4）；逐项测试数据见 [AGENTS.md](AGENTS.md) §6。

## 运行

```bash
pip install xformers-<版本标识>-cp312-cp312-linux_x86_64.whl
python -c "
import torch, xformers
q = torch.randn(2, 128, 8, 64, dtype=torch.float16, device='cuda')
out = xformers.ops.memory_efficient_attention(q, q, q)
print(out.shape)
"
```

- Demo 案例：上方单行注意力示例；`verify_xformers.py` 覆盖全部支持面
- 模型：无端到端模型验证（算子库定位；组件面以 import/构建级验证为准）
- 算子性能：fmha 经 `flash_attn` 委派（性能随该包）；Triton 核为功能级验证，
  未做专项性能基线

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD 许可证）；若对您的研究有帮助，请引用原始工作
（上游 bibtex 见 https://github.com/facebookresearch/xformers#citation ）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.