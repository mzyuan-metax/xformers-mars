# xformers-mars

[English](README.md)

## 1. 概述

xFormers 是 Meta AI Research 开源的可组合 Transformer 算子与组件库：提供
memory-efficient attention（`xformers.ops.memory_efficient_attention`）、可插拔
attention 组件（local / global tokens / lambda / linformer / nystrom / favor 等）、
feed-forward（MLP / SwiGLU）、位置编码（rotary / sine / vocab）、checkpoint 工具，
以及一批 Triton 加速核（softmax / layer_norm / RMSNorm / dropout / fused linear）。

> 上游源：[facebookresearch/xformers](https://github.com/facebookresearch/xformers)（BSD 许可证）。
> 上游 README 原样备份于 [mars/README.orig.md](mars/README.orig.md)。

本仓库是 xformers 0.0.22 在 Mars HTHPCC 软件栈上的源码移植：

1. **Python 面完整保留**：算子面、组件面与注册体系按上游保留
2. **native 扩展为纯 CPU C++**：g++ 直编（CPU-only 门控，13 个编译单元），无设备代码
3. **GPU attention 经 `flash_attn` 包委派**：`memory_efficient_attention` 在 GPU 上
   派发至外部 flash-attention 包
4. **Triton 核走 hcTriton**：运行时 JIT 编译到 Mars GPU
5. **cutlass/CUDA 面为诚实缺口**：参考蓝图本身不含这些核，缺口如实呈现、不夸大

**版本**：

**版本**：

| 分支 | 上游版本 | 状态 | 要点 |
|---|---|---|---|
| `main` | 0.0.22 | 支持 | 当前版本线：CPU-only native + flash_attn 委派 + hcTriton 核 |
| `0.0.22` | 0.0.22 | 支持 | 与 main 同内容的版本分支 |

## 2. 特性

**支持**：

- `xformers.ops.memory_efficient_attention`（前向 / causal / 反向）：GPU 上经
  `flash_attn` 包委派执行，fp16 / bf16 / fp32 输入（fp32 经 bf16 路径计算后还原
  fp32 输出）；fp16/bf16 输出与 `flash_attn` 直调及 torch SDPA 参考**位级一致**
- CPU native 算子（`xformers._C`，纯 C++ 构建）：`masked_matmul`（CPU + CUDA，
  经 ATen 通用核）、sputnik 稀疏算子 `sddmm_sputnik` / `spmm_sputnik` /
  `sparse_softmax_sputnik`（+backward，CPU）
- Triton 核（hcTriton 后端）：`softmax` / `log_softmax` / `layer_norm` /
  `FusedLayerNorm` / `RMSNorm` / `dropout` / `FusedDropoutBias` / `FusedLinear`
  （fused matmul；激活融合分支为已知平台缺口）
- SwiGLU：CPU 全 dtype；GPU fp32（eager 回退路径）
- 完整 Python API 面：`components`（attention / feedforward / positional embedding /
  residual 组件与注册体系）、`ops`、`triton`、`sparse`、`checkpoint`、`profiler`、
  `helpers`、`factory`
- fp16 / bf16 / fp32 计算 dtype

**不支持 / 已知限制**：

- cutlass FMHA CUDA 核（SM80 32-lane MMA 范式）：不移植，GPU attention 委派
  `flash_attn`（与上游「dispatch 到其他库」设计一致）。参考 wheel 蓝图本身不含
  这些核——诚实缺口，非缺陷回归
- swiglu fused / packed-weight CUDA 核：GPU fp16/bf16 swiglu 不可用（fp32 走
  eager；CPU 全 dtype 可用）
- indexing 算子（`index_select` / `scaled_index_add`）：仅 schema、无实现
  （上游 CUDA-only 实现未随本构建提供；参考 wheel 同样不可用）
- sputnik 稀疏算子的 CUDA 后端：仅 CPU 实现（因此 `local` attention 组件在 CPU
  运行，其 GPU 路径级联至此缺口）
- blocksparse attention 组件：依赖的 `triton.ops.blocksparse` 在 Triton 3.x 不存在
  （import 链已守护）
- `rope_padded` 与 `FusedLinear` 激活融合分支：hcTriton 编译器缺口（`tl.math.pow`
  未注册；激活内联编译错误）——初判不支持，待深挖
- `xformers.factory` 的 hydra 配置路径需另装 `hydra-core`（上游未声明；import
  本体不依赖）
- FP8 / FP4：非本硬件世代支持，本版本线无相关核面

## 3. 功能

核心功能与使用场景：

- **Memory-efficient attention**（库的旗舰能力）：Mars GPU 上经 flash-attn 委派的
  缩放点积注意力，含 causal 掩码、反向、3D（BMK 遗留）输入、head_dim 128 与
  1024 长度序列
- **可组合 transformer 组件**：激活构建器、MLP 前馈、注意力构建器（注册体系）、
  位置编码（sine / rotary）、PreNorm 残差包装
- **Triton 加速核**（经 hcTriton）：softmax 族、layer norm 族、RMSNorm、dropout 族、
  fused linear（matmul）
- **稀疏工具**：sputnik CSR 算子（CPU）、CSR 张量工具

**测试覆盖情况**（真机 Mars GPU 实测；清单见 `mars/reports/`，复现入口
`mars/tests/run_all.sh`，逐项数据见 [AGENTS.md](AGENTS.md) §6）：

- 算子：14/28 支持，覆盖率 50.0%——GPU attention 委派（fmha 三方对拍 fp16/bf16
  位级一致）、CPU native（masked_matmul / sputnik / swiglu）、hcTriton 核全过；
  cutlass/CUDA 核族为参考蓝图不含的诚实缺口（14 项，原因逐项见
  [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)）
- 函数 API：23/30 支持，支持率 76.7%——ops/components/triton 公开面实测；
  缺口逐项见 [mars/reports/api-coverage.md](mars/reports/api-coverage.md)

## 4. 提示词

```text
在 Mars HTHPCC 真机上从源码构建并验证 xformers-mars：
  1. 检测环境：Mars GPU 驱动与 HTHPCC SDK 在位（ht-smi）；
  2. 获取源码：git clone https://github.com/mzyuan-metax/xformers-mars.git；
  3. 编译安装：
       export HPCC_PATH=/opt/hpcc
       export XFORMERS_MARS_CPU_ONLY=1
       export BUILD_VERSION=<mars 版本标识，见 AGENTS.md 第 1 节>
       python setup.py bdist_wheel
       pip install --no-index --no-deps dist/xformers-*.whl
  4. 验证并运行 Demo：
       bash mars/tests/run_all.sh    # 一键功能测试（六套件）
       python mars/samples/attention_mea/demo.py
约束：HPCC_PATH 必须先于 import torch；GPU 测试 flock 排队、精确 PID 清理；
完整提示词见 mars/PROMPT.md。
```

完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

native 扩展为纯 C++ 编译（`XFORMERS_MARS_CPU_ONLY=1` 门控），无需 CUDA 工具链：

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HPCC_PATH=/opt/hpcc
export XFORMERS_MARS_CPU_ONLY=1
export BUILD_VERSION=<mars 版本标识，见 AGENTS.md 第 1 节>
python setup.py bdist_wheel
pip install --no-index --no-deps dist/xformers-*.whl
```

详细环境、依赖与注意事项见 [mars/QUICK_START.md](mars/QUICK_START.md)。

## 6. 验证

```bash
bash mars/tests/run_all.sh            # 全量（GPU + CPU；flock 排队）
bash mars/tests/run_all.sh --skip-gpu # 仅 CPU 可跑面
```

测试条件：Mars GPU；环境需 `flash_attn`（GPU attention 委派）与 Triton 运行时
（`HPCC_PATH` 等，见 [AGENTS.md](AGENTS.md) §4）。逐项数据见
[AGENTS.md](AGENTS.md) §6；套件构成与判读见
[mars/docs/TESTING.md](mars/docs/TESTING.md)。

## 7. 运行（Demo）

```bash
export HPCC_PATH=/opt/hpcc
python mars/samples/attention_mea/demo.py      # attention 三方对拍
python mars/samples/triton_kernels/demo.py     # hcTriton 核示例
```

Demo 案例清单见 [mars/samples/README.md](mars/samples/README.md)；详细运行说明
见 [mars/QUICK_START.md](mars/QUICK_START.md)。

- 模型：无端到端模型验证（算子库定位；组件面以 import/构建级验证为准）
- 算子性能：fmha 经 `flash_attn` 委派（性能随该包）；吞吐绝对值与委派开销见
  [mars/PERF.md](mars/PERF.md)

## 8. Requirements

- **硬件**：Mars GPU
- **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（驱动与 SDK 预装）
- **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| PyTorch（hpcc 构建） | 2.13.1 | Mars HTHPCC 栈提供 |
| Triton（hcTriton） | 3.6 | Mars HTHPCC 栈提供（运行时 JIT） |
| [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) | 2.6.3 | GPU attention 委派目标 |
| numpy / scipy | 2.5.5 / 1.18.1 | 运行依赖 |
| tqdm | 4.70.2 | flash_attn import 链依赖 |

精确版本锁定见 [mars/requirements.txt](mars/requirements.txt)；安装脚本
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD 许可证）；若对您的研究有帮助，请引用
原始工作（上游 bibtex 见
https://github.com/facebookresearch/xformers#citation ）。

## 免责声明 / Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.