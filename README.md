# xformers-mars

[中文版](README_CN.md)

## 1. 概述

xFormers is Meta AI Research's composable Transformer operators and components
library: memory-efficient attention (`xformers.ops.memory_efficient_attention`),
pluggable attention components (local / global tokens / lambda / linformer /
nystrom / favor, etc.), feed-forward (MLP / SwiGLU), positional embeddings
(rotary / sine / vocab), checkpoint utilities, and a family of Triton-accelerated
kernels (softmax / layer_norm / RMSNorm / dropout / fused linear). This repository
is a source port of xformers 0.0.22 onto the Mars HTHPCC software stack: the Python
operator and component surface is fully preserved, the native extension is built as
pure CPU C++, and GPU attention is delegated to the `flash_attn` package.

> Upstream source: [facebookresearch/xformers](https://github.com/facebookresearch/xformers) (BSD license).
> The upstream README is preserved at [mars/README.orig.md](mars/README.orig.md).

**版本**：

| 分支 | 上游版本 | 状态 | 要点 |
|---|---|---|---|
| `main` | 0.0.22 | 支持 | 当前版本线：CPU-only native + flash_attn 委派 + hcTriton 核 |
| `0.0.22` | 0.0.22 | 支持 | 与 main 同内容的版本分支 |

## 2. 特性

**支持**：

- `xformers.ops.memory_efficient_attention` (forward / causal / backward): delegated
  to the `flash_attn` package on GPU; fp16 / bf16 / fp32 inputs (fp32 is computed via
  a bf16 path and restored to fp32); fp16/bf16 outputs are bit-identical to direct
  `flash_attn` calls and to torch SDPA references
- CPU native operators (`xformers._C`, pure C++ build): `masked_matmul` (CPU + CUDA
  via ATen generic kernels), sputnik sparse operators `sddmm_sputnik` /
  `spmm_sputnik` / `sparse_softmax_sputnik` (+ backward, CPU)
- Triton kernels (hcTriton backend): `softmax` / `log_softmax` / `layer_norm` /
  `FusedLayerNorm` / `RMSNorm` / `dropout` / `FusedDropoutBias` / `FusedLinear`
  (fused matmul; activation-fused variant is a known platform gap)
- SwiGLU: all dtypes on CPU; GPU fp32 via the eager fallback path
- Full Python API surface: `components` (attention / feedforward / positional
  embeddings / residual and the registration system), `ops`, `triton`, `sparse`,
  `checkpoint`, `profiler`, `helpers`, `factory`
- fp16 / bf16 / fp32 compute dtypes

**不支持 / 已知限制**：

- cutlass FMHA CUDA kernels (SM80 32-lane MMA paradigm): not ported; GPU attention
  is delegated to `flash_attn` (consistent with the upstream "dispatch to external
  library" design). The reference wheel blueprint itself does not contain these
  kernels — an honest gap, not a defect regression
- swiglu fused / packed-weight CUDA kernels: GPU fp16/bf16 swiglu is unavailable
  (fp32 goes through eager; all dtypes work on CPU)
- indexing operators (`index_select` / `scaled_index_add`): schema only, no
  implementation (the upstream CUDA-only implementation is not part of this build;
  the reference wheel is likewise unusable)
- sputnik sparse operators' CUDA backend: CPU implementation only (hence the
  `local` attention component runs on CPU; its GPU path cascades to this gap)
- blocksparse attention component: the required `triton.ops.blocksparse` does not
  exist in Triton 3.x (import chain guarded)
- `rope_padded` and the `FusedLinear` activation-fused branch: hcTriton compiler
  gaps (`tl.math.pow` not registered; activation inlining compile error) —
  preliminary assessment, pending deeper investigation
- `xformers.factory` hydra configuration path requires `hydra-core` separately
  (not declared upstream; the import itself does not depend on it)
- FP8 / FP4: not supported by this hardware generation; no related kernel surface
  in this version line

## 3. 功能

Core capabilities and usage scenarios:

- **Memory-efficient attention** (the library's headline feature): scaled-dot-product
  attention with flash-attn delegation on Mars GPU, including causal masking,
  backward, 3D (BMK legacy) inputs, head_dim 128, and 1024-length sequences
- **Composable transformer components**: activation builders, MLP feed-forward,
  attention builders (registration-based), positional embeddings (sine / rotary),
  pre-norm residual wrappers
- **Triton-accelerated kernels** via hcTriton: softmax family, layer norm family,
  RMSNorm, dropout family, fused linear (matmul)
- **Sparse utilities**: sputnik CSR operators (CPU), CSR tensor helpers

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
On a Mars HTHPCC machine, build and verify xformers-mars from source:
  export HPCC_PATH=/opt/hpcc
  export XFORMERS_MARS_CPU_ONLY=1
  export BUILD_VERSION=<mars version identifier, see AGENTS.md section 1>
  python setup.py bdist_wheel
  pip install --no-index --no-deps dist/xformers-*.whl
  bash mars/tests/run_all.sh          # one-click functional tests (6 suites)
  python mars/samples/attention_mea/demo.py
Constraints: HPCC_PATH must be set before importing torch; queue GPU work with
flock and clean up by exact PID; see mars/PROMPT.md for the full prompt.
```

完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

native 扩展为纯 C++ 编译（`XFORMERS_MARS_CPU_ONLY=1` 门控），无需 CUDA 工具链：

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HPCC_PATH=/opt/hpcc
export XFORMERS_MARS_CPU_ONLY=1
export BUILD_VERSION=<mars version identifier, see AGENTS.md section 1>
python setup.py bdist_wheel
pip install --no-index --no-deps dist/xformers-*.whl
```

详细环境、依赖与注意事项见 [mars/QUICK_START.md](mars/QUICK_START.md)。

## 6. 验证

```bash
bash mars/tests/run_all.sh            # full suite (GPU + CPU; flock queueing)
bash mars/tests/run_all.sh --skip-gpu # CPU-runnable surface only
```

测试条件：Mars GPU；环境需 `flash_attn` (GPU attention delegation) and the Triton
runtime (`HPCC_PATH` etc., see [AGENTS.md](AGENTS.md) §4). Per-case data in
[AGENTS.md](AGENTS.md) §6; suite layout and interpretation in
[mars/docs/TESTING.md](mars/docs/TESTING.md).

## 7. 运行（Demo）

```bash
export HPCC_PATH=/opt/hpcc
python mars/samples/attention_mea/demo.py      # attention three-way comparison
python mars/samples/triton_kernels/demo.py     # hcTriton kernel samples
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
| PyTorch (hpcc build) | 2.13.1 | Mars HTHPCC 栈提供 |
| Triton (hcTriton) | 3.6 | Mars HTHPCC 栈提供（运行时 JIT） |
| [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) | 2.6.3 | GPU attention 委派目标 |
| numpy / scipy | 2.5.5 / 1.18.1 | 运行依赖 |
| tqdm | 4.70.2 | flash_attn import 链依赖 |

精确版本锁定见 [mars/requirements.txt](mars/requirements.txt)；安装脚本
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE) (BSD license); if this work helps your research,
please cite the original work (upstream bibtex at
https://github.com/facebookresearch/xformers#citation ).

## 免责声明 / Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.