# xformers-mars

[中文版](README_CN.md)

## 1. Overview

xFormers is Meta AI Research's composable Transformer operators and components
library: memory-efficient attention (`xformers.ops.memory_efficient_attention`),
pluggable attention components (local / global tokens / lambda / linformer /
nystrom / favor, etc.), feed-forward (MLP / SwiGLU), positional embeddings
(rotary / sine / vocab), checkpoint utilities, and a family of Triton-accelerated
kernels (softmax / layer_norm / RMSNorm / dropout / fused linear).

> Upstream source: [facebookresearch/xformers](https://github.com/facebookresearch/xformers) (BSD license).
> The upstream README is preserved at [mars/README.orig.md](mars/README.orig.md).

This repository is a source port of xformers 0.0.22 onto the Mars HTHPCC software
stack:

1. **Python surface fully preserved** — the operator, component, and registration
   surface is kept as upstream
2. **Native extension as pure CPU C++** — compiled with g++ under a CPU-only gate
   (13 translation units); no device code
3. **GPU attention delegated to the `flash_attn` package** —
   `memory_efficient_attention` dispatches to the external flash-attention package
   on GPU
4. **Triton kernels via hcTriton** — runtime JIT compilation to Mars GPU
5. **Honest gaps on the cutlass/CUDA surface** — the reference blueprint itself
   does not contain these kernels; gaps are documented as-is, not overstated

**Versions**:

| Branch | Upstream version | Status | Highlights |
|---|---|---|---|
| `main` | 0.0.22 | Supported | Current version line: CPU-only native + flash_attn delegation + hcTriton kernels |
| `0.0.22` | 0.0.22 | Supported | Version branch with the same content as main |

## 2. Features

**Supported**:

1. `xformers.ops.memory_efficient_attention` (forward / causal / backward):
   delegated to the `flash_attn` package on GPU; fp16 / bf16 / fp32 inputs (fp32 is
   computed via a bf16 path and restored to fp32); fp16/bf16 outputs are
   bit-identical to direct `flash_attn` calls and to torch SDPA references
2. CPU native operators (`xformers._C`, pure C++ build): `masked_matmul` (CPU +
   CUDA via ATen generic kernels), sputnik sparse operators `sddmm_sputnik` /
   `spmm_sputnik` / `sparse_softmax_sputnik` (+ backward, CPU)
3. Triton kernels (hcTriton backend): `softmax` / `log_softmax` / `layer_norm` /
   `FusedLayerNorm` / `RMSNorm` / `dropout` / `FusedDropoutBias` / `FusedLinear`
   (fused matmul; the activation-fused variant is a known platform gap)
4. SwiGLU: all dtypes on CPU; GPU fp32 via the eager fallback path
5. Full Python API surface: `components` (attention / feedforward / positional
   embeddings / residual and the registration system), `ops`, `triton`, `sparse`,
   `checkpoint`, `profiler`, `helpers`, `factory`
6. fp16 / bf16 / fp32 compute dtypes

**Not supported / known limitations**:

1. cutlass FMHA CUDA kernels (SM80 32-lane MMA paradigm): not ported; GPU attention
   is delegated to `flash_attn` (consistent with the upstream "dispatch to external
   library" design). The reference wheel blueprint itself does not contain these
   kernels — an honest gap, not a defect regression
2. swiglu fused / packed-weight CUDA kernels: GPU fp16/bf16 swiglu is unavailable
   (fp32 goes through eager; all dtypes work on CPU)
3. indexing operators (`index_select` / `scaled_index_add`): schema only, no
   implementation (the upstream CUDA-only implementation is not part of this build;
   the reference wheel is likewise unusable)
4. sputnik sparse operators' CUDA backend: CPU implementation only (hence the
   `local` attention component runs on CPU; its GPU path cascades to this gap)
5. blocksparse attention component: the required `triton.ops.blocksparse` does not
   exist in Triton 3.x (import chain guarded)
6. `rope_padded` and the `FusedLinear` activation-fused branch: hcTriton compiler
   gaps (`tl.math.pow` not registered; activation inlining compile error) —
   preliminary assessment, pending deeper investigation
7. `xformers.factory` hydra configuration path requires `hydra-core` separately
   (not declared upstream; the import itself does not depend on it)
8. FP8 / FP4: not supported by this hardware generation; no related kernel surface
   in this version line

## 3. Capabilities

Core capabilities and usage scenarios:

1. **Memory-efficient attention** (the library's headline feature): scaled-dot-product
   attention with flash-attn delegation on Mars GPU, including causal masking,
   backward, 3D (BMK legacy) inputs, head_dim 128, and 1024-length sequences
2. **Composable transformer components**: activation builders, MLP feed-forward,
   attention builders (registration-based), positional embeddings (sine / rotary),
   pre-norm residual wrappers
3. **Triton-accelerated kernels** via hcTriton: softmax family, layer norm family,
   RMSNorm, dropout family, fused linear (matmul)
4. **Sparse utilities**: sputnik CSR operators (CPU), CSR tensor helpers

**Test coverage** (measured on real Mars GPU; checklists in `mars/reports/`,
one-click runner `mars/tests/run_all.sh`, per-case data in [AGENTS.md](AGENTS.md) §6):

1. Operators: 14/28 supported, coverage 50.0% — GPU attention delegation (three-way
   fmha comparison, bit-identical for fp16/bf16), CPU native (masked_matmul /
   sputnik / swiglu), and all hcTriton kernels pass; the cutlass/CUDA kernel family
   is an honest gap absent from the reference blueprint (14 items, per-item reasons
   in [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md))
2. Function APIs: 23/30 supported, support rate 76.7% — measured on the public
   ops/components/triton surface; gaps itemized in
   [mars/reports/api-coverage.md](mars/reports/api-coverage.md)

## 4. Prompt

```text
On a Mars HTHPCC machine, build and verify xformers-mars from source:
  1. Check the environment: Mars GPU driver and HTHPCC SDK are in place (ht-smi);
  2. Get the source: git clone https://github.com/mzyuan-metax/xformers-mars.git;
  3. Build and install:
       export HPCC_PATH=/opt/hpcc
       export XFORMERS_MARS_CPU_ONLY=1
       export BUILD_VERSION=<mars version identifier, see AGENTS.md section 1>
       python setup.py bdist_wheel
       pip install --no-index --no-deps dist/xformers-*.whl
  4. Verify and run the demo:
       bash mars/tests/run_all.sh
       python mars/samples/attention_mea/demo.py
Constraints: HPCC_PATH must be set before importing torch; queue GPU work with
flock and clean up by exact PID; see mars/PROMPT.md for the full prompt.
```

See [mars/PROMPT.md](mars/PROMPT.md) for the full version and constraints.

## 5. Build

The native extension compiles as pure C++ (gated by `XFORMERS_MARS_CPU_ONLY=1`);
no CUDA toolchain is required:

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HPCC_PATH=/opt/hpcc
export XFORMERS_MARS_CPU_ONLY=1
export BUILD_VERSION=<mars version identifier, see AGENTS.md section 1>
python setup.py bdist_wheel
pip install --no-index --no-deps dist/xformers-*.whl
```

See [mars/QUICK_START.md](mars/QUICK_START.md) for detailed environment,
dependencies, and notes.

## 6. Verify

```bash
bash mars/tests/run_all.sh            # full suite (GPU + CPU; flock queueing)
bash mars/tests/run_all.sh --skip-gpu # CPU-runnable surface only
```

Test conditions: Mars GPU; the environment requires `flash_attn` (GPU attention
delegation) and the Triton runtime (`HPCC_PATH` etc., see [AGENTS.md](AGENTS.md)
§4). Per-case data in [AGENTS.md](AGENTS.md) §6; suite layout and interpretation
in [mars/docs/TESTING.md](mars/docs/TESTING.md).

## 7. Run (Demo)

```bash
export HPCC_PATH=/opt/hpcc
python mars/samples/attention_mea/demo.py      # attention three-way comparison
python mars/samples/triton_kernels/demo.py     # hcTriton kernel samples
```

See [mars/samples/README.md](mars/samples/README.md) for the demo case list; see
[mars/QUICK_START.md](mars/QUICK_START.md) for detailed run instructions.

- Models: no end-to-end model verification (operator-library positioning; the
  component surface is verified at the import/build level)
- Operator performance: fmha is delegated to `flash_attn` (performance follows that
  package); absolute throughput and delegation overhead in [mars/PERF.md](mars/PERF.md)

## 8. Requirements

- **Hardware**: Mars GPU
- **Software baseline**: HTHPCC SDK ≥ 3.10.2.6 (driver and SDK preinstalled)
- **Key dependencies**:

| Dependency | Version | Notes |
|---|---|---|
| PyTorch (hpcc build) | 2.13.1 | Provided by the Mars HTHPCC stack |
| Triton (hcTriton) | 3.6 | Provided by the Mars HTHPCC stack (runtime JIT) |
| [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) | 2.6.3 | GPU attention delegation target |
| numpy / scipy | 2.5.5 / 1.18.1 | Runtime dependencies |
| tqdm | 4.70.2 | flash_attn import-chain dependency |

See [mars/requirements.txt](mars/requirements.txt) for exact version pinning;
installer script [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)
(offline-aware).

## 9. Release status

Each version is published as a tag with a prebuilt wheel attached; see the
[Releases](https://github.com/mzyuan-metax/xformers-mars/releases) page.
License and citation: see [LICENSE](LICENSE) (BSD license); if this work helps
your research, please cite the original work (upstream bibtex at
https://github.com/facebookresearch/xformers#citation ).

## 免责声明 / Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
