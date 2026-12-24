# ops-coverage — 算子覆盖清单（四态）

**覆盖率 = (支持 + 转支持) / (支持 + 转支持 + 不支持) = 14 / (14 + 0 + 14) = 50.0%**
（「初判不支持」2 项不计入分母，单列待深挖；判定依据 `mars/tests/` 真卡实测，run3 2026-12-25）

口径说明：本清单覆盖 `torch.ops.xformers.*` / `xformers_flash::*` 注册面（19 + 2）
与 `xformers.triton` / `xformers.ops` Triton 核面。「不支持」项中 cutlass/CUDA 核族
属**参考 wheel 蓝图本身不含**（其 GPU attention 即委派 flash_attn）——诚实缺口，非缺陷回归；
逐项原因见下。

## 支持（✅，真卡验证通过）

| # | 算子/核 | 说明 | 验证方式/结果 |
|---|---|---|---|
| 1 | `xformers_flash::flash_fwd` | GPU attention 前向（委派 flash_attn 2.6.3） | test_02：fp16/bf16/fp32 fwd+causal vs SDPA/flash 直调，fp16/bf16 位级一致（0.0） |
| 2 | `xformers_flash::flash_bwd` | GPU attention 反向（委派） | test_02：fp16/bf16 梯度 vs flash 直调位级一致（0.0）、全 finite |
| 3 | `matmul_with_mask`（masked_matmul） | bool/additive 掩码 matmul，CPU + CUDA（ATen 通用核） | test_03：4 用例 max_diff=0.0 |
| 4 | `sddmm_sputnik` | 稀疏 CSR 稀疏-稠密 matmul（CPU） | test_03：vs 手写参考 max_diff=0.0 |
| 5 | `spmm_sputnik` | 稀疏-稠密 spmm（CPU） | test_03：max_diff=0.0 |
| 6 | `sparse_softmax_sputnik` | CSR 行 softmax（CPU） | test_03：row-sum=1 校验 + max_diff=0.0 |
| 7 | `sparse_softmax_backward_sputnik` | CSR softmax 反向（CPU） | test_03：finite 校验 |
| 8 | triton `softmax` | hcTriton 核 | test_04：fp16 vs fp32 参考 1.5e-5 |
| 9 | triton `log_softmax` | hcTriton 核 | test_04：1.9e-3 |
| 10 | triton `layer_norm` | hcTriton 核 | test_04：9.5e-4 |
| 11 | triton `FusedLayerNorm` | hcTriton 融合模块 | test_04：9.9e-4 |
| 12 | triton `RMSNorm` / `rms_norm` | hcTriton 核（模块 + 函数） | test_04：9.7e-4 / 9.3e-4 |
| 13 | triton `dropout` | hcTriton 核 | test_04：p=0.5 置零率 0.5049 + 缩放校验 |
| 14 | triton `FusedLinear`（纯 matmul） | hcTriton fused matmul（activation=None） | test_04：vs fp32 参考 4.9e-4 |

## 不支持（❌，原因具体）

| # | 算子 | 不支持原因 |
|---|---|---|
| 1 | `efficient_attention_forward_cutlass` | 无 CUDA 实现（schema 注册、调用 NotImplementedError）。参考 wheel 蓝图不含 cutlass 核（其 GPU attention 委派 flash_attn）→ 诚实缺口。test_06 G1 |
| 2 | `efficient_attention_backward_cutlass` | 同上。蓝图口径 |
| 3 | `efficient_attention_forward_small_k` | 同上（small_k 变体无 CUDA 实现）。蓝图口径 |
| 4 | `efficient_attention_backward_small_k` | 同上。蓝图口径 |
| 5 | `efficient_attention_forward_decoder` | 无 CUDA 实现（decoder 另需 BlockDiagonal 系 bias）。test_06 G6。蓝图口径 |
| 6 | `index_select` | 仅 schema、无任何实现（上游实现为 CUDA-only .cu，未随本构建提供；参考 wheel 同样不可用——取证发现的参考缺陷）。test_06 G3 |
| 7 | `scaled_index_addF` | 同上。test_06 G3 |
| 8 | `scaled_index_addB` | 同上 |
| 9 | `swiglu_packedw` | packed-weight fused CUDA 核无实现；CPU 模块路径走 eager 分解（功能由 SwiGLU 模块承载，见 api-coverage） |
| 10 | `dual_gemm_silu_identity_mul` | fused CUDA 核无实现 → GPU fp16/bf16 swiglu 派发选中该核报 NotImplementedError（参考 wheel 同缺陷：不回落）。test_06 G2 |
| 11 | `silu_bw_fused` | fused CUDA 反向核无实现。蓝图口径 |
| 12 | `gemm_fused_operand_sum` | fused CUDA 核无实现。蓝图口径 |
| 13 | `_temp_dropout` | CUDA 核无实现（Triton `dropout` 为可用替代，见支持 #13） |
| 14 | `_cutlass_rand_uniform` | cutlass CUDA 辅助核无实现。蓝图口径 |

## 初判不支持（⏳ 待深挖，不计入分母）

| # | 项 | 初判依据 | 疑似原因 | 后续调研方向 |
|---|---|---|---|---|
| 1 | `xformers.ops.rope_padded` | test_06 G9：`AttributeError: triton.language.math has no attribute 'pow'` | hcTriton 3.6 未注册 `tl.math.pow` | triton-mars 后端补 `tl.math.pow`，或核内改 `x*x` 幂展开重写 |
| 2 | `FusedLinear` 激活融合分支（GeLU 等） | test_06 G8：fused_matmul 内 `gelu(acc)` CompilationError（纯 matmul 正常） | hcTriton 对激活函数（gelu→tanh→tl.sigmoid）在 fused matmul 内联场景的编译缺口 | 隔离激活核单测定位；评估激活外置替代（MLP eager 路径已验证） |

## 转支持（⬆️）

暂无。

## 关联

- 缺口定界用例：`mars/tests/test_06_gap_boundaries.py`（G1-G10，PASS=缺口确认）
- 已知问题：`mars/docs/KNOWN-ISSUES.md`（KI-XF-09/10/11/12）
- 差异与委派面：`mars/docs/PORT-DIFF.md` §4/§5
