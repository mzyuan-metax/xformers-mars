# api-coverage — 函数 API 覆盖清单（四态）

**覆盖率 = (支持 + 转支持) / (支持 + 转支持 + 不支持) = 23 / (23 + 0 + 7) = 76.7%**
（「初判不支持」1 项不计入分母；判定依据 `mars/tests/` 真卡实测，run3 2026-12-25）

口径说明：清单 = xformers 公开 API 面（`xformers.ops` / `xformers.triton` /
`xformers.components` / 顶层模块）中**本轮实测的入口 + 文档化缺口**。上游内部
辅助 kernel（`xformers.triton.k_*` 内核模块、`vararg_kernel`、`sum_strided` 等）
不属公开 API 面，不入清单。算子级（`torch.ops.*`）覆盖见 `ops-coverage.md`。

## 支持（✅，真卡验证通过）

### xformers.ops

| # | API | 说明 | 验证 |
|---|---|---|---|
| 1 | `memory_efficient_attention` | GPU attention 主入口（flash 委派） | test_02 三方对拍位级一致 |
| 2 | `LowerTriangularMask` | causal attn_bias | test_02 causal 全 dtype |
| 3 | `fmha.attn_bias.BlockDiagonalMask` | 块对角 bias 构造 | test_06 G6 构造成功（op 执行缺口另计） |
| 4 | `masked_matmul` | 掩码 matmul（bool/additive） | test_03 max_diff=0.0 |
| 5 | `SwiGLU`（模块）+ `swiglu` | CPU 全 dtype + GPU fp32 eager | test_03 max_diff=0.0 |
| 6 | `RMSNorm`（模块） | hcTriton | test_04 9.7e-4 |
| 7 | `rmsnorm.rms_norm`（函数） | hcTriton | test_04 9.3e-4 |

### xformers.triton（`__all__` 公开面）

| # | API | 说明 | 验证 |
|---|---|---|---|
| 8 | `softmax` | hcTriton | test_04 1.5e-5 |
| 9 | `log_softmax` | hcTriton | test_04 1.9e-3 |
| 10 | `layer_norm` | hcTriton | test_04 9.5e-4 |
| 11 | `FusedLayerNorm` | hcTriton 模块 | test_04 9.9e-4 |
| 12 | `dropout` | hcTriton | test_04 置零率 0.5049 |
| 13 | `FusedDropoutBias` | hcTriton 融合 dropout+bias | test_04（run4 起） |
| 14 | `FusedLinear`（activation=None） | hcTriton fused matmul | test_04 4.9e-4 |

### xformers.components

| # | API | 说明 | 验证 |
|---|---|---|---|
| 15 | `build_activation`（GeLU/ReLU 等） | 激活构建 | test_05 数值一致 0.0 |
| 16 | `feedforward.MLP` | 前馈组件 | test_05 vs 分解参考 0.0 |
| 17 | `attention.build_attention`（local） | 注意力构建（CPU 路径；GPU 级联缺口另计） | test_05 形状/finite |
| 18 | `positional_embedding.SinePositionalEmbedding` | 正弦位置编码 | test_05 形状/finite |
| 19 | `positional_embedding.RotaryEmbedding` | RoPE（4D 输入） | test_05 vs 手工路径位级一致 |
| 20 | `residual.PreNorm` | 前置归一化（FusedLayerNorm 分发） | test_05 形状/finite |

### 顶层模块（import 面 + 注册面）

| # | API | 说明 | 验证 |
|---|---|---|---|
| 21 | `xformers.ops` / `xformers.ops.fmha` | 主模块 import | test_01 |
| 22 | `xformers.checkpoint` / `xformers.profiler` / `xformers.sparse` / `xformers.helpers` / `xformers.factory` | 模块 import（factory hydra 路径缺口另计） | test_01/test_05 |
| 23 | `torch.ops.xformers.*`（19）+ `xformers_flash::*`（2） | op 注册面全 present | test_01 |

## 不支持（❌，原因具体）

| # | API | 不支持原因 |
|---|---|---|
| 1 | `ops.index_select_cat` / `ops.scaled_index_add` | 底层 indexing 算子仅 schema 无实现（上游 CUDA-only .cu 未随构建提供；参考 wheel 同缺陷）。test_06 G3 |
| 2 | `components.attention.build_attention("blocksparse")` | `triton.ops.blocksparse` 在 Triton 3.x 移除（hcTriton 3.6 线）；import 守护后注册缺失 → KeyError。test_06 G5 |
| 3 | `ops.fmha.cutlass.FwOp/BwOp` 直接调用 | cutlass CUDA 核无实现（蓝图不含；GPU attention 走 flash 委派）。test_06 G1 |
| 4 | `ops.fmha.decoder` / `small_k` / `triton_splitk` fmha op | 无 CUDA 实现（decoder 另需 BlockDiagonal 系 bias）。test_06 G6。蓝图口径 |
| 5 | `SwiGLU` GPU fp16/bf16（fused 路径） | fused/packed CUDA 核无实现且派发不回落（参考 wheel 同缺陷）；fp32 走 eager 可用、CPU 全 dtype 可用。test_06 G2 |
| 6 | `components.attention.build_attention("local")` GPU 路径 | 掩码构建经 `sddmm_sputnik`（仅 CPU 实现）→ GPU 级联 NotImplementedError；CPU 路径可用。test_06 G10 |
| 7 | `xformers.factory` hydra 配置路径 | 需另装 `hydra-core`（上游未声明该依赖；import 本体不依赖）。环境级缺口 |

## 初判不支持（⏳ 待深挖，不计入分母）

| # | 项 | 初判依据 | 疑似原因 | 后续调研方向 |
|---|---|---|---|---|
| 1 | `ops.rope_padded` | test_06 G9：hcTriton `tl.math.pow` 未注册 | 平台 Triton API 面缺口 | triton-mars 补注册或核内重写 |

## 转支持（⬆️）

暂无。

## 关联

- 算子清单：`ops-coverage.md`；已知问题：`mars/docs/KNOWN-ISSUES.md`
- 差异与委派面：`mars/docs/PORT-DIFF.md`；测试用法：`mars/docs/TESTING.md`
