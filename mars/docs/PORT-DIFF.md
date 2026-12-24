# PORT-DIFF — xformers-mars 相对上游差异清单

基线：facebookresearch/xformers **0.0.22**（BSD）。原则：Python 面完整保留、
native 面按目标栈能力裁剪、GPU attention 委派外部包。以下为人可读差异清单。

## 1. 构建系统改动

| 位置 | 差异 | 说明 |
|---|---|---|
| `setup.py` | 新增 `XFORMERS_MARS_CPU_ONLY=1` 门控 | 置 1 时 `_C` 扩展只用纯 C++ 源（`xformers/csrc/**/*.cpp` 13 个，g++ 直编）：跳过 CUTLASS 子模块检查、不编 `.cu`（63 个）、不建 vendored flash-attention 扩展、`cpp_lib.json` `cuda: null`。native 无设备代码（test_01 核验 `_C.so` 无 `.nv_fatbin`/`.nv_info` 段） |
| `setup.py` | `xformers/_flash_attn` 嵌入副本不打包 | 参考 wheel 含 47 文件（flash-attn 2.5.3 源码）但全树无代码引用、且其 `__init__` 反向 import 顶层 `flash_attn`（死捆绑）；本仓 setup.py 子模块缺失时自动跳过 |
| `requirements.txt` | 对齐参考 wheel METADATA 依赖面 | numpy/scipy/pytest/setuptools/flash_attn |

## 2. Python 适配（参考 wheel 6 处，逐字复刻）

| 文件 | 适配 |
|---|---|
| `xformers/_cpp_lib.py` | 加载失败 warning → debug 级 |
| `xformers/ops/fmha/__init__.py` | `_ensure_flash_compatible_layout`：stride 对齐 8 + fp32→bf16 转换，出口还原 fp32 |
| `xformers/ops/fmha/common.py` | `_built_with_cuda` 门控注释掉 |
| `xformers/ops/fmha/flash.py` | flash_attn 2.6 API 签名适配 + `SUPPORTED_MAX_K` 256→512 |
| `xformers/helpers/hierarchical_configs.py` | 未用变量删除 |
| `xformers/benchmarks/benchmark_mem_eff_attention.py` | benchmark case 调整（含 fp32 case 与 bw 基准注释） |

## 3. 本仓自有适配（优于参考 wheel）

| 文件 | 适配 | 说明 |
|---|---|---|
| `xformers/components/attention/blocksparse.py`、`core.py` | `triton.ops.blocksparse` 导入 try/except 守护 | 未守护时 `import xformers.components` 整链崩溃（参考 wheel 即此状态）；守护后组件面其余部分可用 |

## 4. GPU attention 委派面（核心架构决策）

- **委派链**：`xformers.ops.memory_efficient_attention` → `fmha.dispatch`（flash 优先）
  → `fmha.flash.FwOp/BwOp` → `torch.ops.xformers_flash::flash_fwd/flash_bwd`
  → `flash_attn` 包（本仓验证用 2.6.3 hpcc 构建，即 flash-attention-mars）。
- **三方一致性**（test_02，真卡）：xformers 委派 vs `flash_attn.flash_attn_func` 直调
  vs `torch.nn.functional.scaled_dot_product_attention` —— fp16/bf16 fwd/causal/bwd
  **位级一致（max_abs_diff = 0.0）**；fp32 经 bf16 转换路径（vs fp32 SDPA fwd 5.3e-3 /
  causal 1.2e-2，精度按 bf16 计；flash_attn 直调拒 fp32——「only support fp16 and bf16」，
  印证转换必要性）。
- **形状面**：4D [B,S,H,D] / 3D BMK [B,M,K]（遗留格式，内部 unsqueeze(2) 单头化）/
  head_dim 128 / seqlen 1024 全过（vs SDPA 位级一致）。

## 5. 缺口定界（诚实缺口，非缺陷回归）

**蓝图口径**：参考 wheel 的 `_C.so`（500,480 B）本身即 CPU-only（13 .cpp、无设备代码、
`cpp_lib.json` `cuda: null`、构建路径厂商私有树）——cutlass/CUDA 核**不在参考蓝图内**，
其 GPU attention 即委派 flash_attn。本仓与参考蓝图一致或更宽：

| 缺口 | 本仓状态 | 参考 wheel 状态 | 定界用例 |
|---|---|---|---|
| cutlass FMHA CUDA 核（forward/backward/decoder/small_k） | schema 注册、调用报 NotImplementedError；GPU attention 走 flash 委派 | 同（蓝图不含） | test_06 G1/G6 |
| swiglu fused/packed CUDA 核 | GPU fp16/bf16 报 NotImplementedError（派发选中缺失核且不回退）；CPU 全 dtype + GPU fp32 eager 可用 | 同缺陷 | test_06 G2、test_03 |
| indexing 算子（index_select/scaled_index_addF/B） | 仅 schema、无实现（上游 CUDA-only .cu 未随构建提供） | 同样不可用（取证发现的参考缺陷） | test_06 G3 |
| sputnik 稀疏算子 CUDA 后端 | 仅 CPU 实现 | 同 | test_06 G4/G10 |
| blocksparse attention 组件 | import 守护后不可用（triton.ops.blocksparse 缺失） | import 链死（更差） | test_06 G5 |
| `xformers.factory` hydra 配置路径 | 需另装 hydra-core（上游未声明；import 本体不依赖） | 同 | —（import 面已验证） |
| FusedLinear 激活融合分支 | hcTriton CompilationError（纯 matmul 融合可用） | 参考 wheel 同路径未测（hcTriton 平台缺口） | test_06 G8 |
| rope_padded | hcTriton `tl.math.pow` 未注册 → 编译失败 | 同（平台缺口） | test_06 G9 |

**平台边界（非 xformers 缺口）**：hcPyTorch TensorExpr fuser 融合核 `mcr/hc_runtime.h`
缺失（KI-XF-09，test_06 G7 定界）。

## 6. 删除/裁剪的上游文件

无删除。`attention/cuda/**`、`indexing/*.cu`、`swiglu/cuda/**`、`nvcc_info.cu`
**保留在树内**但不参与 CPU_ONLY 构建（setup.py 门控排除）。

## 7. 硬件/量化门控

- 本版本线无量化 kernel 面（fp16/bf16/fp32）——量化门控 N/A；
  INT8/FP16/BF16 在硬件规格内、INT4（AWQ/W4A16/GPTQ-INT4）为硬件能力但 xformers 0.0.22 无对应核；
- FP8/FP4：非本硬件世代支持，本版本线无相关路径；
- fp32 fmha 经 bf16 转换计算（参考 wheel 语义复刻）：精度按 bf16 计。
