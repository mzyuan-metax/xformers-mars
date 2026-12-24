# TESTING — mars/tests/ 测试脚本用法与结果判读

## 一键运行

```bash
# 真机（GPU1 + flock 排队；HPCC_PATH/LD_LIBRARY_PATH 自动 export）
bash mars/tests/run_all.sh

# 仅 CPU 可跑面（无 GPU 环境）
bash mars/tests/run_all.sh --skip-gpu

# 指定结果目录
bash mars/tests/run_all.sh --json-out /path/to/results
```

可覆盖环境变量：`VENV`（默认 `/home/test/venv-xformers`）、`CUDA_VISIBLE_DEVICES`
（默认 1）、`HPCC_PATH`（默认 `/opt/hpcc`）、`GPU_LOCK`（默认
`/home/test/.gpu-test.lock`，flock -w 7200 排队）。

## 套件构成（六套件，70 用例）

| 套件 | 覆盖 | 用例数 |
|---|---|---|
| `test_01_imports_ops.py` | import 面（9 模块）+ `_C` 加载（CPU-only 口径）+ `cpp_lib.json` cuda=null + `_C.so` 无设备段 + 19 个 `torch.ops.xformers.*` + 2 个 `xformers_flash` 注册 + 设备信息 | 15 |
| `test_02_fmha_flash.py` | **GPU attention 委派三方对拍**：xformers 委派 vs flash_attn 直调 vs torch SDPA；fp16/bf16/fp32 × fwd/causal/bwd/bwd-causal + 3D BMK + head_dim 128 + seqlen 1024 | 15 |
| `test_03_cpu_native.py` | masked_matmul（bool/additive × CPU/CUDA）、sputnik sddmm/spmm/sparse_softmax(+bwd)、SwiGLU CPU 全 dtype + GPU fp32 eager | 12 |
| `test_04_triton_kernels.py` | hcTriton 核：softmax/log_softmax/layer_norm/FusedLayerNorm/RMSNorm(module+func)/dropout/FusedLinear(纯 matmul) | 8 |
| `test_05_components.py` | 组件面：激活/MLP/local attention(CPU)/SinePositional/RotaryEmbedding/PreNorm/factory import | 8 |
| `test_06_gap_boundaries.py` | **缺口定界（PASS = 文档化缺口行为被确认）**：G1-G10，见下 | 12 |

## 缺口定界口径（test_06）

与其他套件相反：**PASS = 调用按文档抛出异常/不可用**（缺口确认）；若调用意外成功，
说明行为面变化，需重新评估 `mars/reports/` 清单（「初判不支持→转支持」机制入口）。

| 用例 | 缺口 | 预期行为 |
|---|---|---|
| G1 | cutlass FMHA FwOp 直接调用 | NotImplementedError（无 CUDA 实现；蓝图不含） |
| G2 | swiglu GPU fp16/bf16 | NotImplementedError（派发选中缺失 CUDA 核不回落；参考 wheel 同缺陷） |
| G3 | index_select / scaled_index_addF | NotImplementedError（仅 schema 无实现；参考 wheel 同缺陷） |
| G4 | sputnik CUDA 后端 | NotImplementedError（仅 CPU 实现） |
| G5 | blocksparse 组件 | KeyError 'blocksparse'（triton.ops.blocksparse 缺失，import 守护） |
| G6 | decoder fmha op | AssertionError（无 CUDA 实现） |
| G7 | 平台 TensorExpr fuser（KI-XF-09） | RuntimeError mcr/hc_runtime.h（平台边界，非 xformers 缺口） |
| G8 | FusedLinear 激活融合（KI-XF-10） | CompilationError（hcTriton 缺口；纯 matmul 可用） |
| G9 | rope_padded（KI-XF-11） | AttributeError tl.math.pow（hcTriton 缺口） |
| G10 | LocalAttention GPU（KI-XF-12） | NotImplementedError sddmm_sputnik CUDA（G4 级联；CPU 路径可用） |

## 结果判读

- 每套件输出 `[PASS]/[FAIL] <case>` + 末尾 `SUMMARY {total, pass, fail}`；
  JSON 落 `<json-out>/<suite>.json`（含逐 case metrics）。
- runner 末尾 `RUN_ALL: PASS/FAIL`；任一套件 rc≠0 则整体 FAIL。
- 判定阈值（test_02/03/04 硬断言）：fp16/bf16 fmha vs SDPA/flash 直调 ≤2e-2/1e-3
  （实测位级 0.0）；fp32 fmha vs SDPA ≤5e-2（bf16 转换路径）；CPU native ≤1e-5；
  swiglu fp16/bf16 ≤1e-3；Triton 核 vs fp32 参考 ≤2e-3（FusedLinear ≤5e-3）。
- 无 CUDA 环境：test_02/04/06 自动 SKIP（退出码 0），test_01/03/05 CPU 面照跑。

## 双轨/厂商对照

同一套件可在厂商参照 venv 复跑对照（`VENV=/home/test/venv-xformers-vendor`）：
预期差异仅 test_01 的 components/factory/helpers import（参考 wheel 无 blocksparse
守护 → import 链死，本仓守护后可用——「本仓更宽」类别，非回归）；其余套件应与
本仓结果一致或更差（参考 wheel 同蓝图）。
