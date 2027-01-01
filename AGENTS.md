# AGENTS.md — xformers-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：[facebookresearch/xformers](https://github.com/facebookresearch/xformers) 0.0.22
  的 Mars HTHPCC 源码移植。内部版本线见 `version.txt`（`0.0.22`）。
- **Mars 版本**：`xformers0.0.22-hpcc3.10.2.6`（wheel 本地版本段；setuptools 规范化后为
  `+xformers0.0.22.hpcc3.10.2.6`，以 `pip install` 实测可解析为准）。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 htcore（htcore1000 / htcore1500）。
  native 扩展为**纯 CPU C++**（g++ 编译，无设备代码）；Triton 核经 hcTriton 运行时编译到 Mars GPU。
- **迁移概要**：源码移植（非符号转换）。Python 面完整保留（含对参考 wheel 的 6 处 Python 适配的
  逐字复刻，见 §5/§7）；native 面按 `XFORMERS_MARS_CPU_ONLY=1` 门控只编 CPU 子集（13 个 .cpp）；
  GPU attention 经 `flash_attn` 包委派（`xformers.ops.fmha.flash`，需 flash_attn ≥ 2.6）；
  Triton 核走 hcTriton。参考 wheel 取证（解包/符号/oracle/探针）结论见 §7。
- **路线决策**（在案）：xformers 0.0.22 kernel 范式 = CUTLASS 2.x custom-MMA fmha（SM80 32-lane
  `mma.sync`/`ldmatrix`/`cp.async` 内联 PTX，autogen ~50 实例）+ 手写 CUDA sputnik 核 + Triton 核 +
  CPU OpenMP 核。决策：Triton 面 → hcTriton 直移植（实测可用）；cutlass/CUDA 面 → 不移植
  （cu-bridge 无 PTX 指令级翻译、SDK cute 为 assert 桩的架构性不兼容先例；且参考 wheel 蓝图
  本身不含这些核——其 GPU attention 即委派 flash_attn）→ 诚实缺口；CPU 面 → g++ 直编。
  原生重写先例（sage/sparge/hstu 范式）本次未采用——蓝图范围外。
- **分支**：`main`（基线）+ `0.0.22`（版本分支），孤儿单提交。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- 本包为上游源码移植（BSD），无跨栈符号转换环节；`mars-hpcc-convert` 技能不适用本包。
- 离线真卡构建方法论：`mars-hpcc-offline-build` 技能（§7.2 取证四件套 + 路线决策树）。
- 推送规范：`mars-hpcc-github` 技能。
- hcTriton 后端缺口清单：`mars-hpcc-offline-build` AGENTS.md §7.2。

## 3. 目录结构

- `xformers/` — 包体：`ops/`（fmha/swiglu/indexing/rmsnorm/rope_padded/triton 核）、
  `components/`（attention/feedforward/positional_embedding/residual 组件与注册体系）、
  `factory/`、`sparse/`、`triton/`、`checkpoint.py`、`profiler/`、`benchmarks/`、`helpers/`
- `xformers/csrc/` — native C++ 源。本构建只编 CPU 子集：
  `attention/{attention,matmul,sddmm,sparse_softmax,spmm}.cpp` + `attention/autograd/matmul.cpp` +
  `attention/cpu/*.cpp` + `indexing/indexing.cpp` + `swiglu/swiglu_op.cpp` + `swiglu/swiglu_packedw.cpp`。
  `attention/cuda/**`、`indexing/*.cu`、`swiglu/cuda/**`、`nvcc_info.cu` **不参与构建**（见 §7）。
- `verify_xformers.py` — 双轨验证套件（torch 参考 + oracle dump，41 case）
- `third_party/` — 子模块引用（cutlass、flash-attention；CPU 构建不需要，见 setup.py 门控）
- `docs/`、`examples/`、`tests/`、`packaging/`、`stubs/` — 上游附属目录（原样保留）
- `mars/` — 移植新增统一目录（总说明 `mars/README.md`）：`tests/`（功能测试闭环 +
  一键 runner）、`reports/`（四态覆盖清单）、`docs/`（PORT-HISTORY/KNOWN-ISSUES/
  PORT-DIFF/UPSTREAM-TRACK/TESTING）、`benchmarks/`+`PERF.md`（性能台账）、
  `samples/`（Demo 案例）、`scripts/`（依赖安装）、`QUICK_START.md`/`ENV.md`/
  `PROMPT.md`/`requirements.txt`/`README.orig.md`（上游 README 备份）

## 4. 构建指南

### 4.1 前置（SDK / torch / 工具链）

- Mars HTHPCC SDK（含 htcc 工具链；Triton 运行时必需）+ hpcc 版 PyTorch（本仓验证用 2.13.1）
- 构建 venv（python3.12）：torch、numpy、scipy、einops、packaging、wheel、cmake、ninja、
  setuptools、pytest、tqdm（离线 `pip install --no-index --find-links <wheelhouse>`）
- 运行 venv 另需 `flash_attn`（≥2.6，GPU attention 委派；本仓验证用 2.6.3 hpcc 构建）
- native 扩展为纯 C++：**不需要** CUDA 工具链 / cu-bridge（`XFORMERS_MARS_CPU_ONLY=1` 跳过
  CUTLASS 检查与 .cu 编译）

### 4.2 环境变量

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HPCC_PATH=/opt/hpcc          # Triton 运行时必需（hcTriton mars driver 依赖）
export CUDA_VISIBLE_DEVICES=<空闲卡>  # ht-smi 查空闲；共享机错峰
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export MAX_JOBS=16                  # 共享机并行上限
```

### 4.3 构建步骤

```bash
cd <源码目录>
export XFORMERS_MARS_CPU_ONLY=1
export BUILD_VERSION=0.0.22+xformers0.0.22-hpcc3.10.2.6   # mars 版本标识（§1）
python setup.py bdist_wheel        # 产出 dist/xformers-0.0.22+xformers0.0.22.hpcc3.10.2.6-cp312-...whl
pip install --no-index --no-deps dist/xformers-*.whl
```

产物：`xformers/_C.so`（~500KB，NEEDED = libc10/libtorch/libtorch_cpu/libtorch_python +
HPCC 运行时链接闭包——mars torch cpp_extension 默认注入，运行需 `LD_LIBRARY_PATH` 含 SDK lib）
+ `xformers/cpp_lib.json`（`cuda: null`）+ `xformers/version.py`。

### 4.4 资源提示

纯 C++ 编译 13 个文件，分钟级、低内存；无 GPU kernel 编译（Triton 核在运行时 JIT，首跑有编译耗时）。

## 5. 已知问题与规避（实机编译总结）

1. **`triton.ops.blocksparse` 缺失**（Triton 3.x 移除该模块；hcTriton 为 3.6 线）→
   `components/attention/blocksparse.py` 与 `components/attention/core.py` 的导入已加
   try/except 守护（本仓适配）：blocksparse attention 不可用，其余组件面 import 正常。
   未守护时 `import xformers.components` 整链崩溃（参考 wheel 即此状态，见 §7）。
2. **Triton 运行时未设 `HPCC_PATH`** → `triton/backends/mars/driver.py`
   `os.path.join(None, "include")` TypeError（报错文案与真因无关）。规避：运行前 export（§4.2）。
3. **`flash_attn` import 链依赖 `tqdm`**（带 tuning 模块的构建变体）→ venv 需装 tqdm，
   否则 `xformers.ops.fmha.flash` 静默降级（FLASH_VERSION=0.0.0，flash op 不可用，
   fmha 派发落到 cutlass op 并报 CUDA backend 缺失）。
4. **`htkwCreateQueueBlock ioctl timeout` [E] 日志** → 驱动 hint 级噪声（自动重试后成功），
   非功能错误，可忽略。
5. **numpy 无 bfloat16** → 验证脚本对 bf16 张量转 float32 存储后对比（双轨一致）。
6. **mars torch cpp_extension 链接闭包**：`_C.so` NEEDED 含 libruntime_cu/libhcruntime 等
   HPCC 运行时库（flashinfer dlopen 失败先例同族）→ 运行环境 `LD_LIBRARY_PATH` 必须含
   `/opt/hpcc/lib`；本仓 `_C.so` 实测 dlopen 正常。
7. **triton softmax autotune 个别 config 报 "register spillover or invalid image"** →
   运行时自动剔除该 config 并继续，结果正确（fp16 vs fp32 参考 max_diff 3e-5）。
8. **`torch.cuda.amp.custom_fwd/custom_bwd` FutureWarning** → 上游 0.0.22 旧 API，无害。

## 6. 验证状态（真卡已完成）

环境：2× Mars GPU（ht-smi 确认空闲后使用）；hpcc SDK 3.10.2.6；torch 2.13.1（H2D 修复版）；
triton 3.6（hcTriton）；flash_attn 2.6.3。双 venv 双轨：本仓 wheel（构建 venv）vs 参考 wheel
（隔离 oracle venv，只读）；同一 `verify_xformers.py`（41 case）双侧跑 + 输出逐 case 对比。

- ✅ 构建：`XFORMERS_MARS_CPU_ONLY=1` 纯 C++ 编译成功；wheel 447,854 B，
  sha256 `f9d543fdf519af9c224f20acad1c8b114bdab4003deac7c571d7c65ded8d6518`；
  `pip install` 实测版本段解析正常（`0.0.22+xformers0.0.22.hpcc3.10.2.6`）
- ✅ 双轨对比（41 case）：35 个 IDENTICAL/FAIL_SAME；`components_activation` 固定种子复验
  **位级一致**（sha256 `f5f06f40…` 双侧相同；套件内 DIFFERENT 判定为 RNG 状态漂移伪差异）；
  其余 5 个 STATUS_DIFF 全部为「参考 wheel import 链死 / 本仓守护后可用」类别（§7）
- ✅ fmha（flash 委派）：fp16/bf16 fwd+causal vs SDPA **max_diff=0.0（位级）**；fp32 fwd 4.5e-3 /
  causal 1.3e-2（fp32→bf16 转换路径，预期内）；fwd+bwd 梯度全 finite；3D 输入 OK；
  `xformers_flash::flash_fwd/flash_bwd` 注册正常
- ✅ CPU native：masked_matmul（bool/additive × CPU/CUDA）max_diff=0.0；sputnik
  sddmm/spmm/sparse_softmax（+bwd）vs 手写参考 max_diff=0.0、row-sum 校验通过
- ✅ swiglu：CPU fp32/fp16/bf16 + CUDA fp32（eager 回退）vs 分解参考 max_diff=0.0
- ✅ Triton 核（hcTriton）：softmax fp16 3e-5、layer_norm fp16 9.3e-4、RMSNorm fp16 9.8e-4
  （vs fp32 参考）、dropout p=0.5 实测置零率 0.539
- ✅ op 注册面：21 个 `torch.ops.xformers.*` schema 全部 present（与参考 wheel 一致）
- ✅ import 面：ops/ops.fmha/triton/sparse/profiler/checkpoint/helpers/components/factory
  全部可 import（参考 wheel 的 components/factory/helpers 因 triton.ops 缺失而崩溃——本仓已守护）
- 预期 FAIL（与参考 wheel 行为一致，非缺陷回归）：cutlass op 直接调用（无 CUDA 实现）、
  swiglu fp16/bf16 CUDA（无 CUDA 核）

### 6.1 测试覆盖明细（2026-12-25 功能测试闭环）

**复现入口**：`bash mars/tests/run_all.sh`（一键；flock 排队 + HPCC_PATH 自动
export + 相对路径自检；`--skip-gpu` 仅 CPU 面）。套件构成与判读：
`mars/docs/TESTING.md`。四态清单：`mars/reports/ops-coverage.md`（算子 14/28，
50.0%）、`mars/reports/api-coverage.md`（函数 API 23/30，76.7%）。

**run4 全量（真卡，GPU1，2026-12-25）**：六套件 **71/71 PASS**（RUN_ALL: PASS）：

- test_01 import/注册面 15/15：9 模块 import、`_C` 加载（`built_with_cuda=False`）、
  `cpp_lib.json` cuda=null、`_C.so` 无设备段（508,720 B）、19 个 `torch.ops.xformers.*`
  + 2 个 `xformers_flash::*` 全 present、设备 Mars GPU capability (8,0)
- test_02 fmha 委派三方对拍 15/15：xformers 委派 vs flash_attn 直调 vs torch SDPA——
  **fp16/bf16 fwd/causal/bwd/bwd-causal 位级一致（max_abs_diff=0.0）**；fp32 vs SDPA
  fwd 5.3e-3 / causal 1.2e-2（fp32→bf16 转换路径，预期内）；flash_attn 直调拒 fp32
  （「only support fp16 and bf16」，印证转换必要）；3D BMK / head_dim 128 /
  seqlen 1024 全过（vs SDPA 位级一致）
- test_03 CPU native 12/12：masked_matmul bool/additive × CPU/CUDA max_diff=0.0；
  sputnik sddmm/spmm/sparse_softmax(+bwd) max_diff=0.0 + row-sum 校验；swiglu CPU
  fp32/fp16/bf16 + GPU fp32 eager max_diff=0.0
- test_04 hcTriton 核 9/9：softmax 1.5e-5 / log_softmax 1.9e-3 / layer_norm 9.5e-4 /
  FusedLayerNorm 9.9e-4 / RMSNorm(module) 9.7e-4 / rms_norm(func) 9.3e-4 /
  dropout 置零率 0.5049 / FusedLinear(纯 matmul) 4.9e-4 / FusedDropoutBias 置零率正常
- test_05 组件面 8/8：激活 GeLU/ReLU 0.0、MLP 0.0、local attention（CPU 路径）、
  SinePositional、RotaryEmbedding（4D 输入，vs 手工路径位级一致）、PreNorm
  （FusedLayerNorm 分发）、factory import
- test_06 缺口定界 12/12（**PASS = 文档化缺口行为被确认**）：G1 cutlass FwOp /
  G2 swiglu GPU fp16+bf16 / G3 index_select+scaled_index_addF / G4 sputnik CUDA /
  G5 blocksparse / G6 decoder FwOp / G7 平台 TensorExpr fuser（KI-XF-09）/
  G8 FusedLinear 激活融合（KI-XF-10）/ G9 rope_padded（KI-XF-11）/
  G10 LocalAttention GPU 级联（KI-XF-12）

**环境对应核验（2026-12-25）**：HEAD 树（7981fa7）真机重建 wheel——构建日志恰好
编译 **13 个 .cpp**（CPU_ONLY 口径）、WHEEL_EXIT=0、wheel 447,855 B
（sha256 `90c11fd6e7553296860a586ecca219913965bb60065c028827c3ed6bca568280`）、
重装 venv-xformers 后冒烟通过——venv 与 HEAD 对应闭环。

**厂商参照 wheel 同套对照（venv-xformers-vendor，2026-12-25）**：test_02 15/15、
test_03 12/12、test_06 12/12 与本仓一致；test_01 3 项 FAIL（components/factory/
helpers import `ModuleNotFoundError: No module named 'triton.ops'`——参考 wheel 无
守护，本仓守护后可用，「本仓更宽」类别）；test_04/05 在参考 wheel 上 import 链崩溃
（同一根因）。结论：功能面与参考蓝图一致或更宽，无回归。

**Runner 可复现门禁（§5A）**：run_all.sh 改动后均实跑——run3（70/70）→ 新增
FusedDropoutBias 用例后 run4（71/71，RUN_ALL: PASS）；期间修复 flock re-exec
丢参问题（`ORIG_ARGS` 保存——参数解析 shift 消费 `$@` 后 re-exec 丢 `--json-out`）。

**性能基线**：`mars/PERF.md` + `mars/benchmarks/`（fmha 委派吞吐绝对值 + 委派开销
稳态 ≈1.0×，两轮独立运行；SDK 同口径 = flash_attn 直调；首块 2.2–2.3× 为一次性
初始化/时钟爬升，可复现非稳态）。Demo 真实运行输出：`mars/samples/*/results/`。

### 6.2 审计记录

| 日期 | 场景 | 结论 | 误报定性 | 处理 |
|---|---|---|---|---|
| 2026-12-25 | 推送前全树审计（audit.sh，main 工作树） | 首跑 FAIL → 处理后 **AUDIT PASS**（六项全清） | 首跑命中 2 条：`mars/tests/results/` 下测试产物 JSON 含设备名硬件型号标识（X 系型号字面量）——**真命中**（产物含型号），非误报 | results/ 加入 .gitignore + 删除本地产物副本 + demo/bench 脚本设备名泛称化（"Mars GPU"）；复跑 PASS |
| 2026-12-25 | commit message 文本审计（audit.sh --text，4 条提交信息） | **全过**（零版本号/零厂商标识/零型号） | — | 提交前逐条核验通过 |
| 2026-12-25 | 推送核验（GitHub + Gitee 双端） | main/0.0.22 fast-forward 推送成功；tag v0.0.22 SHA 比对一致（7981fa7，未移动）；Gitee SSH（id_rsa + -F /dev/null）同步 | — | 双端 refs 回读核验 |
| 2027-01-01 | README 对齐批（纯 README 改动，PR #4）审计补记 + 收尾复核 | 批次 commit message `--text` 审计**全过**（零版本号/零厂商标识/零型号）；现态 main 全树复核 **AUDIT PASS**（六项零命中） | 无误报 | 批次时分支限纯 README、ledger 未回写——本行按规范补记；既有三行逐条与现态核对一致（`mars/tests/results/` 在 .gitignore；tag v0.0.22 SHA 7981fa7 未移动） |

## 7. 已知限制 / 边界

**参考 wheel 取证结论**（蓝图 = 目标范围）：
- 参考 `_C.so`（500,480 B）= **CPU-only**：13 个 .cpp（attention CPU 核 + indexing/swiglu
  schema 与宿主层），无 .cu、无设备代码段；`cpp_lib.json` `cuda: null`；构建路径显示为
  厂商私有树 `hcXformer`。GPU attention 不在 native 内——委派外部 `flash_attn`。
- 参考 Python 适配 6 处（本仓逐字复刻）：`_cpp_lib.py`（加载失败 warning→debug）；
  `ops/fmha/__init__.py`（`_ensure_flash_compatible_layout`：stride 对齐 8 + fp32→bf16 转换，
  出口还原 fp32）；`ops/fmha/common.py`（`_built_with_cuda` 门控注释掉）；
  `ops/fmha/flash.py`（flash_attn 2.6 API 签名适配 + `SUPPORTED_MAX_K` 256→512）；
  `helpers/hierarchical_configs.py`（未用变量删除）；`benchmarks/benchmark_mem_eff_attention.py`
  （benchmark case 调整，含 fp32 case 与 bw 基准注释）。

**功能缺口（本仓与参考 wheel 一致，或本仓更宽）**：
- cutlass FMHA CUDA 核（forward/backward/decoder/small_k）：无实现（schema 注册、调用报
  NotImplementedError）→ GPU attention 用 `memory_efficient_attention` 默认派发（flash 优先）
- swiglu fused/packed CUDA 核：无实现 → **GPU fp16/bf16 swiglu 报 NotImplementedError**
  （参考 wheel 同缺陷：派发选中缺失的 CUDA 核且不回退）；CPU 全 dtype 与 GPU fp32 走 eager 可用
- indexing 算子（`index_select`/`scaled_index_addF/B`）：**仅 schema、无任何实现**
  （上游实现为 CUDA-only .cu，未随本构建提供；参考 wheel 同样不可用——取证发现的参考缺陷）
- sputnik 稀疏算子 CUDA 后端：仅 CPU 实现（参考 wheel 同）
- blocksparse attention 组件：`triton.ops.blocksparse` 缺失 → 不可用（import 链已守护）
- `xformers.factory` hydra 配置路径：需另装 `hydra-core`（上游未声明；import 本体不依赖）
- `decoder`/`small_k`/`triton_splitk` fmha op：无 CUDA 实现（decoder 另需 BlockDiagonal 系 bias）
- `rope_padded`：hcTriton `tl.math.pow` 未注册 → kernel 编译失败（初判不支持，待深挖；
  KI-XF-11；RoPE 可用 components rotary 替代）
- `FusedLinear` 激活融合分支（GeLU 等）：hcTriton CompilationError（纯 fused matmul
  可用；初判不支持，待深挖；KI-XF-10）
- LocalAttention 组件 GPU 路径：掩码构建经 `sddmm_sputnik`（仅 CPU）→ GPU 级联缺口
  （CPU 路径可用；KI-XF-12）

**平台边界（非本仓缺陷，测试期定界）**：
- hcPyTorch 默认 TensorExpr fuser 生成的融合核引用 `mcr/hc_runtime.h`（SDK 3.10.2.6
  无此头，正确前缀 `hcr/`）→ eager 元素级链融合编译失败；规避
  `torch._C._jit_set_texpr_fuser_enabled(False)`（KI-XF-09；mars/tests 已内置；
  test_06 G7 定界）。显式 triton.jit 核不受影响。

**与参考 wheel 的打包差异（均为非功能性，记录在案）**：
- `xformers/_flash_attn` 嵌入副本不打包（参考 wheel 含 47 个文件 = flash-attn 2.5.3 源码；
  全树无代码引用它，且其 `__init__` 反向 import 顶层 `flash_attn`——死捆绑；本仓 setup.py
  已改为子模块缺失时自动跳过）
- 参考自加 `benchmarks/bench_perf_mem.py`（厂商 dev 脚本）不打包
- 本仓 `requirements.txt` 对齐参考 wheel METADATA 依赖面（numpy/scipy/pytest/setuptools/flash_attn）

**硬件/量化门控**：
- 本版本线无量化 kernel 面（fp16/bf16/fp32）——量化门控 N/A；INT8/FP16/BF16 规格内、
  INT4（AWQ/W4A16/GPTQ-INT4）为硬件能力但 xformers 0.0.22 无对应核
- FP8/FP4：非硬件支持（htcore1600 世代专属），本版本线无相关路径
- fp32 fmha 经 bf16 转换计算（参考 wheel 语义复刻）：精度按 bf16 计（vs fp32 SDPA ~1e-2 级）

## 8. 相关技能

- `mars-hpcc-offline-build`（离线真卡构建 + §7.2 取证/路线方法论）
- `mars-hpcc-github`（推送规范）
- `mars-hpcc-dev-frameworks`（hcPyTorch/hcTriton）
- `mars-hpcc-gpu-specs`（硬件规格与量化门控口径）
- `mars-hpcc-flash-attention`（GPU attention 委派目标 flash-attention-mars）
