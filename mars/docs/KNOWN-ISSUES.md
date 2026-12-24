# KNOWN-ISSUES — xformers-mars 已知问题与规避

记录口径：现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态。
能力缺口（不支持项）清单见 `mars/reports/ops-coverage.md` / `api-coverage.md`；
本文件聚焦实机踩坑与平台边界问题。

## 平台边界 / 测试期发现（2026-12-25）

### KI-XF-09 hcPyTorch TensorExpr fuser 融合核编译失败（mcr/hc_runtime.h 缺失）

- **现象**：hcPyTorch 默认开启 TensorExpr fuser（`torch._C._jit_texpr_fuser_enabled() == True`）。
  eager 元素级算子链（如 RotaryEmbedding 的 `apply_rotary_pos_emb`：cat/neg/mul/mul/add）
  被融合为单核（如 `fused_mul_neg_cat_mul_add`），融合核编译报
  `fatal error: 'mcr/hc_runtime.h' file not found`（compiling for htcore1000）→ RuntimeError。
- **根因**：融合核代码生成路径引用 `mcr/hc_runtime.h`；SDK 3.10.2.6 的 include 树只有
  `hcr/` 前缀（`/opt/hpcc/include/hcr/`），无 `mcr/` 目录（全盘核实）。属平台代码生成
  前缀口径问题，非本仓缺陷。
- **规避**：`torch._C._jit_set_texpr_fuser_enabled(False)` 回退 eager（功能正确，
  失去融合加速）。本仓 `mars/tests/test_04/05/06` 已内置该规避；G7 定界用例
  （test_06）在 fuser 默认态下复现该失败。显式 `triton.jit` 核不受 fuser 影响。
- **影响版本**：SDK 3.10.2.6 + hpcc torch 2.13.1（fuser 默认开启的所有 torch 版本线）。
- **是否上游缺陷**：否（平台层）。
- **状态**：已规避（测试套内置）；平台修复待 SDK 侧。反哺：`mars-hpcc-dev-frameworks`。

### KI-XF-10 FusedLinear 激活融合分支 hcTriton 编译失败

- **现象**：`xformers.triton.FusedLinear(activation=Activation.GeLU)`（及其他激活）
  调用报 `CompilationError`（fused_matmul kernel 内 `acc = gelu(acc)` 处）；
  **纯 fused matmul（activation=None）正常**（vs fp32 参考 max_diff 4.9e-4，fp16 级）。
- **根因**：hcTriton 3.6 对激活函数（gelu → tanh → tl.sigmoid 路径）在 fused matmul
  内联场景的编译缺口（待深挖根因；独立激活核未单独测）。
- **规避**：FusedLinear 用 activation=None（matmul 融合保留），激活外置；
  或改用 `xformers.components` MLP 路径（eager 激活，test_05 已验证数值一致）。
- **影响版本**：hcTriton 3.6 线。
- **是否上游缺陷**：否（平台编译器缺口）。
- **状态**：初判不支持（待深挖）；定界用例 test_06 G8。反哺：`mars-hpcc-offline-build`
  hcTriton 缺口清单。

### KI-XF-11 rope_padded kernel hcTriton 编译失败（tl.math.pow 未注册）

- **现象**：`xformers.ops.rope_padded` 调用报
  `AttributeError: module 'triton.language.math' has no attribute 'pow'`
  （rope_padded_kernels 使用 `tl.math.pow`）。
- **根因**：hcTriton 3.6 的 `triton.language.math` 未注册 `pow`。
- **规避**：不使用 `rope_padded`（experimental API，上游亦标注「API 可能变更」）；
  RoPE 可用 `components.positional_embedding.rotary`（纯 torch，test_05 已验证）
  或 flash_attn 生态的 rotary 实现。
- **影响版本**：hcTriton 3.6 线。
- **是否上游缺陷**：否（平台编译器 API 面缺口）。
- **状态**：初判不支持（待深挖）；定界用例 test_06 G9。反哺：`mars-hpcc-offline-build`。

### KI-XF-12 LocalAttention 组件 GPU 路径级联失败（sputnik 仅 CPU）

- **现象**：`build_attention({"name": "local", ...})` 在 GPU 上调用报
  `NotImplementedError: Could not run 'xformers::sddmm_sputnik' with arguments from
  the 'CUDA' backend`。
- **根因**：LocalAttention 掩码构建经 CsrTensor + `sddmm_sputnik`；sputnik 核仅 CPU
  实现（蓝图既定，参考 wheel 同）→ GPU 级联缺口（G4 的组件面体现）。
- **规避**：local attention 在 CPU 上跑（test_05 已验证）；GPU 注意力用
  `memory_efficient_attention`（flash 委派）+ 相应 attn_bias。
- **影响版本**：全版本线（蓝图既定）。
- **是否上游缺陷**：否（移植蓝图范围）。
- **状态**：已规避（CPU 路径）；GPU 路径为 G4 级联，见 reports 清单。

## 实机踩坑（构建/运行期，2026-12-20 构建期总结，沿用）

### KI-XF-01 triton.ops.blocksparse 缺失

- **现象**：Triton 3.x 移除 `triton.ops.blocksparse`（hcTriton 为 3.6 线）；未守护时
  `import xformers.components` 整链崩溃。
- **根因**：上游依赖已移除模块；参考 wheel 即此状态（import 链死）。
- **规避**：本仓 `components/attention/blocksparse.py` 与 `core.py` 导入加 try/except
  守护（本仓适配，优于参考 wheel）；blocksparse attention 组件不可用（G5 定界）。
- **影响版本**：全版本线。**是否上游缺陷**：否（上游版本演进）。**状态**：已规避。

### KI-XF-02 Triton 运行时未设 HPCC_PATH

- **现象**：`triton/backends/mars/driver.py` `os.path.join(None, "include")` TypeError
  （报错文案与真因无关）。
- **规避**：运行前 `export HPCC_PATH=/opt/hpcc`（本仓 `mars/tests/run_all.sh` 自动
  export，早于任何 python 启动）。**状态**：已规避。

### KI-XF-03 flash_attn import 链依赖 tqdm

- **现象**：venv 缺 tqdm 时 `xformers.ops.fmha.flash` 静默降级（FLASH_VERSION=0.0.0，
  flash op 不可用，fmha 派发落到 cutlass op 并报 CUDA backend 缺失）。
- **规避**：venv 装 tqdm。**状态**：已规避（环境要求，见 QUICK_START）。

### KI-XF-04 htkwCreateQueueBlock ioctl timeout [E] 日志

- **现象**：驱动日志 `[E] htkwCreateQueueBlock ioctl ... timeout`。
- **根因**：驱动 hint 级噪声（自动重试后成功），非功能错误。
- **状态**：可忽略。

### KI-XF-05 numpy 无 bfloat16

- **现象**：验证脚本无法以 numpy 存 bf16 张量。
- **规避**：bf16 张量转 float32 存储后对比（双轨一致口径）。**状态**：已规避。

### KI-XF-06 mars torch cpp_extension 链接闭包

- **现象**：`_C.so` NEEDED 含 libruntime_cu/libhcruntime 等 HPCC 运行时库。
- **规避**：运行环境 `LD_LIBRARY_PATH` 必须含 `/opt/hpcc/lib`
  （run_all.sh 自动 export）。本仓 `_C.so` 实测 dlopen 正常。**状态**：已规避。

### KI-XF-07 triton softmax autotune 个别 config 剔除

- **现象**：个别 config 报 "register spillover or invalid image"。
- **根因**：运行时自动剔除该 config 并继续，结果正确（fp16 vs fp32 max_diff 1.5e-5）。
- **状态**：无害（hcTriton autotune 正常行为）。

### KI-XF-08 torch.cuda.amp.custom_fwd/custom_bwd FutureWarning

- **现象**：上游 0.0.22 旧 API 触发 FutureWarning。
- **状态**：无害（上游代码原样保留）。
