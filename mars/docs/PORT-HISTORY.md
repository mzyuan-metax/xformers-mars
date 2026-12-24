# PORT-HISTORY — xformers-mars 版本移植记录

## 版本移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-20 | facebookresearch/xformers 0.0.22 | 3.10.2.6 | 源码移植：`XFORMERS_MARS_CPU_ONLY=1` 构建门控（native 纯 CPU C++，13 个 .cpp g++ 直编）；GPU attention 经 `flash_attn` 包委派（`xformers.ops.fmha.flash`）；Triton 核走 hcTriton；参考 wheel 6 处 Python 适配逐字复刻；blocksparse/triton.ops 导入守护 | —（功能级验证，未做专项性能基线） | 41 case 双轨对比（35 IDENTICAL/FAIL_SAME + 5 STATUS_DIFF 均为参考 wheel import 链死/本仓守护后可用类别）；fmha 三方对拍 fp16/bf16 位级一致；CPU native/sputnik/swiglu 全过；hcTriton 核全过；21 op schema 注册齐 | main + 0.0.22（孤儿单提交 7981fa7），tag v0.0.22 |
| 2026-12-25 | 同上（树无变化） | 同上 | 功能测试闭环：`mars/tests/` 六套件 70 用例 + `run_all.sh` 一键 runner（flock 排队/HPCC_PATH 自动 export/相对路径自检）；`mars/` 目录规范化（docs/reports/benchmarks/samples/scripts）；README 十节中英双版；HEAD 树重建 wheel 复验（13 .cpp 口径核验） | — | run3 70/70 PASS（含 12 项缺口定界全确认）；厂商参照 wheel 同套对照；新增定界：FusedLinear 激活融合缺口（G8）、rope_padded tl.math.pow 缺口（G9）、LocalAttention GPU 级联缺口（G10）、平台 TensorExpr fuser mcr/hc_runtime.h 缺口（G7） | main + 0.0.22 |

## 转支持记录

暂无（当前所有缺口保持原状；「初判不支持（待深挖）」项见
[KNOWN-ISSUES.md](KNOWN-ISSUES.md) 与 `mars/reports/` 清单，深挖后按 §5A 机制回填本表）。

## 反哺去向（2026-12-25 功能测试闭环）

| 类别 | 目标技能 | 经验摘要 |
|---|---|---|
| ① 项目技能 | `mars-hpcc-xformers` | fmha 三方对拍方法（xformers 委派 vs flash_attn 直调 vs SDPA，fp16/bf16 位级一致判据）；3D 输入 = BMK 遗留格式语义；components attention 输入 3D [B,S,D]、RotaryEmbedding 输入 4D [B,H,S,D]（cos/sin 表 [1,1,S,D] 广播）；FusedLayerNorm 属性名 `epsilon`；local attention window_size 必须奇数且 GPU 路径级联 sputnik CPU-only 缺口；FusedLinear 激活融合分支 hcTriton 编译缺口（纯 matmul 可用）；rope_padded `tl.math.pow` 缺口；缺口定界套件（expected=文档化行为）runner 模式 |
| ② 平台技能 | `mars-hpcc-dev-frameworks`（hcPyTorch 节） | hcPyTorch 默认开启 TensorExpr fuser：eager 元素级链融合核编译引用 `mcr/hc_runtime.h`（SDK 3.10.2.6 无此头，正确前缀 `hcr/`）→ 融合编译失败；规避 `torch._C._jit_set_texpr_fuser_enabled(False)` 回退 eager；显式 triton.jit 核不受影响 |
| ② 平台技能 | `mars-hpcc-offline-build`（hcTriton 缺口清单） | hcTriton 3.6 新实证缺口：`tl.math.pow` 未注册（rope_padded kernel 编译失败）；`gelu`/`tanh`（tl.sigmoid 路径）在 fused matmul 内联场景 CompilationError |
| ③ 项目规范技能 | `mars-hpcc-github` | 仅记录建议：缺口定界套件（PASS=文档化缺口行为被确认）作为四态清单的可复现载体，建议在总规范测试章节补一句口径（待用户审批，§0.11 审批闸） |

技能稿落点：`/home/yuanmingzhuo/dsh-space/xformers-mars-work/skill-update-SKILL.md`
（项目技能完整规范稿，双写由 lead 执行）。
