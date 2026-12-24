# UPSTREAM-TRACK — 上游同步追踪

记录官方上游 main / tag 的新版本追踪与取舍决策（`mars-hpcc-github` §6A.17）。

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-20 | facebookresearch/xformers tag `v0.0.22` | 基线移植（孤儿单提交）：Python 面完整保留 + CPU_ONLY native 门控 + flash_attn 委派 + hcTriton | 41 case 双轨 + fmha 三方对拍全过（见 PORT-HISTORY） | main + 0.0.22，tag v0.0.22 |
| 2026-12-25 | 同上（树无变化） | 无上游同步；功能测试闭环（mars/tests/ 70 用例） | run3 70/70 PASS | main + 0.0.22 |

## 追踪说明

- 本仓当前以 **0.0.22** 为唯一版本线（main 与 0.0.22 分支同内容，孤儿单提交）。
- 上游后续版本（0.0.23+）移植需按 `mars-hpcc-github` §1A「tag 分支不自动移植」原则，
  由用户指明目标 tag 后再启动；移植时重点复核：fmha 派发面变化、Triton 核 API 面变化、
  components 注册面变化。
- 上游 main 若引入新 kernel 范式（如 Triton-only fmha），需重评 cutlass 缺口定界口径。
