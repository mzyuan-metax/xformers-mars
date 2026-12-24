# mars/docs — 项目文档索引

本目录承载 xformers-mars 移植项目的详细文档。与 `mars/reports/`（覆盖率摘要）的分工：
reports 放五类覆盖总结清单，docs 放逐项明细、移植历史与差异。

| 文件 | 内容 |
|---|---|
| [PORT-HISTORY.md](PORT-HISTORY.md) | 版本移植记录（表格化）+ 转支持记录 + 反哺去向 |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | 已知问题与规避（现象→根因→规避→影响版本→状态） |
| [PORT-DIFF.md](PORT-DIFF.md) | 相对上游的差异清单（构建门控/Python 适配/委派面与缺口定界） |
| [UPSTREAM-TRACK.md](UPSTREAM-TRACK.md) | 上游 main/tag 同步追踪 |
| [TESTING.md](TESTING.md) | 测试脚本用法与结果判读（mars/tests/ runner 说明） |

维护技能：`mars-hpcc-github`（目录与文档规范）、`mars-hpcc-xformers`（项目约定）、
`mars-hpcc-offline-build`（真机验证方法论）。
