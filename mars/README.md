# mars/ — xformers-mars 移植目录总说明

本目录承载 xformers-mars（facebookresearch/xformers 0.0.22 → Mars HTHPCC）
移植项目的全部新增文件。源码树保持上游原始结构，移植新增内容统一在此。

## 目录结构

```
mars/
├── README.md          # 本文件（目录总说明）
├── QUICK_START.md     # 详细编译/验证/运行步骤（根 README 只留代码块）
├── ENV.md             # 真机环境快照（SDK/torch/triton/flash_attn/环境变量）
├── PERF.md            # 性能基准与优化台账（attention 吞吐绝对值 + 委派开销）
├── PROMPT.md          # 完整提示词（环境检测/编译/验证/Demo）
├── requirements.txt   # 依赖单一事实源（精确版本；平台栈组件另注）
├── README.orig.md     # 上游 README 备份（v0.0.22 原样，未混入移植内容）
├── benchmarks/        # 性能基准脚本与原始结果数据
│   ├── bench_fmha.py
│   └── data/
├── docs/              # 项目文档（索引见 docs/README.md）
│   ├── PORT-HISTORY.md / KNOWN-ISSUES.md / PORT-DIFF.md / UPSTREAM-TRACK.md / TESTING.md
├── reports/           # 五类覆盖清单（四态；本项目涉及算子 + 函数 API）
│   ├── ops-coverage.md / api-coverage.md
├── samples/           # Demo 案例（一案例一文件夹 + 真实运行结果）
│   ├── attention_mea/ / triton_kernels/
├── tests/             # 功能测试代码（一键 runner，可复现）
│   ├── run_all.sh / test_01..06_*.py
└── scripts/
    └── install_deps.sh  # 依赖安装（离线感知）
```

## 与根目录 README / AGENTS.md 的分工

- **根 README**：面向用户的门面（十节）；编译/验证/运行只留可复制代码块；
  覆盖率结论在「功能」节（指向本目录 reports/）。
- **AGENTS.md**（仓库根）：约束、条件、过程描述、验证状态与测试覆盖明细、
  审计记录、mars 版本标识（仓内唯一载体）。
- **本目录**：可复现测试代码、逐项清单、移植历史/差异/已知问题、性能台账、
  Demo 与依赖/安装脚本。

## 维护技能（不随仓推送）

- `mars-hpcc-github`：目录结构、README/AGENTS 规范、测试报告四态、发布规范；
- `mars-hpcc-xformers`：项目约定（构建口径/委派面/缺口定界）；
- `mars-hpcc-offline-build`：真机编译与验证方法论；
- `mars-hpcc-flash-attention`：GPU attention 委派目标（flash-attention-mars）；
- `mars-hpcc-dev-frameworks`：hcPyTorch/hcTriton 平台边界。

## 覆盖类别说明

本项目为算子/组件库：**算子**（GPU attention 委派 + CPU native + Triton 核）与
**函数 API**（ops/components/triton 公开面）两类；无 CLI/服务 API/Web 界面，
对应类别不建清单（`mars-hpcc-github` §5A「不涉及整行不写」）。
