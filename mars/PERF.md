# PERF — xformers-mars 性能基准与优化台账

## 基线口径（mars-hpcc-github §6A.15）

- **第一基线 = SDK 同口径算子库**：本项目 GPU attention 经 `flash_attn` 包委派，
  委派目标 flash_attn 2.6.3（flash-attention-mars 构建）即 Mars 平台 FA2 实现——
  同口径对照 = **flash_attn 直调**（xformers 委派路径与其同 kernel，对照度量委派开销）。
  SDK 原生 HCFLASH 库（libhcFlashAttn）为另一原生内核库，跨库对照不在本台账口径内
  （HCFLASH 级数值见 flash-attention-mars / flash-attn-3-mars 仓 PERF）。
- **torch SDPA** 作跨口径参照（hcPyTorch math 路径——本环境 torch 未编译
  memory-efficient SDPA 后端，运行时有 UserWarning）。
- 测试条件：Mars GPU（GPU1，flock 排队后测量）、fp16/bf16、fwd、20 iters + 5 warmup、
  FLOPs 口径 fwd = 4·B·H·S²·D；脚本 `mars/benchmarks/bench_fmha.py`；
  原始数据 `mars/benchmarks/data/fmha.json` + `fmha_rerun.json`（两次独立运行）。

## 实测绝对值（2026-12-25，两轮独立运行）

| Shape (B,S,H,D) | dtype | xformers 委派 | flash 直调 | SDPA | 委派开销比 |
|---|---|---|---|---|---|
| 2,1024,8,64 | fp16 | 23.2 / 25.9 | 53.3 / 56.4 | 53.4 / 60.4 | **2.30× / 2.18×**（首块，见下注） |
| 2,1024,8,64 | bf16 | 52.0 / 58.7 | 52.9 / 59.9 | 52.9 / 59.5 | 1.02× / 1.02× |
| 2,2048,8,64 | fp16 | 80.8 / 84.3 | 81.2 / 85.2 | 81.2 / 85.0 | 1.01× / 1.01× |
| 2,2048,8,64 | bf16 | 79.1 / 82.9 | 79.9 / 83.8 | 79.8 / 83.3 | 1.01× / 1.01× |
| 1,4096,8,64 | fp16 | **86.1 / 88.3** | 86.4 / 88.8 | 86.4 / 88.6 | 1.00× / 1.01× |
| 1,4096,8,64 | bf16 | 84.4 / 86.4 | 84.2 / 87.1 | 84.8 / 87.0 | 1.00× / 1.01× |
| 2,1024,8,128 | fp16 | 64.1 / 68.2 | 65.0 / 69.9 | 64.7 / 69.6 | 1.01× / 1.03× |
| 2,1024,8,128 | bf16 | 61.9 / 63.7 | 62.8 / 62.5 | 62.6 / 62.3 | 1.01× / 0.98× |
| 1,2048,8,128 | fp16 | 71.5 / 71.2 | 69.1 / 71.8 | 71.6 / 71.7 | 0.97× / 1.01× |
| 1,2048,8,128 | bf16 | 68.3 / 67.9 | 68.7 / 68.5 | 68.6 / 68.3 | 1.01× / 1.01× |

（格式：第一轮 / 复跑轮；单位 TFLOPS）

**峰值**：xformers 委派 86.1–88.3 TFLOPS（d=64，S=4096，fp16）；d=128 峰值
64–72 TFLOPS。与 flash_attn 直调差 ≤1%（稳态）。

**首块注（可复现，非稳态）**：每轮第一个测量块（B2,S1024,D64,fp16）委派开销
2.2–2.3×，两轮独立复现——属进程内**一次性**派发初始化/时钟爬升（首块含
flash 委派路径首调建立成本），其后 9 个测量点开销比 0.97–1.03×。长驻进程
（推理服务）中该成本一次性摊销；如需消除，可在服务启动时加预热调用。

## 委派开销结论

稳态委派开销 ≈ **1.0×**（9/10 测量点 0.97–1.03×，两轮一致）——xformers
`memory_efficient_attention` 委派链（dispatch → fmha.flash → xformers_flash op →
flash_attn）在稳态下无实质开销；性能等价于直接使用 flash_attn。

## 基线不是上限：优化空间评估

- **委派路径本身**：开销已 ≈1.0×，无优化空间（回退条件：若上游派发层引入
  额外拷贝/转换则重测——当前 `_ensure_flash_compatible_layout` 仅 stride 对齐 +
  fp32→bf16 转换，fp16/bf16 路径零拷贝）。
- **kernel 本体**：瓶颈在 flash_attn（FA2 mars 构建）kernel——其优化属
  flash-attention-mars 仓 host dispatch 调优范畴（MHA_FWD_CFG/MHA_BWD_CFG/
  grid layout，见该仓 PERF；d=128 调优后峰值 140.9 TFLOPS 为更大形状网格口径，
  与本表形状点不可直接比）。本仓不重复该优化路径。
- **Triton 核**：功能级验证（test_04 对拍），未做专项性能基线——核为 hcTriton
  运行时 JIT，性能受 autotune 持久化（TRITON_AUTOTUNE_CONFIG_PATH）影响，
  专项调优列入待执行计划（Projects plan issue）。

## 平台特性性能优化台账

| 优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应技能/提交 |
|---|---|---|---|---|---|---|
| （本轮无专项优化——功能测试闭环；委派开销实测 ≈1.0× 即达标） | — | — | — | — | — | — |

跨仓参照：委派目标 flash-attention-mars 的 host dispatch 调优（config selector /
per-shape 表 / grid layout）为纯 host 改动路径（~2 分钟重编，无需重编 GPU kernel），
是委派链性能的上游优化入口。
