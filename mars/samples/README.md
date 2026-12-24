# samples — Demo 案例总述

一案例一文件夹：可运行入口 + 结果记录 + 案例 README。所有案例在真机
（Mars GPU + venv-xformers）实际运行，`results/` 记录一次真实输出。

| 案例 | 说明 | 运行 |
|---|---|---|
| [attention_mea/](attention_mea/) | memory_efficient_attention 三方对拍（xformers 委派 vs flash_attn 直调 vs torch SDPA） | `python samples/attention_mea/demo.py` |
| [triton_kernels/](triton_kernels/) | hcTriton 核示例（softmax / layer_norm / RMSNorm / dropout） | `python samples/triton_kernels/demo.py` |

环境：`HPCC_PATH` 必需（Triton 运行时）；GPU 卡号经 `CUDA_VISIBLE_DEVICES` 指定。
