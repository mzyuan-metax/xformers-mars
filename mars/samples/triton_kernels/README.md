# triton_kernels — hcTriton 核示例

## 运行

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_VISIBLE_DEVICES=<空闲卡>
python demo.py
```

首跑含 hcTriton JIT 编译耗时（数十秒级）；个别 autotune config 报
"register spillover" 为运行时自动剔除（结果正确，KI-XF-07）。

## 预期输出

- softmax / layer_norm / RMSNorm：fp16 vs fp32 参考 max_diff ~1e-5–1e-3；
- dropout：p=0.5 置零率 ~0.5。

真实运行输出见 [results/](results/)。
