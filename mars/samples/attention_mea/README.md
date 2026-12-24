# attention_mea — memory_efficient_attention 三方对拍示例

## 运行

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_VISIBLE_DEVICES=<空闲卡>
python demo.py
```

## 预期输出

- fp16/bf16：`vs SDPA` 与 `vs flash_attn direct` 均 **0.000e+00**（位级一致，
  同一 flash_attn kernel 路径）；
- fp32：`vs SDPA` ~1e-3–1e-2 级（xformers 经 fp32→bf16 转换计算，参考 wheel 语义）；
  `flash_attn direct` 对 fp32 报「only support fp16 and bf16」（印证转换必要性）；
- causal 列同口径。

真实运行输出见 [results/](results/)。
