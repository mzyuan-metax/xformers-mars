# PROMPT — xformers-mars 完整提示词

根目录 README「提示词」节的完整版（结构化文档，非「技能」命名）。
覆盖：环境检测 → 源码获取 → 编译 → 安装 → 验证 → 运行 Demo。

## 完整提示词

```text
你在一台 Mars HTHPCC 真机（air-gapped，Mars GPU，SDK 已装于 /opt/hpcc）上。
任务：从源码构建 xformers-mars 并完成功能验证。

1. 环境检测：
   - 确认 /opt/hpcc 存在（htcc 工具链 + hpcc 版 torch）；
   - ht-smi 确认目标 GPU 空闲（共享机排队，勿抢卡）；
   - 确认 venv（python3.12，含 torch/triton/flash_attn/tqdm/numpy/scipy）。

2. 源码：xformers-mars 仓库（GitHub mzyuan-metax/xformers-mars，
   分支 main / 0.0.22，孤儿单提交基线 = facebookresearch/xformers 0.0.22）。

3. 编译（native 纯 CPU C++，无需 CUDA 工具链）：
   export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
   export HPCC_PATH=/opt/hpcc
   export XFORMERS_MARS_CPU_ONLY=1
   export BUILD_VERSION=0.0.22+xformers0.0.22-hpcc3.10.2.6
   export MAX_JOBS=16
   python setup.py bdist_wheel
   pip install --no-index --no-deps dist/xformers-*.whl
   核验：构建日志恰好编译 13 个 .cpp（csrc/attention/**、indexing、swiglu 宿主层）；
   产物 _C.so 无设备代码段、cpp_lib.json cuda=null。

4. 验证（一键）：
   bash mars/tests/run_all.sh
   预期：六套件全 PASS（含 12 项缺口定界——PASS 表示文档化缺口行为被确认）；
   fmha 三方对拍 fp16/bf16 位级一致；CPU native/sputnik/swiglu/Triton 核全过。
   无 GPU 环境：bash mars/tests/run_all.sh --skip-gpu（GPU 套件自动 SKIP）。

5. 运行 Demo：
   python mars/samples/attention_mea/demo.py
   python mars/samples/triton_kernels/demo.py

约束：
- HPCC_PATH 必须先于 import torch（Triton 运行时门槛）；
- GPU 测试用 flock 排队、精确 PID 清理（禁 pkill -f）；测试毕 ht-smi 复核无残留；
- 已知平台边界：hcPyTorch TensorExpr fuser 融合核编译失败（规避见
  mars/docs/KNOWN-ISSUES.md KI-XF-09）；rope_padded / FusedLinear 激活融合
  为 hcTriton 缺口（KI-XF-10/11）。
```

## 精简版（README 内联）

见根目录 README「提示词」节（可复制代码块）。
