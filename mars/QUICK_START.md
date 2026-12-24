# QUICK_START — xformers-mars 编译/验证/运行详细步骤

根目录 README 的「编译」「验证」「运行」三节只保留可复制代码块；完整环境、
注意事项与排错见本文件。环境快照见 [ENV.md](ENV.md)。

## 1. 编译

### 1.1 前置

- Mars HTHPCC 软件栈（SDK 含 htcc 工具链；Triton 运行时必需 `HPCC_PATH`）
- hpcc 版 PyTorch（本仓验证用 2.13.1）+ python3.12 venv
- 构建依赖：numpy、scipy、packaging、wheel、cmake、ninja、setuptools、
  pytest、tqdm（离线 `pip install --no-index --find-links <wheelhouse>`，
  见 [scripts/install_deps.sh](scripts/install_deps.sh)）
- 运行依赖另需 `flash_attn` ≥ 2.6（GPU attention 委派；本仓验证用 2.6.3 hpcc 构建）
  与 **tqdm**（flash_attn import 链依赖；缺失会静默降级 FLASH_VERSION=0.0.0，
  见 KNOWN-ISSUES KI-XF-03）
- native 扩展为纯 C++：**不需要** CUDA 工具链 / cu-bridge
  （`XFORMERS_MARS_CPU_ONLY=1` 跳过 CUTLASS 检查与 .cu 编译）

### 1.2 环境变量

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HPCC_PATH=/opt/hpcc          # Triton 运行时必需（hcTriton mars driver）
export CUDA_VISIBLE_DEVICES=<空闲卡>  # ht-smi 查空闲；共享机错峰
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export MAX_JOBS=16                  # 共享机并行上限
```

### 1.3 构建步骤

```bash
cd <源码目录>
export XFORMERS_MARS_CPU_ONLY=1
export BUILD_VERSION=0.0.22+xformers0.0.22-hpcc3.10.2.6   # mars 版本标识（AGENTS.md §1）
python setup.py bdist_wheel
pip install --no-index --no-deps dist/xformers-*.whl
```

产物：`xformers/_C.so`（~500KB，纯 CPU C++，13 个 .cpp g++ 直编；NEEDED 含 HPCC
运行时库——运行需 `LD_LIBRARY_PATH` 含 SDK lib）+ `xformers/cpp_lib.json`
（`cuda: null`）+ `xformers/version.py`。

资源提示：13 个 C++ 文件分钟级、低内存；无 GPU kernel 编译（Triton 核运行时 JIT，
首跑有编译耗时）。共享机建议 `taskset -c 0-7 nice -n 10` 限核。

## 2. 验证

### 2.1 一键功能测试（推荐）

```bash
bash mars/tests/run_all.sh                 # 全量（GPU + CPU；flock 排队）
bash mars/tests/run_all.sh --skip-gpu      # 仅 CPU 可跑面
```

- 自动 export `HPCC_PATH`/`LD_LIBRARY_PATH`（早于任何 python 启动）；
  GPU 默认 `CUDA_VISIBLE_DEVICES=1` + `flock /home/test/.gpu-test.lock -w 7200`；
- 六套件 71 用例（含 12 项缺口定界）；结果 JSON + 日志落 `mars/tests/results/<时间戳>/`；
- 套件构成与判读：[docs/TESTING.md](docs/TESTING.md)。

### 2.2 双轨/厂商对照（可选）

```bash
VENV=/home/test/venv-xformers-vendor bash mars/tests/run_all.sh \
    --json-out mars/tests/results/vendor-run
```

预期差异仅 test_01 的 components/factory/helpers import（参考 wheel 无 blocksparse
守护 → import 链死；本仓守护后可用——「本仓更宽」类别）。

### 2.3 快速冒烟

```bash
python -c "
import torch, xformers.ops
q = torch.randn(2, 128, 8, 64, dtype=torch.float16, device='cuda')
out = xformers.ops.memory_efficient_attention(q, q, q)
print(out.shape, out.dtype)   # torch.Size([2, 128, 8, 64]) torch.float16
"
```

## 3. 运行（Demo）

Demo 案例见 [samples/](samples/README.md)：

- `samples/attention_mea/`：memory_efficient_attention 三方对拍示例
  （xformers 委派 vs flash_attn 直调 vs torch SDPA）
- `samples/triton_kernels/`：hcTriton 核示例（softmax/layer_norm/RMSNorm/dropout）

```bash
python samples/attention_mea/demo.py
python samples/triton_kernels/demo.py
```

## 4. 排错速查

| 症状 | 根因/规避 |
|---|---|
| `os.path.join(None, "include")` TypeError | 未设 `HPCC_PATH`（KI-XF-02） |
| flash op 不可用、派发报 CUDA backend 缺失 | venv 缺 tqdm → flash_attn 静默降级（KI-XF-03） |
| `mcr/hc_runtime.h file not found`（融合核编译） | hcPyTorch TensorExpr fuser 平台缺口（KI-XF-09）；`torch._C._jit_set_texpr_fuser_enabled(False)` |
| `_C.so` 加载失败 | `LD_LIBRARY_PATH` 需含 `/opt/hpcc/lib`（KI-XF-06） |
| `htkwCreateQueueBlock ioctl timeout` [E] | 驱动 hint 级噪声，自动重试成功，可忽略（KI-XF-04） |
| triton autotune "register spillover" | 个别 config 自动剔除，结果正确（KI-XF-07） |
