#!/usr/bin/env python3
"""test_01 — import 面 + op 注册面 + 构建口径核验。

运行条件：任意（CPU 即可）；GPU 相关断言在无 CUDA 时自动降级为 SKIP 记录。
覆盖：
  - xformers 包与 _cpp_lib 加载（native 纯 CPU C++ 构建产物）
  - cpp_lib.json cuda=null（CPU-only 构建口径）
  - 9 个模块 import 面（ops/ops.fmha/triton/sparse/components/factory/profiler/checkpoint/helpers）
  - 21 个 torch.ops.xformers.* schema + xformers_flash::flash_fwd/flash_bwd 注册
退出码：0=全部符合预期；1=存在意外失败。
"""
import argparse
import json
import os
import sys
import traceback

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")  # 必须早于 import torch

import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--json-out", default=None)
args = ap.parse_args()

RESULTS = []


def case(name, fn):
    try:
        info = fn() or {}
        RESULTS.append({"name": name, "status": "PASS", "info": info})
        print(f"[PASS] {name} :: {info}")
    except Exception as e:  # noqa: BLE001
        RESULTS.append({"name": name, "status": "FAIL", "error": f"{type(e).__name__}: {e}"})
        print(f"[FAIL] {name} :: {type(e).__name__}: {e}")
        traceback.print_exc()


def c_cpp_lib():
    import xformers
    from xformers import _cpp_lib

    assert _cpp_lib._cpp_library_load_exception is None, (
        f"_C load failed: {_cpp_lib._cpp_library_load_exception!r}"
    )
    # CPU-only 构建口径：_built_with_cuda 必须为 False
    assert _cpp_lib._built_with_cuda is False, "_built_with_cuda should be False (CPU-only build)"
    return {"version": xformers.__version__, "built_with_cuda": False}


def c_cpp_lib_json():
    import xformers
    import os.path as osp

    p = osp.join(osp.dirname(xformers.__file__), "cpp_lib.json")
    with open(p) as f:
        meta = json.load(f)
    assert meta.get("cuda") is None, f"cpp_lib.json cuda should be null, got {meta.get('cuda')}"
    return {"cuda": None, "flash": meta.get("flash")}


def c_so_cpu_only():
    """_C.so 无设备代码段（纯 CPU C++ 构建产物核验）。"""
    import xformers
    import os.path as osp

    so = osp.join(osp.dirname(xformers.__file__), "_C.so")
    data = open(so, "rb").read()
    # CUDA fatbin/PTX 段标记不应出现（设备代码段缺失 = CPU-only）
    for marker in (b".nv_fatbin", b".nv_info"):
        assert marker not in data, f"_C.so contains device marker {marker}"
    return {"so_bytes": len(data), "device_sections": "none"}


MODULES = [
    "xformers.ops",
    "xformers.ops.fmha",
    "xformers.triton",
    "xformers.sparse",
    "xformers.components",
    "xformers.factory",
    "xformers.profiler",
    "xformers.checkpoint",
    "xformers.helpers",
]
for m in MODULES:
    def _imp(m=m):
        __import__(m)
        return {"imported": m}
    case(f"import::{m}", _imp)

XFORMERS_OPS = [
    "efficient_attention_forward_cutlass", "efficient_attention_backward_cutlass",
    "efficient_attention_forward_small_k", "efficient_attention_backward_small_k",
    "efficient_attention_forward_decoder", "matmul_with_mask",
    "sddmm_sputnik", "spmm_sputnik", "sparse_softmax_sputnik",
    "sparse_softmax_backward_sputnik", "index_select", "scaled_index_addF",
    "scaled_index_addB", "swiglu_packedw", "dual_gemm_silu_identity_mul",
    "silu_bw_fused", "gemm_fused_operand_sum", "_temp_dropout", "_cutlass_rand_uniform",
]


def c_op_registration():
    import xformers.ops  # noqa: F401  (ensure registration side effects)
    missing = []
    for n in XFORMERS_OPS:
        try:
            getattr(torch.ops.xformers, n)
        except Exception:  # noqa: BLE001
            missing.append(n)
    assert not missing, f"missing op schemas: {missing}"
    return {"xformers_ops": len(XFORMERS_OPS), "present": len(XFORMERS_OPS)}


def c_flash_op_registration():
    import xformers.ops.fmha.flash  # noqa: F401  (registers xformers_flash lib)
    getattr(torch.ops.xformers_flash, "flash_fwd")
    getattr(torch.ops.xformers_flash, "flash_bwd")
    return {"xformers_flash": ["flash_fwd", "flash_bwd"]}


case("cpp_lib_load", c_cpp_lib)
case("cpp_lib_json_cuda_null", c_cpp_lib_json)
case("so_cpu_only_no_device_sections", c_so_cpu_only)
case("op_registration_21", c_op_registration)
case("flash_op_registration", c_flash_op_registration)


def c_cuda_device():
    if not torch.cuda.is_available():
        return {"skipped": "no CUDA (CPU-only run)"}
    name = torch.cuda.get_device_name(0)
    cap = list(torch.cuda.get_device_capability(0))
    return {"device": name, "capability": cap}


case("cuda_device", c_cuda_device)

# ---- summary ----
npass = sum(1 for r in RESULTS if r["status"] == "PASS")
nfail = sum(1 for r in RESULTS if r["status"] == "FAIL")
summary = {"total": len(RESULTS), "pass": npass, "fail": nfail}
print(f"SUMMARY {summary}")
if args.json_out:
    with open(args.json_out, "w") as f:
        json.dump({"suite": "test_01_imports_ops", "summary": summary, "cases": RESULTS}, f, indent=1, default=str)
sys.exit(1 if nfail else 0)
