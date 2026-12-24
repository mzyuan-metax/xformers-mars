#!/bin/bash
# =============================================================================
# mars/tests/run_all.sh — xformers-mars 功能测试一键 runner
#
# 用法:
#   bash mars/tests/run_all.sh                 # 全量（GPU + CPU）
#   bash mars/tests/run_all.sh --skip-gpu      # 仅 CPU 可跑面（无 GPU 环境）
#   bash mars/tests/run_all.sh --json-out DIR  # 结果 JSON 输出目录
#
# 环境（均可被外部覆盖）:
#   VENV                 默认 /home/test/venv-xformers（含 torch/flash_attn/triton/xformers）
#   CUDA_VISIBLE_DEVICES 默认 1（GPU1；GPU0 为外部服务保留）
#   HPCC_PATH            默认 /opt/hpcc（Triton 运行时必需，自动 export 早于 python 启动）
#   GPU_LOCK             默认 /home/test/.gpu-test.lock（flock 排队，-w 7200）
#
# 说明:
#   - HPCC_PATH / LD_LIBRARY_PATH 在本脚本内自动 export（早于任何 python 调用）；
#   - GPU 测试经 flock 排队（flock file cmd 形式，不加 `--`；rc 经 exec 自然捕获）；
#   - 相对路径自检：本脚本位于 <repo>/mars/tests/，仓库根 = $HERE/../..；
#   - 每个测试脚本独立退出码：0=全部符合预期（含「预期行为=文档化缺口」的定界用例），
#     非 0=存在意外失败；末尾输出 SUMMARY 并聚合退出码。
# =============================================================================
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$HERE/../.."
ORIG_ARGS=("$@")  # flock re-exec 前保存原始参数（case/shift 会消费 $@）

# ---- 相对路径自检（仓库根必须含 setup.py 与 xformers/）----
if [ ! -f "$REPO/setup.py" ] || [ ! -d "$REPO/xformers" ]; then
    echo "FATAL: repo root self-check failed (expected setup.py + xformers/ at $REPO)" >&2
    exit 2
fi

# ---- 参数 ----
SKIP_GPU=0
JSON_OUT="$HERE/results/$(date +%Y%m%d-%H%M%S)"
while [ $# -gt 0 ]; do
    case "$1" in
        --skip-gpu) SKIP_GPU=1; shift ;;
        --json-out) JSON_OUT="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

# ---- 环境（HPCC_PATH 先于任何 python/torch 启动）----
VENV="${VENV:-/home/test/venv-xformers}"
PY="$VENV/bin/python"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export LD_LIBRARY_PATH="/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"
export PYTHONDONTWRITEBYTECODE=1

if [ ! -x "$PY" ]; then
    echo "FATAL: venv python not found: $PY (set VENV=...)" >&2
    exit 2
fi

# ---- GPU flock 排队（仅全量模式；--skip-gpu 不占卡）----
GPU_LOCK="${GPU_LOCK:-/home/test/.gpu-test.lock}"
if [ "$SKIP_GPU" -eq 0 ]; then
    if [ "${XFM_TESTS_LOCKED:-0}" != "1" ]; then
        if [ ! -f "$GPU_LOCK" ]; then
            touch "$GPU_LOCK" 2>/dev/null || true
        fi
        if [ -w "$GPU_LOCK" ] 2>/dev/null || [ -w "$(dirname "$GPU_LOCK")" ] 2>/dev/null; then
            echo "== acquiring GPU lock: $GPU_LOCK (flock -w 7200) =="
            exec env XFM_TESTS_LOCKED=1 flock -w 7200 "$GPU_LOCK" "$0" ${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}
        else
            echo "WARN: GPU lock not writable ($GPU_LOCK); running without lock" >&2
        fi
    fi
    # GPU 空闲检查（信息性；有外部负载时告警但不中断——flock 已排队）
    if command -v ht-smi >/dev/null 2>&1; then
        echo "== ht-smi (informational) =="
        ht-smi 2>/dev/null | tail -12 || true
    fi
fi

mkdir -p "$JSON_OUT"
echo "== results dir: $JSON_OUT =="
echo "== python: $PY =="
echo "== CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES HPCC_PATH=$HPCC_PATH =="

# ---- 测试套件 ----
if [ "$SKIP_GPU" -eq 1 ]; then
    SUITES="test_01_imports_ops.py test_03_cpu_native.py"
else
    SUITES="test_01_imports_ops.py test_02_fmha_flash.py test_03_cpu_native.py test_04_triton_kernels.py test_05_components.py test_06_gap_boundaries.py"
fi

declare -A RC
FAILED=0
for t in $SUITES; do
    echo ""
    echo "======== RUN $t ========"
    # GPU 重套件给足 Triton JIT/autotune 时间；其余常规
    case "$t" in
        test_02*|test_04*) TMO=3600 ;;
        *) TMO=1200 ;;
    esac
    timeout "$TMO" "$PY" "$HERE/$t" --json-out "$JSON_OUT/$t.json" 2>&1 | tee "$JSON_OUT/$t.log"
    rc=${PIPESTATUS[0]}
    RC[$t]=$rc
    if [ "$rc" -ne 0 ]; then FAILED=1; fi
    echo "======== $t rc=$rc ========"
done

echo ""
echo "================ SUMMARY ================"
for t in $SUITES; do
    echo "  $t : rc=${RC[$t]}"
done
if [ "$FAILED" -eq 0 ]; then
    echo "RUN_ALL: PASS"
else
    echo "RUN_ALL: FAIL"
fi
exit "$FAILED"
