#!/bin/bash
# =============================================================================
# mars/scripts/install_deps.sh — xformers-mars 依赖安装（离线感知）
#
# 用法:
#   bash mars/scripts/install_deps.sh [wheelhouse目录]
#
# 行为:
#   - 提供 wheelhouse 目录（或环境 WHEELHOUSE）→ 离线安装:
#       pip install --no-index --find-links <wheelhouse> -r mars/requirements.txt
#   - 未提供且无网络 → fail-fast（air-gapped 机器不静默回落）
#   - 平台栈组件（torch/triton/flash_attn 的 hpcc 构建）随 Mars HTHPCC 栈提供，
#     本脚本只装 pip 依赖面；flash_attn 若 wheelhouse 内无则提示手工安装。
# =============================================================================
set -eu

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$HERE/../.."
WHEELHOUSE="${1:-${WHEELHOUSE:-}}"

PY="${PYTHON:-python3}"

if [ ! -f "$REPO/mars/requirements.txt" ]; then
    echo "FATAL: mars/requirements.txt not found (run from repo)" >&2
    exit 2
fi

if [ -n "$WHEELHOUSE" ] && [ -d "$WHEELHOUSE" ]; then
    echo "== offline install from wheelhouse: $WHEELHOUSE =="
    "$PY" -m pip install --no-index --find-links "$WHEELHOUSE" \
        -r "$REPO/mars/requirements.txt"
else
    echo "== no wheelhouse provided; attempting online install =="
    if ! "$PY" -m pip install -r "$REPO/mars/requirements.txt" 2>"$REPO/.install_deps_err.log"; then
        echo "FATAL: online install failed (air-gapped?). Provide a wheelhouse dir:" >&2
        echo "  bash mars/scripts/install_deps.sh /path/to/wheelhouse" >&2
        tail -5 "$REPO/.install_deps_err.log" >&2
        rm -f "$REPO/.install_deps_err.log"
        exit 1
    fi
    rm -f "$REPO/.install_deps_err.log"
fi

echo "== deps installed; verify imports =="
"$PY" - << 'EOF'
import importlib
for m in ("numpy", "scipy", "tqdm", "packaging"):
    importlib.import_module(m)
    print(f"  ok: {m}")
try:
    import flash_attn
    print(f"  ok: flash_attn {flash_attn.__version__}")
except ImportError:
    print("  WARN: flash_attn missing (GPU attention delegation unavailable;"
          " install the hpcc flash_attn build manually)")
EOF
echo "INSTALL_DEPS_DONE"
