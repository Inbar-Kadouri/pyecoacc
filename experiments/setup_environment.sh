#!/bin/bash
# One-time setup on the SLURM login node: builds experiments/.venv-slurm with the pinned
# packages for all models and pyecoacc itself (from this repository), then checks it.
#
# Run once after cloning (and again only if requirements-slurm.txt changes):
#   bash setup_environment.sh
# Override the Python interpreter if needed:
#   PYTHON_CMD=/path/to/python3.11 bash setup_environment.sh
set -euo pipefail
cd "$(dirname "$0")"

# 1. A supported Python (3.10-3.12)
if [[ -z "${PYTHON_CMD:-}" ]]; then
    for candidate in python3.11 python3.10 python3.12 python3; do
        if command -v "${candidate}" >/dev/null 2>&1; then PYTHON_CMD="${candidate}"; break; fi
    done
fi
command -v "${PYTHON_CMD:-}" >/dev/null 2>&1 || { echo "No Python found. Load a Python module or set PYTHON_CMD." >&2; exit 1; }
"${PYTHON_CMD}" -c "import sys; assert (3, 10) <= sys.version_info[:2] < (3, 13), 'Python 3.10-3.12 is required'; print('Using Python', sys.version.split()[0])"

# 2. The environment
if [[ ! -x .venv-slurm/bin/python ]]; then
    if command -v uv >/dev/null 2>&1; then uv venv .venv-slurm --python "${PYTHON_CMD}"; else "${PYTHON_CMD}" -m venv .venv-slurm; fi
fi
PY_BIN=.venv-slurm/bin/python

# 3. Pinned packages, CPU-only PyTorch, then pyecoacc from this repository (editable, no extra dependencies)
if command -v uv >/dev/null 2>&1; then
    PIP=(uv pip install --python "${PY_BIN}")
else
    "${PY_BIN}" -m pip install --upgrade pip
    PIP=("${PY_BIN}" -m pip install)
fi
"${PIP[@]}" -r requirements-slurm.txt
"${PIP[@]}" --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple "torch==2.5.1"
"${PIP[@]}" -e .. --no-deps

# 4. Check: every model library imports and every dataset loads
"${PY_BIN}" - <<'PY'
import importlib
for name in ["numpy", "pandas", "sklearn", "sktime", "numba", "xgboost", "torch", "skorch", "pyecoacc"]:
    importlib.import_module(name)
from run import DATASETS, HERE
from pyecoacc.datasets.loader import load_dataset
for dataset in DATASETS:
    load_dataset(dataset, data_dir=str(HERE.parent / "data"))
print(f"All packages import; all {len(DATASETS)} datasets load from {HERE.parent / 'data'}")
PY
echo ""
echo "Environment ready. Optional quick test (a few seconds):"
echo "  ${PY_BIN} run.py --dataset Harel-Baboons --model RF --output-dir smoke_test"
echo "Then submit everything with:  bash submit_pipeline.sh"
