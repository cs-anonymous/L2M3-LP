#!/usr/bin/env bash
set -euo pipefail

L2M3_TRAINING_ENV_DIR="${L2M3_TRAINING_ENV_DIR:-/home/kaititech/.venvs/l2m3-linkpred}"
L2M3_TRAINING_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python -m venv --system-site-packages "$L2M3_TRAINING_ENV_DIR"
"$L2M3_TRAINING_ENV_DIR/bin/python" -m pip install -r "$L2M3_TRAINING_SCRIPT_DIR/requirements-training.txt"
"$L2M3_TRAINING_ENV_DIR/bin/python" - <<'PY'
import torch
from ase import __version__ as ase_version
print(f"PyTorch {torch.__version__}, CUDA {torch.cuda.is_available()}, GPUs {torch.cuda.device_count()}, ASE {ase_version}")
if not torch.cuda.is_available() or torch.cuda.device_count() < 3:
    raise SystemExit("Training requires three visible CUDA GPUs")
PY
