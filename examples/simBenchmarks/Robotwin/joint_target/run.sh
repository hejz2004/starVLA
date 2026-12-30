#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../../../.."
mode="${1:-}"
case "$mode" in
  prepare|native|mv12) ;;
  *) echo "Usage: bash $0 {prepare|native|mv12}" >&2; exit 2 ;;
esac
: "${ROBOTWIN_DATA_ROOT:?Set the absolute path containing dataset/}"
: "${ROBOTWIN_RUN_ROOT:?Set an absolute writable experiment path}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false
if [[ "$mode" == prepare ]]; then
  mkdir -p "$ROBOTWIN_RUN_ROOT/assets"
  exec python "$here/prepare_assets.py"
fi
: "${QWEN3_VL_PATH:?Set the local path to Qwen3-VL-2B-Instruct}"
test -f "$ROBOTWIN_RUN_ROOT/assets/VALIDATED.json" || { echo "Run prepare first" >&2; exit 1; }
export ACCELERATE_DEEPSPEED_ZERO_STAGE=2 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
export SWANLAB_MODE="${SWANLAB_MODE:-local}"
unset STARVLA_DISABLE_DEEPSPEED
python scripts/ensure_swanlab.py
python - "$here/$mode.yaml" <<'PY'
import sys
from pathlib import Path
from omegaconf import OmegaConf
cfg = OmegaConf.load(sys.argv[1])
out = Path(cfg.run_root_dir) / cfg.run_id
out.mkdir(parents=True, exist_ok=False)
PY
exec python -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 \
  --max-restarts=0 "$here/train_entry.py" "$here/$mode.yaml"
