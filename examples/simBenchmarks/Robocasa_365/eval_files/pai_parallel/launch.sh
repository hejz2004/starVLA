#!/usr/bin/env bash
set -Eeuo pipefail
: "${SOURCE:?}" "${RUNTIME_BUNDLE:?}" "${ASSETS:?}" "${RUN_ROOT:?}"
mkdir -p "$RUN_ROOT"
exec > >(tee -a "$RUN_ROOT/bootstrap.log") 2>&1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export USE_TF=0 USE_FLAX=0 NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MALLOC_ARENA_MAX=1 LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
export PATH="/opt/ac2/bin:$PATH"
cd "$SOURCE"
python - "$RUN_ROOT/core-constraints.txt" <<'PY'
import importlib.metadata as m,sys
assert 'ppu' in m.version('torch')
with open(sys.argv[1],'w') as f:
 for name in ['torch','torchvision','torchaudio','transformers','accelerate','deepspeed','triton']:
  f.write(f'{name}=={m.version(name)}\n')
PY
if [[ "${INSTALL_DEPS:-1}" == 1 ]]; then
 apt-get update
 DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libosmesa6 libegl1 libgl1 libglib2.0-0 libxkbcommon0
 python -m pip install --disable-pip-version-check -c "$RUN_ROOT/core-constraints.txt" -r "$SOURCE/examples/simBenchmarks/Robocasa_365/eval_files/pai_parallel/requirements.txt"
fi
python - "$RUNTIME_BUNDLE" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
expected=json.loads((root/'manifest.json').read_text())['runtime_sha256']
actual=hashlib.file_digest((root/'runtime.tar.gz').open('rb'),'sha256').hexdigest()
assert actual == expected, "Runtime archive digest mismatch"
PY
tar -xzf "$RUNTIME_BUNDLE/runtime.tar.gz" -C /
test -d "$ASSETS"
if [[ ! -e /opt/robocasa/robocasa/models/assets ]]; then
 ln -s "$ASSETS" /opt/robocasa/robocasa/models/assets
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m pip freeze > "$RUN_ROOT/policy-packages.txt"
if [[ "${PREPARE_ONLY:-0}" == 1 ]]; then exit 0; fi
exec python "$SOURCE/examples/simBenchmarks/Robocasa_365/eval_files/pai_parallel/run_node.py"
