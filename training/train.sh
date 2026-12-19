#!/usr/bin/env bash
# Run from any directory. Keep training dependencies out of the simulator environment.
set -euo pipefail
cd "$(dirname "$0")/.."
python=training/.venv/bin/python
if [[ ! -x "$python" ]]; then
    uv venv --python 3.12 training/.venv
fi
uv pip install --python "$python" -r training/requirements.lock
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
exec "$python" -u -m training.reproduce "$@"
