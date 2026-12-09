#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --worker-only ) ]]; then
    echo "Uso: bash install.sh [--worker-only]" >&2
    exit 2
fi

python3 -c 'import sys; sys.exit(sys.version_info[:2] not in ((3, 12), (3, 13)))' || {
    echo "Se requiere CPython 3.12 o 3.13 como python3." >&2
    exit 2
}
python3 -m venv .venv
python=.venv/bin/python
"$python" -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu -c constraints.txt
"$python" -m pip install -r requirements.txt
"$python" -m pip check
HF_HUB_DISABLE_XET=1 "$python" -m xray.checkpoint

if [[ $# -eq 0 ]]; then
    npm --prefix web ci
    npm --prefix web run build
fi
