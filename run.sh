#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mode=${1:-web}
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
    web) mode=server ;;
    worker|reference|validate) ;;
    *) echo "Uso: bash run.sh [web|worker|reference|validate] [opciones]" >&2; exit 2 ;;
esac
exec .venv/bin/python -m "xray.$mode" "$@"
