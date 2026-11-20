#!/bin/bash
set -euo pipefail
cd /workspace
case "${1:-}" in
    prepare)
        exec python -u prepare_data.py --config "${CONFIG_FILE:-configs/baseline.json}" \
            --output-dir /prepared --cache-dir /workspace/hf_cache
        ;;
    train)
        shift
        exec python -u train.py --config "${CONFIG_FILE:-configs/baseline.json}" \
            --data-dir /workspace/data --run-dir /results --device cuda \
            --threads "${THREADS:-16}" --max-runtime-seconds "${MAX_RUNTIME_SECONDS:-84600}" "$@"
        ;;
    *) echo 'Usage: singularity_script.sh prepare|train' >&2; exit 2 ;;
esac
