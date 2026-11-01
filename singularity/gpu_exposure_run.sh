#!/bin/bash
# Full exposure evaluation on the RTX 5090: all 233 checkpoints, all 3 models.
#
# Stops the qwen38-nvfp4 container to free the GPU and GUARANTEES it is
# started again when this script exits, for any reason (normal end, error,
# SIGINT, SIGTERM, shell exit). Detach it with setsid/nohup so it survives
# the caller.
#
#   setsid nohup /tmp/gpu_exposure_run.sh >/dev/null 2>&1 </dev/null &
#
set -u

PROJ=/home/ruslan/nlp_project
ZPJA=$PROJ/ZPJa
PY=$PROJ/.venv/bin/python
CONFIG=$PROJ/data/exposure_job/configs/eval_exposure_gpu_all.json
LOG=$PROJ/data/job_logs/gpu_exposure.log
EVAL=$PROJ/data/runs/baseline/evaluation
CONTAINER=qwen38-nvfp4

log() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }

start_engine() {
    log "restarting $CONTAINER"
    docker start "$CONTAINER" >> "$LOG" 2>&1
    for _ in $(seq 1 60); do
        [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" = "true" ] && {
            log "$CONTAINER is running again"; return 0; }
        sleep 5
    done
    log "WARNING: $CONTAINER did not report running; check 'docker ps -a'"
    return 1
}

cleanup() {
    trap - EXIT INT TERM
    log "script exiting (status $?) - restoring the engine"
    start_engine
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

log "=== full exposure evaluation: all checkpoints, all models ==="
log "GPU before: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"

# 1. free the GPU
if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" = "true" ]; then
    log "stopping $CONTAINER to free the GPU"
    docker stop --time 60 "$CONTAINER" >> "$LOG" 2>&1
fi
for _ in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$used" -lt 2000 ] && break
    sleep 5
done
log "GPU after stop: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"

# 2. preflight: two small checkpoints, abort before the long run if broken
cd "$ZPJA" || exit 1
rm -f /tmp/preflight_exposure.csv /tmp/preflight_exposure_summary.csv
OMP_NUM_THREADS=2 "$PY" -u eval_exposure.py --config /tmp/preflight_exposure.json     --device cuda >> "$LOG" 2>&1
if [ ! -s /tmp/preflight_exposure.csv ] || [ "$(wc -l < /tmp/preflight_exposure.csv)" -lt 2 ]; then
    log "PREFLIGHT FAILED - not starting the full run"
    exit 3
fi
log "preflight OK ($(($(wc -l < /tmp/preflight_exposure.csv) - 1)) rows for 2 checkpoints)"

# 3. evaluate every checkpoint
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  "$PY" -u eval_exposure.py --config "$CONFIG" --device cuda >> "$LOG" 2>&1
eval_rc=$?
log "evaluation finished (rc=$eval_rc)"

# 4. reports from the combined CSV
if [ -s "$EVAL/exposure.csv" ]; then
    OMP_NUM_THREADS=4 "$PY" analyze_exposure.py \
        --exposure "$EVAL/exposure.csv" \
        --extraction "$EVAL/extraction_accuracy_summary.csv" \
        --out-dir "$EVAL/exposure_figures" \
        --markdown "$EVAL/exposure_report.md" \
        --title "All models, all checkpoints" >> "$LOG" 2>&1
    log "report written (rc=$?)"
fi
exit $eval_rc
