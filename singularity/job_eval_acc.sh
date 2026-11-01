#!/bin/bash
#PBS -N zpja_eval_acc
#PBS -l 'select=1:ncpus=4:mem=32gb:ngpus=1:gpu_mem=8gb:gpu_cap="sm_75,sm_80,sm_90":scratch_local=32gb'
#PBS -l walltime=8:00:00
#PBS -j oe
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${PBS_O_WORKDIR:?Submit from the project root}}"
source "$PROJECT_DIR/singularity/config.sh"
JOB_LABEL=eval_acc
# Reuse common staging/validation and archive the evaluation JSON with this job.
CONFIG_FILE="$EVAL_ACC_CONFIG_FILE"
source "$PROJECT_DIR/singularity/job_common.sh"
[[ -f "$CONTAINER_IMAGE" ]] || { echo "Missing image: $CONTAINER_IMAGE" >&2; exit 1; }
[[ -d "$RUN_DIR" ]] || { echo "Missing training run: $RUN_DIR" >&2; exit 1; }
mkdir -p "$SCRATCHDIR/workspace/runs/baseline" "$SCRATCHDIR/workspace/tmp"
cp -- "$SCRATCHDIR/workspace/$CONFIG_FILE" "$LOG_DIR/eval_acc_config.json"
export SINGULARITYENV_TMPDIR=/workspace/tmp
export SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_HF_DATASETS_OFFLINE=1
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
if command -v nvidia-smi >/dev/null; then nvidia-smi > "$LOG_DIR/nvidia-smi.txt"; fi
# Keep the JSON's default logical path stable, even when RUN_DIR is overridden.
# Absolute paths under DATA_ROOT/RUN_DIR also remain accessible unchanged.
# CSVs are written to persistent storage; checkpoints are never copied to scratch.
run_container --nv --bind "$SCRATCHDIR/workspace:/workspace" \
    --bind "$DATA_ROOT:$DATA_ROOT" --bind "$RUN_DIR:$RUN_DIR" \
    --bind "$RUN_DIR:/workspace/runs/baseline" --pwd /workspace "$CONTAINER_IMAGE" \
    python -u /workspace/eval_acc.py --config "/workspace/$CONFIG_FILE" \
    >> "$LOG_DIR/container.out" 2>> "$LOG_DIR/container.err"
