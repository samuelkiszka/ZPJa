#!/bin/bash
#PBS -N zpja_eval_aux
#PBS -l 'select=1:ncpus=4:mem=32gb:ngpus=1:gpu_mem=8gb:gpu_cap="sm_75,sm_80,sm_90":scratch_local=32gb'
#PBS -l walltime=8:00:00
#PBS -j oe
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${PBS_O_WORKDIR:?Submit from the project root}}"
source "$PROJECT_DIR/singularity/config.sh"
JOB_LABEL=eval_auxiliary
CONFIG_FILE="$EVAL_ACC_CONFIG_FILE"
source "$PROJECT_DIR/singularity/job_common.sh"
[[ -f "$CONTAINER_IMAGE" ]] || { echo "Missing image: $CONTAINER_IMAGE" >&2; exit 1; }
[[ -d "$RUN_DIR" ]] || { echo "Missing training run: $RUN_DIR" >&2; exit 1; }
cp -- "$PROJECT_DIR/eval_exposure.py" "$SCRATCHDIR/workspace/"
cp -- "$PROJECT_DIR/singularity/eval_auxiliary.py" "$SCRATCHDIR/workspace/singularity/"
container_run="/workspace/runs/$(basename -- "$RUN_DIR")"
mkdir -p "$SCRATCHDIR$container_run" "$SCRATCHDIR/workspace/tmp"
export SINGULARITYENV_TMPDIR=/workspace/tmp
export SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_HF_DATASETS_OFFLINE=1
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
if command -v nvidia-smi >/dev/null; then nvidia-smi > "$LOG_DIR/nvidia-smi.txt"; fi

# Bind under the staged workspace so the container can resolve the mount target.
run_container --nv --bind "$SCRATCHDIR/workspace:/workspace" \
    --bind "$RUN_DIR:$container_run" --pwd /workspace "$CONTAINER_IMAGE" \
    python -u /workspace/singularity/eval_auxiliary.py "$container_run" \
        --accuracy-config "/workspace/$CONFIG_FILE" \
        --threads "$THREADS" --max-runtime-seconds "$MAX_RUNTIME_SECONDS" \
    >> "$LOG_DIR/container.out" 2>> "$LOG_DIR/container.err"
