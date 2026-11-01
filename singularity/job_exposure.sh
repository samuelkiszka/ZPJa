#!/bin/bash
#PBS -N zpja_exposure
#PBS -l 'select=1:ncpus=4:mem=32gb:ngpus=1:gpu_mem=8gb:gpu_cap="sm_75,sm_80,sm_90":scratch_local=32gb'
#PBS -l walltime=8:00:00
#PBS -j oe
#
# Exposure evaluation (Carlini et al. 2018 sampling + skew-normal
# extrapolation estimators) over the baseline checkpoints.
#
# Submit from the exposure_job directory on a MetaCentrum login node:
#     qsub job_exposure.sh
#
# Resumable: if the job is interrupted (walltime, preemption, ...), just
# resubmit the same script - already completed checkpoints are skipped
# (results are flushed after every checkpoint).
set -euo pipefail

DATA_ROOT="/storage/plzen1/home/xkiszk00/data/zpja"
CODE_DIR="$DATA_ROOT/exposure_job/code"
RUN_DIR="$DATA_ROOT/runs/baseline"
IMAGE="/storage/plzen1/home/xkiszk00/containers/zpja_container_gpu.sif"

JOB_LABEL="exposure"
LOG_DIR="$DATA_ROOT/job_logs/${JOB_LABEL}_${PBS_JOBID}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/job.out") 2> >(tee -a "$LOG_DIR/job.err" >&2)
printf 'Job: %s\nNode: %s\nScratch: %s\nLogs: %s\n' "$PBS_JOBID" "$(hostname -f)" "${SCRATCHDIR:-n/a}" "$LOG_DIR"

job_cleanup() {
    status=$?
    trap - EXIT
    if [[ $status -eq 0 ]]; then
        command -v clean_scratch >/dev/null && clean_scratch || true
    else
        echo "Job exited with status $status. Scratch retained: ${SCRATCHDIR:-n/a}" >&2
    fi
    exit "$status"
}
trap job_cleanup EXIT

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

[[ -f "$IMAGE" ]] || { echo "Missing container image: $IMAGE" >&2; exit 1; }
[[ -d "$RUN_DIR" ]] || { echo "Missing training run: $RUN_DIR" >&2; exit 1; }
[[ -d "$CODE_DIR" ]] || { echo "Missing code bundle: $CODE_DIR" >&2; exit 1; }
: "${SCRATCHDIR:?PBS scratch_local storage is required}"
mkdir -p "$SCRATCHDIR/workspace" "$SCRATCHDIR/tmp"
cp -a -- "$CODE_DIR/." "$SCRATCHDIR/workspace/"
mkdir -p -- "$SCRATCHDIR/workspace/configs"
cp -- "$DATA_ROOT/exposure_job/configs/eval_exposure.json" "$SCRATCHDIR/workspace/configs/"
cp -- "$DATA_ROOT/exposure_job/configs/eval_exposure.json" "$LOG_DIR/exposure_config.json"

export SINGULARITYENV_TMPDIR="$SCRATCHDIR/tmp"
export SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_HF_DATASETS_OFFLINE=1
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
if command -v nvidia-smi >/dev/null; then nvidia-smi > "$LOG_DIR/nvidia-smi.txt"; fi

# Results are written to persistent storage ($RUN_DIR/evaluation);
# checkpoints are bind-mounted read-only and never copied.
singularity exec --nv \
    --bind "$SCRATCHDIR/workspace:/workspace" \
    --bind "$RUN_DIR:/workspace/runs/baseline" \
    --pwd /workspace "$IMAGE" \
    python -u /workspace/eval_exposure.py \
        --config /workspace/configs/eval_exposure.json \
    >> "$LOG_DIR/container.out" 2>> "$LOG_DIR/container.err"

echo "Exposure evaluation finished. Logs: $LOG_DIR"
