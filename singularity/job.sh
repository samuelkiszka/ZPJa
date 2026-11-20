#!/bin/bash
#PBS -N zpja_train
#PBS -l 'select=1:ncpus=2:mem=32gb:ngpus=1:gpu_mem=8gb:gpu_cap="sm_75,sm_80,sm_90":scratch_local=32gb'
#PBS -l walltime=8:00:00
#PBS -j oe
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${PBS_O_WORKDIR:?Submit from the project root}}"
source "$PROJECT_DIR/singularity/config.sh"
JOB_LABEL=train
source "$PROJECT_DIR/singularity/job_common.sh"
[[ -f "$CONTAINER_IMAGE" ]] || { echo "Missing image: $CONTAINER_IMAGE" >&2; exit 1; }
[[ -f "$PREPARED_DIR/prepared_manifest.json" ]] || {
    echo 'Prepared corpus is missing. Run the preparation job first.' >&2; exit 1;
}
mkdir -p "$RUN_DIR" "$SCRATCHDIR/workspace/data" "$SCRATCHDIR/workspace/tmp"
# Stage the visible corpus files without preserving storage-side permissions or ACLs.
cp -R -- "$PREPARED_DIR/"* "$SCRATCHDIR/workspace/data/"
export SINGULARITYENV_TMPDIR=/workspace/tmp
export SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_HF_DATASETS_OFFLINE=1
if command -v nvidia-smi >/dev/null; then nvidia-smi > "$LOG_DIR/nvidia-smi.txt"; fi
training_args=()
if [[ -n "${AUXILIARY_LOSS_TYPE:-}" || -n "${AUXILIARY_LOSS_WEIGHT:-}" ]]; then
    training_args=(--auxiliary-loss "${AUXILIARY_LOSS_TYPE:?Set auxiliary loss type}" "${AUXILIARY_LOSS_WEIGHT:?Set auxiliary loss weight}")
fi
# /results is persistent: every successful checkpoint commit survives scratch cleanup.
run_container --nv --bind "$SCRATCHDIR/workspace:/workspace" \
    --bind "$RUN_DIR:/results" --pwd /workspace "$CONTAINER_IMAGE" \
    bash /workspace/singularity/singularity_script.sh train "${training_args[@]}" \
    >> "$LOG_DIR/container.out" 2>> "$LOG_DIR/container.err"
