#!/bin/bash
#PBS -N zpja_prepare
#PBS -l select=1:ncpus=4:mem=16gb:scratch_local=32gb
#PBS -l walltime=04:00:00
#PBS -j oe
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${PBS_O_WORKDIR:?Submit from the project root}}"
source "$PROJECT_DIR/singularity/config.sh"
JOB_LABEL=prepare
source "$PROJECT_DIR/singularity/job_common.sh"
[[ -f "$CONTAINER_IMAGE" ]] || { echo "Missing image: $CONTAINER_IMAGE" >&2; exit 1; }
mkdir -p "$PREPARED_DIR" "$DATA_ROOT"
export SINGULARITYENV_HF_HOME=/workspace/hf_cache
export SINGULARITYENV_TMPDIR=/workspace/tmp
mkdir -p "$SCRATCHDIR/workspace/tmp"
# Downloads and Arrow caches remain on scratch. Only the prepared corpus is persistent.
run_container --bind "$SCRATCHDIR/workspace:/workspace" \
    --bind "$PREPARED_DIR:/prepared" --pwd /workspace "$CONTAINER_IMAGE" \
    bash /workspace/singularity/singularity_script.sh prepare \
    >> "$LOG_DIR/container.out" 2>> "$LOG_DIR/container.err"
