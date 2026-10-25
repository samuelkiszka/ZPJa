#!/bin/bash
#PBS -N zpja_build
#PBS -l select=1:ncpus=4:mem=16gb:scratch_local=64gb
#PBS -l walltime=02:00:00
#PBS -j oe
set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${PBS_O_WORKDIR:?Submit from the project root}}"
source "$PROJECT_DIR/singularity/config.sh"
JOB_LABEL=build
source "$PROJECT_DIR/singularity/job_common.sh"
BUILD_WORKDIR="$SCRATCHDIR" BUILD_MODE=fakeroot bash "$PROJECT_DIR/singularity/build_singularity.sh"
