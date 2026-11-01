#!/bin/bash
# Sourced by PBS jobs after config.sh; shell options belong to the caller.
: "${SCRATCHDIR:?PBS must allocate scratch_local storage}"
: "${PBS_JOBID:?Run this script through qsub}"
[[ -d "$PROJECT_DIR" ]] || { echo "Missing project: $PROJECT_DIR" >&2; exit 1; }

job_label="${JOB_LABEL:-training}"
LOG_DIR="${LOG_ROOT}/${job_label}_${PBS_JOBID}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR" "$SCRATCHDIR/workspace" "$SCRATCHDIR/tmp" "$SCRATCHDIR/cache"
exec > >(tee -a "$LOG_DIR/job.out") 2> >(tee -a "$LOG_DIR/job.err" >&2)
printf 'Job: %s\nNode: %s\nScratch: %s\nLogs: %s\n' \
    "$PBS_JOBID" "$(hostname -f)" "$SCRATCHDIR" "$LOG_DIR"
job_cleanup() {
    status=$?
    trap - EXIT
    if [[ "$status" -eq 0 || "$status" -eq 75 ]]; then
        if command -v clean_scratch >/dev/null; then clean_scratch; fi
    else
        export CLEAN_SCRATCH=false
        echo "Job exited with status $status. Scratch retained for inspection: $SCRATCHDIR" >&2
    fi
    exit "$status"
}
trap job_cleanup EXIT

export TMPDIR="$SCRATCHDIR/tmp"
export SINGULARITY_TMPDIR="$SCRATCHDIR/tmp"
export SINGULARITY_CACHEDIR="$SCRATCHDIR/cache"
export SINGULARITY_LOCALCACHEDIR="$SCRATCHDIR/cache"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"

# Stage only source/configuration, never .git, downloaded data, or checkpoint trees.
for item in src third_party configs prepare_data.py train.py eval.py eval_acc.py requirements.txt; do
    cp -R -- "$PROJECT_DIR/$item" "$SCRATCHDIR/workspace/"
done
mkdir -p "$SCRATCHDIR/workspace/singularity"
cp -- "$PROJECT_DIR"/singularity/*.sh "$PROJECT_DIR"/singularity/*.def \
    "$SCRATCHDIR/workspace/singularity/"
if [[ "$CONFIG_FILE" = /* || "$CONFIG_FILE" = *..* || ! -f "$PROJECT_DIR/$CONFIG_FILE" ]]; then
    echo 'CONFIG_FILE must be an existing project-relative configuration path without ..' >&2
    exit 1
fi
mkdir -p -- "$(dirname -- "$SCRATCHDIR/workspace/$CONFIG_FILE")"
cp -- "$PROJECT_DIR/$CONFIG_FILE" "$SCRATCHDIR/workspace/$CONFIG_FILE"
cp -- "$PROJECT_DIR/$CONFIG_FILE" "$LOG_DIR/experiment_config.json"
if command -v git >/dev/null &&
    [[ "$(git -C "$PROJECT_DIR" rev-parse --is-inside-work-tree 2>/dev/null)" = true ]]; then
    git -C "$PROJECT_DIR" rev-parse HEAD > "$LOG_DIR/git_revision.txt" || true
    git -C "$PROJECT_DIR" diff --stat > "$LOG_DIR/git_diff_stat.txt" || true
else
    printf 'Git metadata unavailable: this project directory has no Git working tree.\n' \
        > "$LOG_DIR/git_revision.txt"
    printf 'Git diff unavailable for this source upload.\n' > "$LOG_DIR/git_diff_stat.txt"
fi

run_container() {
    local pid status
    singularity exec "$@" &
    pid=$!
    trap 'kill -TERM "$pid" 2>/dev/null || true' TERM INT
    if wait "$pid"; then status=0; else status=$?; fi
    # A trapped signal can interrupt wait before the child actually exits.
    if kill -0 "$pid" 2>/dev/null; then
        if wait "$pid"; then status=0; else status=$?; fi
    fi
    trap - TERM INT
    return "$status"
}
