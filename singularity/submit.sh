#!/bin/bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$script_dir/.." && pwd)"
source "$script_dir/config.sh"
cd "$PROJECT_DIR"

variables="PROJECT_DIR=$PROJECT_DIR,DATA_ROOT=$DATA_ROOT,CONTAINER_IMAGE=$CONTAINER_IMAGE"
variables+=",CONFIG_FILE=$CONFIG_FILE,RUN_NAME=$RUN_NAME,PREPARED_DIR=$PREPARED_DIR"
variables+=",EVAL_ACC_CONFIG_FILE=$EVAL_ACC_CONFIG_FILE"
variables+=",RUN_DIR=$RUN_DIR,LOG_ROOT=$LOG_ROOT,THREADS=$THREADS,MAX_RUNTIME_SECONDS=$MAX_RUNTIME_SECONDS"
submit() {
    local id
    id="$(qsub -v "$variables" "$@")"
    [[ "$id" =~ ^[0-9]+([.][a-zA-Z0-9_.-]+)?$ ]] || {
        echo "Unexpected qsub response: $id" >&2; exit 1;
    }
    echo "Submitted $*: $id" >&2
    printf '%s\n' "$id"
}

case "${1:-all}" in
    build) submit singularity/job_build.sh ;;
    prepare) submit singularity/job_prepare.sh ;;
    train) submit singularity/job.sh ;;
    eval_acc) submit singularity/job_eval_acc.sh ;;
    all)
        dependency=()
        if [[ ! -f "$CONTAINER_IMAGE" ]]; then
            build_id="$(submit singularity/job_build.sh)"
            dependency=(-W "depend=afterok:$build_id")
        fi
        prepare_id="$(submit "${dependency[@]}" singularity/job_prepare.sh)"
        train_id="$(submit -W "depend=afterok:$prepare_id" singularity/job.sh)"
        submit -W "depend=afterok:$train_id" singularity/job_eval_acc.sh
        ;;
    *) echo 'Usage: bash singularity/submit.sh [all|build|prepare|train|eval_acc]' >&2; exit 2 ;;
esac
