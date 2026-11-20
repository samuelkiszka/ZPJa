#!/bin/bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$script_dir/.." && pwd)"
mode="${1:-all}"
if [[ "$mode" == auxiliary ]]; then
    if [[ $# -ne 3 || ! "$2" =~ ^[a-z][a-z0-9_]*$ || ! "$3" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo 'Usage: bash singularity/submit.sh auxiliary TYPE WEIGHT' >&2
        exit 2
    fi
    CONFIG_FILE="${CONFIG_FILE:-configs/auxiliary_2m.json}"
    RUN_NAME="${RUN_NAME:-auxiliary_2m_$2_$3}"
fi
source "$script_dir/config.sh"
cd "$PROJECT_DIR"

variables="PROJECT_DIR=$PROJECT_DIR,DATA_ROOT=$DATA_ROOT,CONTAINER_IMAGE=$CONTAINER_IMAGE"
variables+=",CONFIG_FILE=$CONFIG_FILE,PREPARED_DIR=$PREPARED_DIR"
variables+=",EVAL_ACC_CONFIG_FILE=$EVAL_ACC_CONFIG_FILE"
variables+=",LOG_ROOT=$LOG_ROOT,THREADS=$THREADS,MAX_RUNTIME_SECONDS=$MAX_RUNTIME_SECONDS"
if [[ "$mode" == auxiliary ]]; then
    variables+=",AUXILIARY_LOSS_TYPE=$2,AUXILIARY_LOSS_WEIGHT=$3"
fi
submit() {
    local id
    id="$(qsub -v "$variables,RUN_NAME=$RUN_NAME,RUN_DIR=$RUN_DIR" "$@")"
    [[ "$id" =~ ^[0-9]+([.][a-zA-Z0-9_.-]+)?$ ]] || {
        echo "Unexpected qsub response: $id" >&2; exit 1;
    }
    echo "Submitted $*: $id" >&2
    printf '%s\n' "$id"
}

case "$mode" in
    build) submit singularity/job_build.sh ;;
    prepare) submit singularity/job_prepare.sh ;;
    train|auxiliary) submit singularity/job.sh ;;
    eval_acc) submit singularity/job_eval_acc.sh ;;
    eval_auxiliary)
        if [[ $# -gt 2 || ( $# -eq 2 && ! "$2" =~ ^auxiliary_[a-zA-Z0-9_.-]+$ ) ]]; then
            echo 'Usage: bash singularity/submit.sh eval_auxiliary [RUN_NAME]' >&2; exit 2
        fi
        runs=("$DATA_ROOT"/runs/auxiliary_*)
        if [[ $# -eq 2 ]]; then runs=("$DATA_ROOT/runs/$2"); fi
        submitted=0
        for run in "${runs[@]}"; do
            if ! compgen -G "$run/checkpoints/*/*.pt" > /dev/null; then
                [[ ! -d "$run" ]] || echo "Skipping $run: no checkpoints found." >&2
                continue
            fi
            RUN_NAME="${run##*/}" RUN_DIR="$run" submit singularity/job_eval_auxiliary.sh
            submitted=$((submitted + 1))
        done
        if [[ $submitted -eq 0 ]]; then
            echo "No auxiliary checkpoints found under $DATA_ROOT/runs." >&2; exit 1
        fi
        ;;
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
    *) echo 'Usage: bash singularity/submit.sh [all|build|prepare|train|eval_acc|auxiliary TYPE WEIGHT|eval_auxiliary [RUN_NAME]]' >&2; exit 2 ;;
esac
