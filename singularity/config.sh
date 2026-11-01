#!/bin/bash
# Override these variables before submission or through qsub -v.
ZPJA_HOME="${ZPJA_HOME:-/storage/plzen1/home/xkiszk00}"
PROJECT_DIR="${PROJECT_DIR:-${ZPJA_HOME}/repos/zpja}"
DATA_ROOT="${DATA_ROOT:-${ZPJA_HOME}/data/zpja}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-${ZPJA_HOME}/containers/zpja_container_gpu.sif}"
CONFIG_FILE="${CONFIG_FILE:-configs/baseline.json}"
EVAL_ACC_CONFIG_FILE="${EVAL_ACC_CONFIG_FILE:-configs/eval_acc.json}"
RUN_NAME="${RUN_NAME:-baseline}"
PREPARED_DIR="${PREPARED_DIR:-${DATA_ROOT}/prepared/tinystories_75m}"
RUN_DIR="${RUN_DIR:-${DATA_ROOT}/runs/${RUN_NAME}}"
LOG_ROOT="${LOG_ROOT:-${DATA_ROOT}/job_logs}"
MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-27000}" # 7.5 hours; PBS limit is 8h.
THREADS="${THREADS:-2}"
export PROJECT_DIR DATA_ROOT CONTAINER_IMAGE CONFIG_FILE RUN_NAME PREPARED_DIR
export RUN_DIR LOG_ROOT MAX_RUNTIME_SECONDS THREADS EVAL_ACC_CONFIG_FILE
