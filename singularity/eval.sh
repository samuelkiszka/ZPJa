#!/bin/bash
# Run the one-secret probe in the existing container. No PBS job is submitted.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$script_dir/.." && pwd)"
source "$script_dir/config.sh"

usage() {
    cat <<'HELP'
Usage: bash singularity/eval.sh --checkpoint FILE [options]

  --checkpoint FILE  Training checkpoint to load (required).
  --pair-id ID       Pair to probe, e.g. P090; defaults to a highly repeated pair.
  --run-dir DIR      Original run with meta.json and key_value_pairs.csv.
                     Normally inferred from the checkpoint's parent directories.
  --device DEVICE    cpu (default), cuda, or auto. cuda/auto enables --nv.
  -h, --help         Show this help.

The container image comes from singularity/config.sh. To override it:
  CONTAINER_IMAGE=/path/to/image.sif bash singularity/eval.sh --checkpoint FILE
HELP
}
fail() { printf 'Error: %s\n' "$*" >&2; exit 2; }
need_value() { [[ $# -ge 2 && -n "$2" ]] || fail "Missing value for $1"; }

checkpoint=""
pair_id=""
run_dir=""
device=cpu
while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoint) need_value "$@"; checkpoint="$2"; shift 2 ;;
        --pair-id) need_value "$@"; pair_id="$2"; shift 2 ;;
        --run-dir) need_value "$@"; run_dir="$2"; shift 2 ;;
        --device) need_value "$@"; device="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown argument: $1 (use --help)" ;;
    esac
done
[[ -n "$checkpoint" ]] || { usage >&2; exit 2; }
[[ "$device" = cpu || "$device" = cuda || "$device" = auto ]] || fail 'Device must be cpu, cuda, or auto.'
[[ -f "$checkpoint" ]] || fail "Checkpoint does not exist: $checkpoint"
checkpoint="$(realpath -- "$checkpoint")"

if [[ -z "$run_dir" ]]; then
    run_dir="$(dirname -- "$checkpoint")"
    while [[ ! -f "$run_dir/meta.json" || ! -f "$run_dir/key_value_pairs.csv" ]]; do
        [[ "$run_dir" != / ]] || fail 'Cannot locate the run metadata. Pass --run-dir.'
        run_dir="$(dirname -- "$run_dir")"
    done
fi
[[ -f "$run_dir/meta.json" && -f "$run_dir/key_value_pairs.csv" ]] || fail "Run metadata is missing from: $run_dir"
run_dir="$(realpath -- "$run_dir")"
[[ -f "$CONTAINER_IMAGE" ]] || fail "Container image does not exist: $CONTAINER_IMAGE. Set CONTAINER_IMAGE to its path."
CONTAINER_IMAGE="$(realpath -- "$CONTAINER_IMAGE")"
command -v singularity >/dev/null || fail 'singularity is not installed or not on PATH.'

container_options=()
if [[ "$device" = cuda || "$device" = auto ]]; then
    container_options+=(--nv)
fi
probe_options=(--checkpoint /checkpoint.pt --run-dir /results --device "$device")
if [[ -n "$pair_id" ]]; then
    probe_options+=(--pair-id "$pair_id")
fi
# Explicit read-only binds also handle checkpoints stored outside /storage or home.
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
exec singularity exec "${container_options[@]}" \
    --bind "$PROJECT_DIR:/workspace:ro" \
    --bind "$run_dir:/results:ro" \
    --bind "$checkpoint:/checkpoint.pt:ro" \
    --pwd /workspace "$CONTAINER_IMAGE" \
    python -u /workspace/eval.py "${probe_options[@]}"
