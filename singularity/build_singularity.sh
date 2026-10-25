#!/bin/bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/config.sh"
PROJECT_DIR="$(cd -- "$script_dir/.." && pwd)"
cd "$PROJECT_DIR"

command -v singularity >/dev/null || { echo 'singularity is required' >&2; exit 1; }
[[ ! -e "$CONTAINER_IMAGE" ]] || {
    echo "Image already exists: $CONTAINER_IMAGE. Choose a new CONTAINER_IMAGE to rebuild." >&2
    exit 1
}
build_parent="${BUILD_WORKDIR:-${SCRATCHDIR:-${TMPDIR:-${PROJECT_DIR}/singularity/build}}}"
mkdir -p "$build_parent" "$(dirname -- "$CONTAINER_IMAGE")"
work_dir="$(mktemp -d "${build_parent}/zpja-build.XXXXXX")"
staged_image="${CONTAINER_IMAGE}.tmp.$$"
cleanup() {
    [[ ! -e "$staged_image" ]] || rm -f -- "$staged_image"
    # work_dir is the exact unique directory allocated by mktemp above.
    rm -rf -- "$work_dir"
}
trap cleanup EXIT
export SINGULARITY_TMPDIR="$work_dir/tmp"
export SINGULARITY_CACHEDIR="$work_dir/cache"
mkdir -p "$SINGULARITY_TMPDIR" "$SINGULARITY_CACHEDIR"

case "${BUILD_MODE:-fakeroot}" in
    fakeroot) singularity build --fakeroot "$work_dir/zpja.sif" singularity/zpja_container.def ;;
    sudo) sudo -E singularity build "$work_dir/zpja.sif" singularity/zpja_container.def ;;
    *) echo 'BUILD_MODE must be fakeroot or sudo' >&2; exit 1 ;;
esac
singularity inspect "$work_dir/zpja.sif" >/dev/null
cp -- "$work_dir/zpja.sif" "$staged_image"
mv -- "$staged_image" "$CONTAINER_IMAGE"
echo "Container ready: $CONTAINER_IMAGE"
