#!/usr/bin/env bash
# Run the parity test suite of the gfx803 build inside the ROCm image.
# See docs/AMD_GFX803.md ("What works").
#
# Environment:
#   STRATA_SRC  source checkout with the build directory (default: the repo this script lives in)
#   IMAGE       Docker image (default: ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803)
#   BUILD_DIR   build directory inside STRATA_SRC (default: build-gfx803)
#
# Q4S tests (q4s_parity, q4s_layout_cpu_test) exist only when the build has Q4S;
# if nothing matches, the script reports "skipped" and exits 0.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRATA_SRC="${STRATA_SRC:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
IMAGE="${IMAGE:-ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803}"
BUILD_DIR="${BUILD_DIR:-build-gfx803}"

if [ ! -f "$STRATA_SRC/engine/CMakeLists.txt" ]; then
    echo "parity-smoke: STRATA_SRC does not look like a Strata checkout: $STRATA_SRC (set STRATA_SRC to the repo root)" >&2
    exit 2
fi

exec docker run --rm \
    --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --ulimit memlock=-1 \
    -v "$STRATA_SRC:/src" \
    -w "/src/$BUILD_DIR" \
    "$IMAGE" \
    bash -ec '
        for t in mmvq_multi_parity gdn_parity gr_parity q4s_parity q4s_layout_cpu_test; do
            if cmake --build /src/'"$BUILD_DIR"' --target help 2>/dev/null | grep -qw "$t"; then
                cmake --build /src/'"$BUILD_DIR"' --target "$t" -j'"${JOBS:-2}"' || exit 1
            else
                echo "parity-smoke: target $t not in this build - skipped"
            fi
        done
        out=$(ctest -R "mmvq_multi_parity|gdn_parity|gr_parity|q4s_parity|q4s_layout_cpu_test" --output-on-failure 2>&1) || {
            echo "$out"
            exit 1
        }
        echo "$out"
        if echo "$out" | grep -q "No tests were found"; then
            echo "parity-smoke: no matching parity tests in this build - skipped"
            exit 0
        fi
    '
