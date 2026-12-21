#!/usr/bin/env bash
# Build the gfx803 engine inside the community ROCm Docker image.
# See docs/AMD_GFX803.md ("Build") for what the flags mean.
#
# Environment:
#   STRATA_SRC  source checkout to build (default: the repo this script lives in)
#   IMAGE       Docker image (default: ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803)
#   BUILD_DIR   build directory name, created inside STRATA_SRC (default: build-gfx803)
#   JOBS        parallel build jobs (default: 2)
# MODELS_DIR is not needed here.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRATA_SRC="${STRATA_SRC:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
IMAGE="${IMAGE:-ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803}"
BUILD_DIR="${BUILD_DIR:-build-gfx803}"
JOBS="${JOBS:-2}"

if [ ! -f "$STRATA_SRC/engine/CMakeLists.txt" ]; then
    echo "build-in-image: STRATA_SRC does not look like a Strata checkout: $STRATA_SRC (set STRATA_SRC to the repo root)" >&2
    exit 2
fi

mkdir -p "$STRATA_SRC/$BUILD_DIR"

# The container does not touch the GPU, so no device flags are needed here.
exec docker run --rm \
    -v "$STRATA_SRC:/src" \
    -w /src \
    "$IMAGE" \
    bash -ec "
        command -v cmake >/dev/null 2>&1 || python3 -m pip install -q cmake
        # The pinned image may lack cmake; this pip install needs network access on the first build.
        cmake -S /src/engine -B /src/$BUILD_DIR -G Ninja -DCMAKE_BUILD_TYPE=Release \
            -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx803 -DGPU_TARGETS=gfx803 \
            -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON \
            -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON \
            -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_HY4=OFF \
            -DSTRATA_BUILD_LING32=OFF -DSTRATA_BUILD_SPLIT=OFF
        cmake --build /src/$BUILD_DIR --target strata strata-device -j$JOBS
    "
