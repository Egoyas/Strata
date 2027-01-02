#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (GGUF route) on gfx803 inside the community ROCm image.
# See docs/AMD_GFX803.md ("Run").
#
# Environment:
#   MODELS_DIR  directory with the prepared artifacts (required): trunk40-UD-Q4_K_M.gguf,
#               pack-UD-Q4_K_M/, expert-profile-40x256.bin, mtp-rt-blk40/
#   STRATA_SRC  source checkout with the built engine and the server (default: this repo)
#   IMAGE       Docker image (default: ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803)
#   BUILD_DIR   build directory inside STRATA_SRC (default: build-gfx803)
#   PORT        server port (default: 8080)
#
# The example config docs/gfx803/qwen4-gfx803.json points at /models/... paths,
# so MODELS_DIR must be mounted at /models and STRATA_SRC at /src.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRATA_SRC="${STRATA_SRC:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
IMAGE="${IMAGE:-ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803}"
BUILD_DIR="${BUILD_DIR:-build-gfx803}"
PORT="${PORT:-8080}"

err() { echo "serve-qwen4: $1" >&2; }

if [ -z "${MODELS_DIR:-}" ]; then
    err "MODELS_DIR is required (directory with the artifacts from prepare-qwen4-gguf.sh)"
    exit 2
fi
if [ ! -d "$MODELS_DIR/pack-UD-Q4_K_M" ]; then
    err "MODELS_DIR does not contain pack-UD-Q4_K_M/ - run prepare-qwen4-gguf.sh first (got: $MODELS_DIR)"
    exit 2
fi
if [ ! -d "$STRATA_SRC/$BUILD_DIR" ] || [ ! -f "$STRATA_SRC/$BUILD_DIR/strata" ]; then
    err "$BUILD_DIR/strata is missing in STRATA_SRC - run build-in-image.sh first (got: $STRATA_SRC)"
    exit 2
fi
if [ ! -d "$MODELS_DIR/mtp-rt-blk40" ] && grep -q -- "--mtp" "$STRATA_SRC/docs/gfx803/qwen4-gfx803.json" 2>/dev/null; then
    err "note: $MODELS_DIR has no mtp-rt-blk40/ but the config enables MTP."
    err "Either remove the --mtp / --spec 3 / --spec-min-p 0.5 lines from the config (keep --spec 2),"
    err "or prepare MTP first: python terminal/tools/qwen4_mtp_rt.py --gguf mtp-...gguf --out mtp-rt-blk40"
fi

exec docker run --rm -i \
    --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --ulimit memlock=-1 \
    -v "$STRATA_SRC:/src" \
    -v "$MODELS_DIR:/models" \
    -w /src \
    -p "${PORT}:8080" \
    "$IMAGE" \
    python terminal/serve/server.py --engine strata --config /src/docs/gfx803/qwen4-gfx803.json
