#!/usr/bin/env bash
# Prepare the Qwen4-35B-A3B UD-Q4_K_M model for the gfx803 port:
# trunk40 GGUF, bf16-compatible pack, expert profile.
# See docs/AMD_GFX803.md ("Prepare the model").
#
# Environment:
#   MODELS_DIR  directory with the two GGUF shards (required); artifacts are written next to them
#   STRATA_SRC  source checkout with terminal/tools (default: the repo this script lives in)
#   IMAGE       Docker image (default: ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803)
#
# Shard names expected in MODELS_DIR:
#   Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
#   Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRATA_SRC="${STRATA_SRC:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
IMAGE="${IMAGE:-ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803}"

SHARD1="Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SHARD2="Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
TRUNK="trunk40-UD-Q4_K_M.gguf"
PACK="pack-UD-Q4_K_M"
PROFILE="expert-profile-40x256.bin"

err() { echo "prepare-qwen4-gguf: $1" >&2; }

if [ -z "${MODELS_DIR:-}" ]; then
    err "MODELS_DIR is required (directory holding the two $SHARD1-style shards)"
    exit 2
fi
if [ ! -f "$MODELS_DIR/$SHARD1" ] || [ ! -f "$MODELS_DIR/$SHARD2" ]; then
    err "MODELS_DIR must contain $SHARD1 and $SHARD2 (got: $MODELS_DIR)"
    exit 2
fi
if [ ! -f "$STRATA_SRC/terminal/tools/qwen4_split_gguf.py" ]; then
    err "STRATA_SRC does not look like a Strata checkout: $STRATA_SRC (set STRATA_SRC to the repo root)"
    exit 2
fi

# The tools run inside the image; skip artifacts that already exist.
docker run --rm \
    -v "$STRATA_SRC:/src" \
    -v "$MODELS_DIR:/models" \
    -w /src \
    "$IMAGE" \
    bash -ec '
        set -o pipefail
        if [ ! -f "/models/'"$TRUNK"'" ]; then
            echo "== split -> /models/'"$TRUNK"'"
            python terminal/tools/qwen4_split_gguf.py \
                --gguf "/models/'"$SHARD1"'" \
                --out "/models/'"$TRUNK"'"
        else
            echo "skip: /models/'"$TRUNK"' already exists"
        fi
        if [ ! -f "/models/'"$PACK"'/tokenizer" ]; then
            echo "== pack -> /models/'"$PACK"'"
            python terminal/tools/iq_pack.py \
                --gguf "/models/'"$TRUNK"'" \
                --out "/models/'"$PACK"'" \
                --compat-bf16
        else
            echo "skip: /models/'"$PACK"' already exists"
        fi
        if [ ! -f "/models/'"$PROFILE"'" ]; then
            echo "== expert profile -> /models/'"$PROFILE"'"
            python terminal/tools/make_profile.py \
                --no-base --n-layer 40 --n-expert 256 \
                --out "/models/'"$PROFILE"'"
        else
            echo "skip: /models/'"$PROFILE"' already exists"
        fi
    '
