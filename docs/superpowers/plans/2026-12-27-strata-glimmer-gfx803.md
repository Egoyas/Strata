# Stratа-Glimmer on AMD gfx803 (Polaris) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `strata-glimmer` builds and serves Muse-Glimmer 1.5 30B **BF16** correctly on 2x RX 570 (gfx803), wired into Control 0.1.96 and published.

**Architecture:** Standalone HIP build of `engine/src/glimmer` (`STRATA_ENABLE_HIP=ON`, `CMAKE_HIP_ARCHITECTURES=gfx803`), then wave64/GCN fixes inside the existing HIP lane (workgroup sizes, LDS, sub-warp syncwarp, host-pinned fallbacks, non-WMMA/non-RDNA gating), verified by greedy `--serve` smoke tests on the real cards.

**Tech Stack:** C++20 / HIP (ROCm 10.2 core from `ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803`), CMake+Ninja, GGUF BF16 weights, Strata Control 0.1.96 shape package + bash docker wrapper.

**Spec:** `docs/superpowers/specs/2026-12-27-strata-glimmer-gfx803-design.md`

## Global Constraints

- Cards: 2x RX 570 8 GiB, gfx803 (wave64, 64 KiB LDS/CU, no `v_dot4`, no WMMA); assume workgroup <= 256 threads.
- RAM 61 GiB, i3-7100 (4 threads); the user's Qwen4 server on 8080 must be stopped before any GPU test and restored afterwards (preset `Qwen4 UD-Q8_K_XL 128K`).
- Only one GPU workload at a time; temporary servers use port 8091 (user's presets for Glimmer already use 8091).
- Model: `/home/osenadm/models/glimmer/Muse-Glimmer-1.5-30B-BF16.gguf` (55,725,521,120 B). Vision (`--mmproj`) and DFlash-2 (`--draft`) are OFF on gfx803 in v1.
- Build source of truth: worktree `D:\git\Strata-polaris-glimmer`, branch `gfx803-glimmer` (based on `gfx803-nemochonk`).
- Remote build dirs: `/tmp/strata-glimmer` (source), `/src/build-glimmer-hip` (build inside container). Wrapper binary path: `/work/build-glimmer-hip/strata-glimmer`.
- Every command that runs on testgpu must be non-interactive (`ssh -o BatchMode=yes testgpu ...`) and must not touch `/home/osenadm/models/{trunk40-UD-Q8_K_XL.gguf,Qwen4-*,pack-UD-Q8_K_XL}`.

## Review Focus

- A `--serve` prompt that hangs instead of answering (wave64 `__syncwarp` / kernel deadlock): every smoke run is under `timeout`.
- Garbage tokens from a silently-empty kernel (TC paths gated by `__CUDA_ARCH__`): compare two runs and decode output ids with the exported tokenizer.
- Startup crash from pinned-host allocation (`PinnedBuf`, `hipHostRegister`): refuse to start vs fall back to pageable.
- 1024/512-thread launch failing on GCN: must be caught in the first smoke, not in tuning.
- VRAM/RAM overcommit at BF16 hybrid (16 GiB VRAM + ~44 GiB RAM): the run must print its plan and must not OOM the machine.

---

### Task 1: Standalone HIP build skeleton for gfx803

**Files:**
- Create: `Test GPU/experiments/strata-polaris/scripts/build-glimmer-hip-remote.sh` (local `D:\git\local-LLM`)
- Remote: `/tmp/strata-glimmer` (from `git archive` of the worktree), `/src/build-glimmer-hip`

**Interfaces:**
- Produces: build directory `/tmp/strata-glimmer/build-glimmer-hip` inside the image mount, target `strata-glimmer`; script exit codes `CONFIGURE_RC`, `BUILD_RC`.

- [ ] **Step 1:** `git -C D:\git\Strata-polaris-glimmer archive --format=tar.gz -o <local>/glimmer-src.tar.gz HEAD`, scp to testgpu `/tmp/`, extract to `/tmp/strata-glimmer`.
- [ ] **Step 2:** Write the build script:
  `cmake -S /src/engine/src/glimmer -B /src/build-glimmer-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx803 -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_SYCL=OFF -DSTRATA_BUILD_TESTS=OFF`
  then `cmake --build /src/build-glimmer-hip --target strata-glimmer -j8`.
- [ ] **Step 3:** Run it in the image; record `CONFIGURE_RC` and the first 20 compiler errors in the journal.
- [ ] **Step 4:** Iterate compile fixes (expected: HIP-only guard misses, `__CUDA_ARCH__` bodies, `hipMemCreate` availability) until `BUILD_RC=0`.
- [ ] **Step 5:** Verify `/tmp/strata-glimmer/build-glimmer-hip/strata-glimmer --version` prints `strata-glimmer <ver> (muse-glimmer)` inside the image (with `--device` flags).
- [ ] **Step 6:** Commit the build-script changes to the local experiments repo.

### Task 2: gfx803 runtime gating (no WMMA, no vision GPU, no draft)

**Files:**
- Modify: `engine/src/glimmer/hip/glimmer_hip_compat.hpp` (arch macros, host_register softness)
- Modify: `engine/src/glimmer/glimmer_planner.hpp` (`classify_hip_arch`, vision/CPU decision, dflash off)
- Modify: `engine/src/glimmer/hip/glimmer_hip_engine.cu` (`has_wmma`, `PinnedBuf::alloc`, draft gating, TC kernel routing)

**Interfaces:**
- Produces: `GLIMMER_HIP_IS_GFX803` macro; `has_wmma=false` for gfx803; `PinnedBuf::alloc` returns pageable on failure instead of throwing; Q4_1/NVFP4 prefill routed to `k_gqa_flash_prefill_qad`.

- [ ] **Step 1:** Add an explicit gfx803 marker in `glimmer_hip_compat.hpp` next to `GLIMMER_HIP_IS_GFX12/11/103`.
- [ ] **Step 2:** In `glimmer_planner.hpp` `classify_hip_arch` add `gfx803 -> Unknown` behaviour with `prefers_selective_cpu_split=true`, vision CPU, dflash off (mirror the existing Unknown branch).
- [ ] **Step 3:** Make `PinnedBuf::alloc` and the embedding `hipHostRegister(Mapped|ReadOnly)` path fall back to pageable buffers on error (log once).
- [ ] **Step 4:** Rebuild; run `--info` on the BF16 GGUF (no GPU) and check it prints the tensor table and vocab size.
- [ ] **Step 5:** Commit.

### Task 3: Workgroup <=256 threads and LDS <=32 KiB in the decode path

**Files:**
- Modify: `engine/src/glimmer/hip/glimmer_hip_kernels.cuh`

**Interfaces:**
- Produces: `k_rmsnorm_q8_1_vec4<256,8>`, `k_residual_rmsnorm_q8_1_vec4<256,8>`, `k_gather_embed_unit_rmsnorm_f32` launched with 256 threads, `s_u`/`s_x` sized to `H=6656`.

- [ ] **Step 1:** Change the two 1024-thread launches to `<256,8>` (and the `kWarps` reduction loops to match).
- [ ] **Step 2:** Downsize the 8192-element LDS arrays to 6656 (H) in `k_rmsnorm_q8_1`, `k_residual_rmsnorm_q8_1`, `k_gather_embed_unit_rmsnorm_f32`.
- [ ] **Step 3:** Replace `__syncwarp()` inside `if (warp == 0)` branches with `__syncthreads()` in the RMSNorm/gather kernels.
- [ ] **Step 4:** Rebuild and run the Task 4 smoke; expect no launch-configuration errors.
- [ ] **Step 5:** Commit.

### Task 4: First greedy GPU run on BF16 (1 card, bounded memory)

**Files:**
- Create: `Test GPU/experiments/strata-polaris/scripts/smoke-glimmer-remote.sh`

**Interfaces:**
- Produces: a script that stops the user's server, runs `strata-glimmer --serve --model <BF16> --ids <ids> --max-tokens 8 --gpus 1 --ctx 2048` under `timeout`, restores the Qwen preset; prints `DONE` with token ids.

- [ ] **Step 1:** Write the script with a `trap` that always restores the `Qwen4 UD-Q8_K_XL 128K` preset.
- [ ] **Step 2:** Run it; expected: `READY ... stop`, `T <id>` lines, `DONE`, exit 0.
- [ ] **Step 3:** Run twice; token ids must be identical (determinism).
- [ ] **Step 4:** Decode the ids with `strata-glimmer --export-tokenizer` output and check the text is coherent.
- [ ] **Step 5:** Commit the script.

### Task 5: Two GPUs + CPU-FFN hybrid (the BF16 production path)

**Files:**
- Modify: Task 4 script (add a `2gpu` mode) or a second script.

**Interfaces:**
- Produces: `--gpus 2 --parallel 1` run with the engine planner deciding CPU-FFN groups; measured prompt/decode tokens/s recorded.

- [ ] **Step 1:** Run with `--gpus 2 --parallel 1 --ctx 8192` and `--ram-gib`/`--vram-gib` bounds; expect the plan printout (`cpu_ffn_groups`, split layer).
- [ ] **Step 2:** Confirm no OOM, no hang (timeout), coherent text.
- [ ] **Step 3:** Record speeds (prefill and decode) in the journal.
- [ ] **Step 4:** Commit.

### Task 6: Control shape package and launch preset

**Files:**
- Create: `Test GPU/experiments/strata-polaris/scripts/strata-glimmer-wrapper.sh`
- Create: `Test GPU/experiments/strata-polaris/scripts/install-glimmer-shape-remote.sh`
- Create: `Test GPU/experiments/strata-polaris/scripts/test-glimmer-preset-remote.sh`

**Interfaces:**
- Produces: `~/.local/share/strata/components/shapes/glimmer/engine/0.1.96-linux-x86_64-hip/{engine-component.json,strata-glimmer}`; wrapper whitelists `STRATA_*|HIP_*|ROCM_*|AMD_*|HSA_*|GLIMMER_*` and execs `/work/build-glimmer-hip/strata-glimmer`; run config `strata-glimmer-bf16.json` with `--ctx 8192 --parallel 1 --gpus 2 --vision off`, `reasoning_effort` `max`, no `--draft`.

- [ ] **Step 1:** Install the shape package + wrapper and `engine-component.json` with real sha256/bytes.
- [ ] **Step 2:** Create the run config (arch `muse-glimmer`, exe `component:strata-glimmer`, tokenizer dir from `--export-tokenizer`, port 8091, no draft/mmproj).
- [ ] **Step 3:** `strata launch --preset <name> --no-tui --yes`, then `curl /health` and `POST /v1/chat/completions` (8 tokens), verify coherent `reasoning_content`.
- [ ] **Step 4:** `strata launch --stop --preset <name>`; restore Qwen preset; commit.

### Task 7: Publish documentation and patch series

**Files:**
- Modify: `docs/AMD_GFX803.md`
- Create: `docs/gfx803/patches/*` (regenerated for `v0.2.44..gfx803-glimmer`)

- [ ] **Step 1:** Add a "Muse-Glimmer 1.5 30B" section: build command, BF16 requirement (15.1 GiB VRAM + 40.5 GiB RAM), measured speeds, limits (vision/draft off, workgroup <=256).
- [ ] **Step 2:** Regenerate the patch series and verify `cat docs/gfx803/patches/*.patch | git apply --check -` against clean `v0.2.44`.
- [ ] **Step 3:** Commit, push branch `gfx803-glimmer` and its tag to `mine`; update the journal.
