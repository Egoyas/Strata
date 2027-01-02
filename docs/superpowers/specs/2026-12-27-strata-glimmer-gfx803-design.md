# gfx803 (AMD Polaris) port of Strata's Muse-Glimmer 1.5 30B engine

Date: 2026-12-27. Status: design, awaiting approval.

## Intent and why

Extend the existing gfx803 community port (Qwen4 `strata` + NemoChonk `strata-nemochonk`, both running on 2x RX 570
8 GB) to the third optional family of upstream Strata: **Muse-Glimmer 1.5 30B**, engine `strata-glimmer`.
Upstream ships a CUDA engine plus Metal, SYCL and **HIP** lanes; the parent CMake refuses the HIP/GFX906 build
(`STRATA_BUILD_GLIMMER requires native NVIDIA CUDA`), and the standalone HIP lane targets RDNA (wave32)
architectures only. The user wants the biggest quant (BF16, 51.90 GiB weights) for maximum quality, and wants a
full port rather than a stopgap through llama.cpp.

Why it is worth doing: Glimmer is 30B dense, so unlike the 95B NemoChonk it **can** be served mostly from the
two 8 GiB cards (16 GiB VRAM) with the rest in 61 GiB RAM, and it brings DFlash-2 drafting + Vision upstream,
which makes it a good third family for the community port.

## Goals

1. `strata-glimmer` builds as a **standalone HIP** binary for `gfx803` in the pinned image
   (`ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803`, ROCm 10.2 core).
2. It loads **Muse-Glimmer-1.5-30B-BF16.gguf** (55,725,521,120 B) and produces **correct greed** text through its own
   `--serve` line protocol (token ids in, token ids out), like NemoChonk's ncx runtime.
3. The plain decode path (no vision, no drafting) is correct on wave64: no wrong tokens, no hangs, no segfaults.
4. Control 0.1.96 launches it through the same manual shape-package mechanism we use for NemoChonk
   (`shapes/glimmer/engine/<ver>-linux-x86_64-hip` + wrapper that execs the local binary in the image).
5. Documented, patch-series published on branch `gfx803-glimmer` of the fork `Egoyas/Strata`.

## Non-goals (v1)

- **Vision (mmproj)** and **DFlash-2 drafting** on gfx803: explicitly disabled at runtime; porting them is a
  separate project.
- Multi-GPU peer/layer split beyond what the engine already does on HIP (no peer transfer work).
- 128K+ context tuning, speed tuning, golden/parity harnesses beyond smoke tests.
- Any upstream PR.

## Constraints and facts

- Hardware: 2x RX 570 8 GiB (gfx803, wave64, 64 KiB LDS, no v_dot4, no WMMA), 61 GiB RAM, i3-7100, Linux.
- Upstream HIP lane is ~840 KB of source in `engine/src/glimmer/hip/`, written for **wave32** RDNA2/3/3.5/4:
  `GLIMMER_HIP_IS_GFX12/11/103` select WMMA / fdot2 paths; gfx803 falls into the generic branches, and
  `hip_dev::dp4a` already has a software fallback there.
- Model: BF16 51.90 GiB weights + companions downloaded to `~/models/glimmer` (disk free ~70 GB; tight but fits).
  BF16 forces a hybrid plan: ~16 GiB VRAM across both cards + the rest in RAM, so decode speed will be low.
- Existing port machinery to reuse: `hip_compat/cuda_runtime.h` fixes (host_register no-op on gfx803, mapping of
  `cudaPointerAttributes`), wave64 ballot/any/all fixes in `hip_compat/intrinsics.hpp`, the wrapper + shape-package
  pattern, the test scripts in `local-LLM/Test GPU/experiments/strata-polaris/scripts`.

## Approaches considered

1. **Full wave64 port of the HIP lane (chosen by the user).** Fix lane/warp assumptions, thread counts, WMMA/fdot2
   paths, host-memory handling, then iterate on real tokens. Weeks of work, full result.
2. **Spike only** (build + `--info` + one greedy prompt, stop there). Cheap, tells the price, no usable engine.
3. **llama.cpp stopgap** (works today on gfx803). Rejected by the user: they want Strata's engine.

Model: **Muse-Glimmer-1.5-30B-BF16.gguf** (55,725,521,120 B, 51.90 GiB) — the biggest quant, chosen by the user.

## Facts from the two audits (2026-12-27)

- Standalone HIP build works without CUDA: `cmake -S engine/src/glimmer -B build-glimmer-hip -G Ninja
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx803 -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF
  -DSTRATA_ENABLE_SYCL=OFF -DSTRATA_BUILD_TESTS=OFF`, target `strata-glimmer`. No CUDA-only headers in the HIP lane;
  WMMA/hipBLASLt are compiled out by arch macros on gfx803 (`GLIMMER_HIP_HAS_WMMA=0`, `GLIMMER_HIP_IS_RDNA_W32=0`).
- 160 `__global__` kernels; 106 use logical 32-lane indexing, 53 use `__shfl*` (all pinned to `width=32` in
  `glimmer_hip_compat.hpp:607-634`), so most are logical sub-warps. Hard wave32 spots: `__ballot_sync` truncation
  (6 kernels, DFlash/top-k only), `__syncwarp()` in 29 places (RMSNorm/gather paths), 32-thread launches (`k_argmax_s2`).
- Plain greedy decode (no vision/dflash) runs: `k_gather_embed_unit_rmsnorm_f32` (512 thr, 32 KiB LDS),
  `k_rmsnorm_q8_1_vec4<1024,2>` + `k_residual_rmsnorm_q8_1_vec4<1024,2>` (1024 thr), the quant GEMV family
  (`k_glimmer_gemv_q8_1` / `ksplit` / triple / `ffn_swiglu`), split-KV attention (`k_gqa_attention_*_split_s1` +
  `k_gqa_split_reduce`), `k_qk_norm_rope_kv*`, `k_attn_gate_quant_q8_1_vec4`, LM head GEMV, `k_logits_epilogue_argmax_s1`
  + `k_argmax_s2`.
- Fit on this box (Control 0.1.96 `glimmer_fit`): BF16 -> 15.1 GiB VRAM + 40.5 GiB RAM, `hybrid_cpu_ffn`, feasible;
  2 GPUs are used (`--gpus 2`, `--parallel 1`), inter-card staging goes through pinned host memory (no P2P).
- Control wiring matches the NemoChonk pattern: shape `glimmer`, component `strata-glimmer`, arch `muse-glimmer`,
  package dir `components/shapes/glimmer/engine/<ver>-linux-x86_64-hip`, `engine-component.json` with
  `archs:["gfx803"]`, entrypoint basename `strata-glimmer`, `--version` prints `strata-glimmer <ver> (muse-glimmer)`.
  The wrapper must whitelist `GLIMMER_*` env vars.

## Port plan (from the HIP audit, ordered)

1. Mark gfx803 explicitly non-WMMA/non-RDNA: `has_wmma=false`, vision -> CPU, DFlash/draft -> off
   (`glimmer_planner.hpp:253-263,433-457`, `glimmer_hip_engine.cu:1432,5302-5305`).
2. Cut workgroup sizes to <=256: `k_rmsnorm_q8_1_vec4<1024,2>`, `k_residual_rmsnorm_q8_1_vec4<1024,2>`,
   `k_gather_embed_unit_rmsnorm_f32`, the 512-thread fallbacks (`<256,8>` or host-dequant fallback).
3. LDS: `s_u[8192]/s_x[8192]` (32.8 KiB) -> size to H=6656 or tile, so two blocks fit a 64 KiB CU.
4. Remove `__syncwarp()` inside 32-lane branches in RMSNorm/gather (use `__syncthreads()` or drop it).
5. Make host-pinned paths soft: `PinnedBuf::alloc` and the embedding `hipHostRegister(Mapped|ReadOnly)` must fall
   back to pageable instead of throwing (ROCm 10.2 on gfx803 segfaults on copies into registered memory - already
   proven for nemochonk, fix lives in `hip_compat/cuda_runtime.h` and must be mirrored here).
6. Guard `nc_elastic_hip.hpp` VMM API usage; static KV fallback when unavailable.
7. Verify `__builtin_amdgcn_perm` (`v_perm_b32`) on gfx803 for the IQ/NVFP4 unpack paths; replace with SWAR if it
   miscompiles.
8. Explicitly route Q4_1/NVFP4 prefill to `k_gqa_flash_prefill_qad` and never call the `__CUDA_ARCH__`-gated TC kernels.
9. Later (not needed for the minimal path): ballot-based top-k/DFlash kernels, software-`dp4a` performance work.

## How it will be built

1. Worktree `gfx803-glimmer` off `gfx803-nemochonk`; standalone HIP configure+build in the pinned image.
2. `--version`, `--info` on the BF16 GGUF (no GPU work needed for `--info`).
3. Greedy `--serve` smoke on 1 GPU with `--ram-gib`/`--vram-gib` bounds, then 2 GPUs, then the tuned preset.
4. Correctness checks: repeat runs give identical token ids; dump a prompt's tokens and decode them with the
   tokenizer exported by `--export-tokenizer`; watch for hangs (timeouts) and segfaults.
5. Control wiring: shape package + wrapper + run config + preset; verify through `strata launch`.
6. Publish: docs section in `docs/AMD_GFX803.md`, patch series, journal, push to `mine`.

## What is left to the builder

Exact per-kernel edits (the audit gave file:line targets), how much of the RMSNorm rewrite is needed for correctness
vs. performance, and whether BF16 hybrid decode is usable at all on this box (speed may be 1-3 tok/s).

