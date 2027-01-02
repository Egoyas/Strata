# gfx803 (Polaris: RX 470/480/570/580/590): wave64 port, built from source

This is a **community port**, not part of upstream Strata. It was built and measured on one machine:
2x AMD RX 570 8 GB (a single card is experimental, see Limits), 61 GB RAM, Intel i3-7100, Linux. The engine is 0.2.49 (the port is rebased onto it; build and parity were re-run on it). Upstream maintainers do
not test gfx803; upstream's HIP backend refuses the card (`gfx803` is not in its architecture list,
and the runtime rejects wave64). This branch carries the changes that make the wave64 gfx906 path
compile and run on gfx803. RX 580 and the other Polaris cards share the architecture; only the RX 570 was run.

If you have a supported RDNA card, use [AMD_HIP.md](AMD_HIP.md) instead. Polaris has no
dot4/WMMA/packed-FP16 hardware, so expect modest speeds (see [Measurements](#measurements-2x-rx-570-61-gb-ram)).

## Requirements

- 2×8 GiB AMD Polaris (RX 470/480/570/580/590); a single card is experimental — see [Limits](#limits).
- Linux with Docker and a ROCm image carrying gfx803 libraries (the host ROCm has none).
- RAM ≥ 48 GiB (61 GiB in the tested machine).
- Disk ~70 GB: model shards + prepared pack + build.
- 4+ CPU threads.

## What works

| Model | Route | Notes |
| --- | --- | --- |
| Qwen4-35B-A3B UD-Q4_K_M | GGUF trunk40 + pack + PLE shard2, 2 GPUs + MTP | The tested route. Context up to 128K (131,072) measured. |
| Qwen4-35B-A3B, `.strata` Compact v3 | Q4S on the main route, 128K | Parity 4/4 at 0 ULP (`q4s_parity`, `q4s_layout_cpu_test`). Decode is slower than GGUF; prefill is faster. |
| Muse-Glimmer 1.5 30B (Q8_0) | `strata-glimmer` standalone HIP lane, 2 GPUs + CPU FFN | Unmodified upstream HIP lane runs on gfx803. Needs both cards; 27.58 GiB Q8_0 weights with 12.0 GiB of FFN in RAM. Decode 0.9 tok/s. BF16 also runs (0.27 tok/s). Details below. |

Everything below uses Qwen4-35B-A3B on that machine unless a section says otherwise.

## Build

The build ran inside the community Docker image
`ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803` (ROCm 10.2 with gfx803 ROCm
libraries; current AMD ROCm releases ship no gfx803). Run the container with
`--device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --ulimit memlock=-1`.
Build inside the image, not on the host — the host has no gfx803 ROCm libraries.

```sh
cmake -S engine -B build-gfx803 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx803 -DGPU_TARGETS=gfx803 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_HY4=OFF \
  -DSTRATA_BUILD_LING32=OFF -DSTRATA_BUILD_SPLIT=OFF
cmake --build build-gfx803 --target strata strata-device -j2
```

The parity suite needs its test binaries: `cmake --build build-gfx803 --target mmvq_multi_parity gdn_parity gr_parity q4s_parity q4s_layout_cpu_test -j2`, or run `docs/gfx803/scripts/parity-smoke.sh`, which builds the parity targets it runs.

```
STRATA_SRC=$PWD MODELS_DIR=$PWD/models bash docs/gfx803/scripts/build-in-image.sh
```

Clone the `gfx803-0249` branch and build from it; the tag `gfx803-port-0249` only marks the code-only state
that the patch series below is generated from. Helper scripts live in
[docs/gfx803/scripts](gfx803/scripts) and a ready server config in [docs/gfx803/qwen4-gfx803.json](gfx803/qwen4-gfx803.json).
The thirteen code commits are also published as a patch series under
[docs/gfx803/patches](gfx803/patches); apply them as a whole series with
`git am --keep-cr docs/gfx803/patches/*.patch` - do not apply single files, later patches depend on the
earlier ones. `--keep-cr` matters: the series carries a CRLF block (`engine/CMakeLists.txt`), and without it
mailinfo strips the CRs and the affected patch no longer applies.

## Prepare the model (GGUF, primary)

Use **unsloth/Qwen4-35B-A3B-MTP-GGUF** UD-Q4_K_M (2 shards; shard 2 carries the PLE table):

```sh
python terminal/tools/qwen4_split_gguf.py --gguf ...-00001-of-00002.gguf --out trunk40.gguf
python terminal/tools/iq_pack.py --gguf trunk40.gguf --out pack --compat-bf16
```

The MTP runtime is optional but recommended. Build it in two steps: download
`mtp-Qwen4-35B-A3B-Q8_0.gguf` from unsloth/Qwen4-35B-A3B-MTP-GGUF, then

```sh
python terminal/tools/qwen4_mtp_rt.py --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf --out /models/mtp-rt-blk40
```

If you skip MTP, remove `--mtp`, `--spec 3` and `--spec-min-p 0.5` from the config's args and keep
`--spec 2`.

This was prepared once on the test machine and took about 10 minutes. A `.strata` Compact v3 pack is
the alternative route (see the table above); the model's license is the one on its Hugging Face model card.

## Run

```sh
terminal/serve/server.py --engine strata --config qwen4-gfx803.json
```

An example config is in [docs/gfx803/qwen4-gfx803.json](gfx803/qwen4-gfx803.json). The engine args it wraps:

```sh
--pack ... --native ... --native-dense-gguf ... --ple-gguf ... --expert-profile ... \
--expert-cache auto --prefill 512 --max-context 131072 --kv int8 --vram-reserve-mib 512 \
--pool-workers 1 --resident-budget-gib 16 --layer-split auto \
--mtp <rt> --spec 3 --spec-min-p 0.5
```

Do **not** pass `--pipeline-windows` at 128K (see [Limits](#limits)). Scripts that wrap the Docker
image are in [docs/gfx803/scripts](gfx803/scripts).

## Measurements (2x RX 570, 61 GB RAM)

Baseline: llama.cpp Vulkan on the same machine, same model — decode ~17 tok/s, prefill 55-57 tok/s.

Strata, context 4K, 2 GPUs + MTP, `--pipeline-windows 2` + `STRATA_GR_SPLIT=1`: list 31 tok/s,
prose 17.2-17.4 tok/s, short answers 23 tok/s, prefill 68-138 tok/s (prompt-length dependent).

128K context (`--max-context 131072`, no `--pipeline-windows`):

| Test | Result |
| --- | --- |
| 34,549-token prompt | read in 250.7 s = **137.8 tok/s** prefill |
| 510 tokens generated | 17.1 s = **29.9 tok/s** |
| Needle at 84,053 tokens | correct answer, prefill **132.6 tok/s** (633.8 s) |

Soak, 30 minutes / 411 real chat requests: 0 errors, decode median 20.5 tok/s, prefill median 72.5 tok/s.

Rebase smoke (v0.2.48 and v0.2.49 builds): the served Qwen4 preset starts clean (health ok, loaded, 128K) and
answers a chat request — 28-token prompt + 8 generated tokens at ~14-16 tok/s decode / ~23-27 tok/s prefill
without `--pipeline-windows`, matching the 0.2.46-era numbers.

`.strata` Compact v3 (Q4S), context 4K: prefill 108 tok/s against 68 for GGUF (about 1.6x faster);
decode 18.5-19.5 tok/s on lists, 14.1-14.4 on prose and 9-10 on short answers (slower than GGUF).

## Muse-Glimmer 1.5 30B (Q8_0 and BF16)

The third family of this port. Upstream already ships a **HIP lane** for `strata-glimmer`
(`engine/src/glimmer/hip`, wave32 RDNA2/3/3.5/4). On gfx803 it needs **no code changes**: the arch macros
(`GLIMMER_HIP_IS_GFX12/11/103`) are all zero, so WMMA/fdot2/DPP paths compile out, `dp4a` falls back to the
software loop, and the portable split-KV attention / dense fallback GEMMs are used. Verified on the Q8_0
build and on the BF16 build; the port is a build + runtime verification, not a patch. The v0.2.49 build was
re-verified at build level (`--version` = strata-glimmer 0.1.101, wrapper + shape package installed); the
serve numbers below were measured on the earlier 0.2.44-era binary, whose model was since removed from the
test machine.

Build (standalone, no CUDA compiler needed):

```sh
cmake -S engine/src/glimmer -B build-glimmer-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx803 -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DSTRATA_ENABLE_SYCL=OFF -DSTRATA_BUILD_TESTS=OFF
cmake --build build-glimmer-hip --target strata-glimmer -j8
```

Run (recommended: `Muse-Glimmer-1.5-30B-Q8_0.gguf`, 29,612,982,336 bytes, 27.58 GiB):

```sh
strata-glimmer --serve --model /models/glimmer/Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --ctx 8192 --gpus 2 --parallel 1 --kv q8_0
```

**Both cards are mandatory.** One 8 GB card cannot hold the non-FFN weights of 52 layers (~25 GiB of
attention/embeddings), so a 1-GPU start dies with `FAIL cudaMalloc ... out of memory` inside `model.load`
(`glimmer_model.hpp:235`). With two cards the planner splits the layers byte-balanced (7.34 + 7.28 GiB) and
puts part of the FFN on the CPU: **31 layers** (2,375 groups, 12,301.8 MiB in RAM) at Q8_0, **48 layers**
(3,693 groups, 36,006.8 MiB) at BF16. One host worker on the i3; 61 GiB RAM is enough, SSD is not used.

Verification (2x RX 570, 61 GB RAM, greedy):

| Test | Q8_0 (27.6 GiB) | BF16 (51.9 GiB) |
| --- | --- | --- |
| "The capital of France is" (5 tokens), 16 generated | coherent (same family of answers) | `The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is Madrid.` |
| Same run twice | deterministic | deterministic |
| 81-token prompt, 8 generated | coherent | `The city has many parks and gardens.` |
| Prefill | ~1.2 tok/s | 0.9-1.0 tok/s |
| Decode | **0.9 tok/s** (1.14 s per token) | **0.27 tok/s** (3.2-3.7 s per token) |

Decode is CPU-bound: every token reads the CPU-held FFN weights (12.3 GiB at Q8_0, 36.0 GiB at BF16) at i3
memory bandwidth; Q8_0 is ~3.3x faster than BF16 and is the build to use on this box.

Running under `strata launch` (Control 0.1.96 and later; 0.1.101 at v0.2.49): a shape component `glimmer` (component id `strata-glimmer`,
arch `muse-glimmer`, package `components/shapes/glimmer/engine/<ver>-linux-x86_64-hip`) with a wrapper that
execs the local binary in the image and whitelists `GLIMMER_*` env. Control's plan omitted two things that
must be added to the run config: `--gpus 2` and `env: {"HIP_VISIBLE_DEVICES": "0,1"}`. Control also looks for
the pack under `models/glimmer-<BUILD>`; a symlink to the real folder is enough. The tokenizer is written by
`strata-glimmer --export-tokenizer <model> <dir>`. The saved preset is `glimmer-q8_0-8k` (ctx 8192, port 8091,
`reasoning_effort` max).



## NemoChonk ncx runtime (branch `gfx803-nemochonk-0249-merged`)

The same standalone HIP `ncx` runtime (`strata-nemochonk`) runs NemoChonk-Nano-95B-A7B on gfx803:

```sh
cmake -S engine/src/nemochonk/hip -B build-nemo-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DNC_HIP_ARCH=gfx803
ninja -C build-nemo-hip ncx      # output: build-nemo-hip/strata-nemochonk
```

`ncx_arch.hpp` has a measured **Polaris (gfx803)** class (`ArchClass::POLARIS`, classified by the
`gfx803`/`gfx802` gcnArchName). The profile is measured on the RX 570 test machine (28.12.2026,
NemoChonk IQ2_XS/Compact/Ultra, 1 GPU + 4 CPU threads, KV q8_0):

- `graphs=false`, `gdp_wy=false` (HIP graph capture crashes gfx803; chunked WY needs 320/512-thread blocks);
- `w1_rows_per_warp=2`, `w2_passes=2`, `scratch_div=32`, `reserve_gib=0.03125` (32 MiB);
- `default_tmax=8`, `cpu_on_pool_frac=0.50` (auto CPU experts on 4 threads when the 8 GiB VRAM pool
  covers <50% of the experts), `cpu_admit=2` (promote a missed expert into VRAM after 2 CPU misses).

Measured (NemoChonk-Nano-95B-A7B GSQ-RCO-IQ2_XS 28.95 GiB, ctx 128K, KV q8_0): **26.36 prefill /
14.82 decode t/s** with the tuned preset, **26.21 / 14.26 t/s** with only `--kv q8_0 --ram-gib 28.94`
(profile defaults); quality suite 23/23.

The branch `gfx803-nemochonk-0249-merged` carries that measured profile, the personal peer/elastic experiments
(`NCX_ELASTIC_POOL`, pool pre-shrink/retry on KV growth, hot-slot restore on reset) and the HIP peer pool on top
of upstream **v0.2.49** (which fixes the dual-AMD HIP PEER-POOL faults and garbage tokens, honors
`--vram-reserve-mib` in elastic KV, and cuts Linux conversation-parking stalls to milliseconds). The 2-GPU
peer-POOL path works on the GSQ-RCO GGUF builds there (`--peer-device 1 --peer-pool`): GPU1 holds 3,929 experts
(7.63 GiB), GPU0 a 2,184-hot + 53-scratch pool (4.04 GiB) with 20.22 GiB of experts pinned in RAM, and a
20-token prompt + 8 generated tokens on IQ2_S 128K measured **12.6 tok/s prefill / 12.4 tok/s decode** with the
served preset. `NCX_MTP_PEER=1`, `NCX_ELASTIC_POOL=1` and `NCX_PEER_RESERVE_GIB`/`NCX_PEER_RESERVE_MIB` are
opt-in tuning knobs of that branch.


## Limits

- `--pipeline-windows 2` stalls the pipelined verify window on long contexts (`verify: an earlier
  window never finished on the GPU`, issue #267); the watchdog then restarts the engine. Keep it off
  for 128K runs. It was part of the recommended 4K config above.
- One 8 GB card: not tested at 128K; experts spill to the CPU pool.
- Q4S: parity passes (`q4s_parity` 4/4 at 0 ULP, `q4s_layout_cpu_test`), but decode is slower than GGUF.
- qwen35moe (Qwen3.6/Ornith): compiles only with `-DSTRATA_ENABLE_GFX906_QWEN35=ON`; at runtime it is
  blocked by 1024-thread blocks (gfx803 allows at most 256 threads per workgroup).
- Muse-Glimmer: no Vision (`--mmproj`) and no DFlash-2 (`--draft`) on gfx803 (the planner puts vision on the
  CPU and the companions were not fetched); decoding is 0.9 tok/s at Q8_0 (12 GiB FFN in RAM) and 0.27 tok/s at
  BF16 (36 GiB), both CPU-bound.
- No pictures: the local package has no `strata-vision`.

## Troubleshooting

- The image is Linux-only; WSL2 ROCm on Polaris is untested.
- `libhipblas.so.3` not found: build and run inside the ROCm image, not on the host.
- `HSA_OVERRIDE_GFX_VERSION` is not needed for gfx803 in the tested image.
- The engine exits with 139 and leaves a ~19 GB core dump: run with `ulimit -c 0` or turn apport off.

## Appendix: running under `strata launch` on a rig

On the test machine the engine also ran under `strata launch` through a shape component (`q4_lite`)
whose entry point is a wrapper script that does the `docker run`. That setup is specific to one local
Control install and is not portable; the direct server path above is what this port is tested with.
