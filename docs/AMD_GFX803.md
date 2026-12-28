# gfx803 (Polaris: RX 470/480/570/580/590): wave64 port, built from source

This is a **community port**, not part of upstream Strata. It was built and measured on one machine:
2x AMD RX 570 8 GB (a single card is experimental, see Limits), 61 GB RAM, Intel i3-7100, Linux. The engine is 0.2.44 (the port is rebased onto it; build and parity were re-run on it). Upstream maintainers do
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

Everything below uses Qwen4-35B-A3B on that machine. Nothing else was run.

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

Clone the `gfx803-0244` branch and build from it; the tag `gfx803-port-0244` only marks the code-only state
that the patch series below is generated from. Helper scripts live in
[docs/gfx803/scripts](gfx803/scripts) and a ready server config in [docs/gfx803/qwen4-gfx803.json](gfx803/qwen4-gfx803.json).
The nine code commits are also published as a patch series under
[docs/gfx803/patches](gfx803/patches); apply them as a whole series with
`git am docs/gfx803/patches/*.patch` - do not apply single files, later patches depend on the
earlier ones.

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

`.strata` Compact v3 (Q4S), context 4K: prefill 108 tok/s against 68 for GGUF (about 1.6x faster);
decode 18.5-19.5 tok/s on lists, 14.1-14.4 on prose and 9-10 on short answers (slower than GGUF).

## NemoChonk ncx runtime (branch `gfx803-nemochonk`)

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

**Two-GPU peer pool** (`--peer-device 1 --peer-pool`, `NCX_PEER_POOL=1`, `HIP_VISIBLE_DEVICES=0,1`)
works on this port for GGUF IQ packs: GPU1 holds a 7.35 GiB expert shard, GPU0 keeps its pool, the
rows travel over pinned-host staging (no P2P on this Intel host). Measured at 128K: **29.0 prefill /
14.7 decode t/s** (line protocol; single card 26.4 / 14.8) and **22.6 / 11.3 t/s** through Control
(single card 16.2 / 10.0). Quality 23/23; output tokens match the single-card run.

The peer path used to return token 0 on GGUF IQ packs: `PeerExperts::dispatch` launched the IQ
kernels before the engine had set the layer's codec pair (`set_gguf_iq_layer_codes`), so GPU1 decoded
the layer with the *previous* layer's IQ codec (GSQ-RCO packs mix IQ2_XXS / IQ2_XS / IQ1_M across
layers). The fix sets the codes in `Engine::forward` right before `peer->dispatch`; `NCX_PEER_DBG=1`
prints the first two peer layers (pair counts, NaN counts of the landing rows, descriptor offsets).

## Limits

- `--pipeline-windows 2` stalls the pipelined verify window on long contexts (`verify: an earlier
  window never finished on the GPU`, issue #267); the watchdog then restarts the engine. Keep it off
  for 128K runs. It was part of the recommended 4K config above.
- One 8 GB card: not tested at 128K; experts spill to the CPU pool.
- Q4S: parity passes (`q4s_parity` 4/4 at 0 ULP, `q4s_layout_cpu_test`), but decode is slower than GGUF.
- qwen35moe (Qwen3.6/Ornith): compiles only with `-DSTRATA_ENABLE_GFX906_QWEN35=ON`; at runtime it is
  blocked by 1024-thread blocks (gfx803 allows at most 256 threads per workgroup).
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
