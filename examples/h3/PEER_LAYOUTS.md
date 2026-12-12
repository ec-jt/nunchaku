# H3 layout scaling and consumer-stream peer copies

Measured on 2026-12-12 on `10.101.8.137`, eight RTX 5090s, branch
`codex/h3-peer-layouts`, based on `a3dda24`, published in
[draft PR #8](https://github.com/ec-jt/nunchaku/pull/8). This follows
[the 11.111-second path](PEER_VC_FUSION.md). Raw artifacts are under
`/mnt/nvme0/h3-svdquant-20261211/artifacts/peer-layouts`.

## Matched layout results

| Layout                                             | Active model GPUs | Decoded AV median |      Warm range | Denoising median | Through MP4 median |
| -------------------------------------------------- | ----------------: | ----------------: | --------------: | ---------------: | -----------------: |
| SP1, staged auxiliary models                       |                 1 |          55.208 s | 54.799–56.413 s |         38.732 s |           60.964 s |
| SP2 + resident auxiliary                           |                 3 |          26.270 s | 26.111–26.310 s |         22.544 s |           31.822 s |
| SP4 + resident auxiliary                           |                 5 |          16.121 s | 16.048–16.132 s |         13.746 s |           21.765 s |
| SP7 + resident auxiliary, fresh prior-path control |                 8 |          11.194 s | 11.128–11.252 s |          9.616 s |           16.786 s |

SP1 fits the denoiser, with peak allocated memory of 30.668 GB. It spends
median 3.206 s in text encoding including GPU loading, 5.580 s unloading
the encoder/prior VAE, 6.539 s loading/decoding video and 0.623 s in video
postprocessing. Keeping auxiliary models resident and distributing video
decoding is a major part of the multi-card advantage. These are allocated
memory measurements, not driver-reserved totals.

The resident harness exposes all eight cards, although model computation
uses only the listed denoising and auxiliary cards. Idle CUDA contexts may
reserve memory on the other cards. The one-card harness exposes only GPU 0.

## Peer-copy decision

| SP7 + auxiliary, after packet-grid fix           | Decoded AV median |      Warm range | Denoising median |
| ------------------------------------------------ | ----------------: | --------------: | ---------------: |
| PyTorch copy, retained preset                    |          11.205 s | 11.187–11.228 s |          9.660 s |
| Explicit peer API, no explicit peer-access setup |          14.489 s | 14.446–14.538 s |         12.983 s |
| Explicit peer API with peer access enabled       |          11.148 s | 11.135–11.214 s |          9.584 s |

Explicit initialization fixes the direct API's pipeline regression, but its
57 ms (0.51%) advantage over the paired control has overlapping warm ranges
and does not beat the prior 11.111 s accepted run. This is not a convincing
whole-request improvement. **Keep the existing PyTorch-copy preset**; retain
the initialized native option for further experiments. None of these copy
changes reduce model precision, steps, frames, or resolution.

The SP1/SP4/fresh-SP7 controls used the base commit. The repaired SP2 and
the paired SP7 copy experiments use the grid-axis fix. The fixed-grid
PyTorch control is within 11 ms of the fresh prior-code median, so the grid
fix does not explain the uninitialized native API's large slowdown.

## Workload and timing boundaries

Every layout uses 1344x768, 124 frames, stereo audio, eight PDD evaluations,
the same two held-out prompts/seeds, rank-32 calibrated FP4 denoiser/decoder,
fixed-order low-rank reductions, and Sol for six evaluations followed by VC
for two. Each arm has three requests per prompt, after an eight-evaluation
denoising warmup. Discard the first request of each prompt and report the
median of the remaining four. Startup and evidence export are excluded;
MP4 encoding is measured separately from decoded video/audio.

SP1 uses one physical GPU and stages text/decoder models. SP2 and SP4 use
two/four denoising GPUs **plus one auxiliary GPU**; SP7 uses seven plus one.
The resident layouts also parallelize temporal video-decoder tiles. These
are whole-request deployment choices with the same model workload, not a
claim of identical component residency or decoder scheduling. SP1 does not
use the INT8 peer transport, so identity across GPU counts is not required.

SP2's denoisers are physical GPUs 0 and 1, the verified PIX pair. Other PIX
pairs are 2/3, 4/5 and 6/7; remaining GPU links are NODE. All endpoints were
verified at Gen4 x16 under load; the previous idle Gen1 readings are normal
power management. `NCCL_P2P_LEVEL=SYS` is retained. The optimized hot path
uses CUDA IPC rather than NCCL for these exchanges, so this NCCL setting
does not directly control its copies.

## SP2 launch fix

The first SP2 request failed before completing a denoising step: native
packet packing placed row tiles on CUDA grid.y, whose 65,535-block limit
was exceeded at this token/head partition. This was not an out-of-memory
failure. Both pack and unpack now put row tiles on grid.x and destinations
on grid.y. Packet layout and quantization arithmetic are unchanged.

The regression fixture requires 65,625 blocks, exercises strided QKV,
different destination values and zero rows, and verifies exact restoration.
Existing FP16/BF16 packet tests cover byte identity against the reference
calculation on two, seven and eight ranks.

## Native copy experiment

The new opt-in `H3_IPC_COPY=runtime` opens each exported CUDA allocation in
the receiving GPU's context and issues `cudaMemcpyAsync` on that consumer's
stream. It retains the existing staging buffer, rotating peer order, local
host barriers and ready/done CUDA events. Imported PyTorch tensors remain
alive to own their IPC reference counters; native mapping references are
released collectively during cache eviction and shutdown.

This bypasses PyTorch's cross-device `copy_` bookkeeping without adding a
remote-load compute kernel or changing packet bytes. CUDA's documented
[unified-addressing and IPC interfaces](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html)
provide the underlying copy/mapping operations. It remains a pinned-PyTorch,
single-host Linux experiment, with explicit rejection of unsupported handle
formats, parallel copy streams, and non-byte packets.

The mapped-pointer route is rejected: its 119.596 MB SP7 QKV exchange takes
38.514 ms versus 7.521 ms for the paired PyTorch control; its 405.899 MB
hidden-state gather takes 118.525 ms versus 22.698 ms. Byte and reuse checks
pass, but this is a performance regression, not a shortcut to faster IPC.

A separate `H3_IPC_COPY=peer` route uses `cudaMemcpyPeerAsync` with explicit
device IDs and pointers in the original imported device contexts. It uses
the receiving stream and existing ready/done events, without extra native
mappings. Its isolated QKV exchange is 8.147 ms versus 7.827 ms control;
the large gather is 23.475 ms versus 22.324 ms control. These results do not
establish a transfer-bandwidth improvement; full requests test whether
removing per-copy framework bookkeeping helps the pipeline.

An initialized variant, `H3_IPC_COPY=peer_enabled`, explicitly enables both
directions of peer access once per process/device pair. This removes a setup
dependency: [PyTorch's copy path](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/Copy.cu)
enables peer access automatically, so a microbenchmark run after PyTorch
copies can conceal missing initialization in a direct API implementation.
The native-first packet test passes correctness, twenty asynchronous
generations and fourteen cache-eviction exchanges. QKV takes 7.055 ms versus
8.304 ms for its paired control; the large gather is essentially unchanged
at 22.207 versus 22.303 ms. Individual microbenchmark samples have appreciable
host scheduling variation; only complete requests determine adoption.

Microbenchmarks compare identical packets, check every received byte, run
twenty asynchronous generations, and exceed the six-entry shape cache to
exercise collective release. Full-request acceptance additionally requires
exact video and audio latent identity and a measured latency improvement.

## Validation and current profile

All **27 GPU tests pass**, including the SP2 grid-limit regression. The final
audit passes **36 paired video/audio trajectory comparisons**: within-arm
repeats, identity with the previously accepted clips, grid-fix identity and
both explicit peer-copy variants. Every experimental transfer mode also
passes its exact-byte, asynchronous reuse and cache-eviction checks.

SP2 and SP4 additionally match SP7's video and audio latents exactly on both
prompts. SP1 is repeatable but differs from SP7: video relative RMSE is
0.410/0.514 and audio relative RMSE is 0.230/0.449 for the two prompts. SP1
bypasses the INT8 communication path; these are different numerical
trajectories, not evidence that one perceptual result is better. The
single-card violin MP4 is supplied for direct comparison.

The retained path's fresh rank-zero Nsight window is **9.783 s**, with all
42,612 activities matched to launch annotations. These are disjoint timeline
unions across that process's CUDA contexts, not sums across ranks:

| Component                            | Traced seconds |
| ------------------------------------ | -------------: |
| IPC peer exchange and staging copies |          3.489 |
| Attention and preparation            |          2.312 |
| FP4 projections and low-rank branch  |          1.968 |
| Uncovered host/event/peer gaps       |          1.135 |
| Other block work                     |          0.378 |
| Transport packing/unpacking          |          0.209 |
| Normalization, modulation and RoPE   |          0.205 |
| Remaining copies, heads and sampler  |          0.088 |
| NCCL                                 |       0.000010 |

Communication remains the largest component at about 36% of this traced
denoise. The direct API experiments do not establish a new reduction in
that cost. Further work should target the amount or scheduling of peer
traffic, for example overlapping head chunks with attention, rather than
assuming another copy API will remove the data movement. Such overlap is
not implemented or claimed in this report.

[PEER_LAYOUTS_RESULTS.json](PEER_LAYOUTS_RESULTS.json) includes all request
timings, native microbenchmarks, profile attribution, equality checks and
final Python/shell source hashes. Earlier controls retain their separately
recorded base-commit provenance.

## Output review and reference requirements

The existing violin and pocket-watch dialogue MP4s were supplied directly
for user review. Sparse-frame inspection found coherent scenes but does
not establish fine hand/face motion quality. The watch details remain
imperfect. The hybrid dialogue's exported audio is quiet (about -41 dBFS
RMS); prior offline ASR recovered the requested words without receiving
them as input. Neither ASR nor amplitude checks establish listening quality
or lip sync.

Dedicated MiniMax Ref2VA and VDN's FL2VA-based Ref2VA-like route remain
separate requirements. This comparison uses T2VA fixtures. The earlier
reference-token geometry guards remain in place, but complete inference,
quality and timing validation of both reference routes remains open.

## Reproduction

On server37, the retained preset and initialized native experiment are:

```bash
cd /mnt/nvme0/h3-svdquant-20261211/nunchaku
H3_IPC_COPY=torch bash examples/h3/run_nunchux_fast.sh NEW_CONTROL_OUTPUT
H3_IPC_COPY=peer_enabled bash examples/h3/run_nunchux_fast.sh NEW_NATIVE_OUTPUT
```

For the layout sweep, use fresh output directories and the same settings:

```bash
root=/mnt/nvme0/h3-svdquant-20261211
export H3_VC_BUILD="$root/work/h3-vc-sm120-v5"
export H3_STABLE_LOWRANK=1 H3_TRANSPORT=int8_ipc_events H3_ATTENTION=sol-vc
export H3_IPC_HOST_BARRIER=posix H3_IPC_ALLGATHER=1 H3_IPC_PARALLEL=0 H3_IPC_COPY=torch
export H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three H3_REPEATS=3 H3_INDICES=3,4
bash examples/h3/run_runtime_comparison.sh sp1 768 pipeline NEW_SP1_OUTPUT
bash examples/h3/run_runtime_comparison.sh sp2 768 resident NEW_SP2_OUTPUT
bash examples/h3/run_runtime_comparison.sh sp4 768 resident NEW_SP4_OUTPUT
bash examples/h3/run_runtime_comparison.sh sp7 768 resident NEW_SP7_OUTPUT
```
