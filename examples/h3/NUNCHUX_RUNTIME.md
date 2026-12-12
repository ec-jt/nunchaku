# H3 runtime gap reduction on eight RTX 5090s

Implementation branch: `codex/h3-nunchux-runtime`, based on `313772c`. Measurements and validation
dated 2026-12-12. The selected preset uses event-ordered IPC, resident auxiliary models and parallel
decoding. Final profiling and release evidence are recorded below.

## Completed full-request improvement

The calibrated eight-step workload now takes **11.901 seconds through decoded video and stereo
audio**, versus **49.159 seconds** for the prior calibrated SP8 pipeline: **4.13x faster**, without
reducing steps, frames or resolution. This is a warm request comparison, not model loading or server
startup.

| Configuration                                      | GPUs used | Decoded AV, warm median |
| -------------------------------------------------- | --------: | ----------------------: |
| Prior calibrated FP4, SP8, staged encoder/VAEs     |         8 |                49.159 s |
| SP7 + resident auxiliary GPU, native INT8/NCCL     |         8 |                33.483 s |
| SP7 + resident auxiliary GPU, exact-byte IPC pulls |         8 |                15.680 s |
| Same, GPU byte-pixel conversion                    |         8 |                13.529 s |
| Same, event-ordered IPC                            |         8 |            **11.901 s** |
| SP4 + auxiliary GPU, IPC and byte pixels           |         5 |                17.806 s |
| SP7 event IPC, Sol then VC attention               |         8 |                11.888 s |
| SP7 event IPC, VC for all eight steps              |         8 |                14.022 s |

The native-NCCL row has one warm request; the selected event-ordered SP7 row has four warm requests
across two held-out prompts. SP4 has two. Each arm discards the first request for each prompt. MP4
export is timed separately, a median 5.50 seconds in the selected run (17.403 seconds through MP4).
Every complete request encodes its prompt afresh and generates new latents; no output or
conditioning cache supplies the measured result.

Workload: 1344x768, 124 frames at 24 fps, stereo audio, eight trained Alibaba PAI PDD Euler
evaluations, CFG 1. Sol attention runs for six evaluations and dense INT8 for the last two. Sol+VC
differs by only 0.013 s (0.1%) in the two warm requests measured, within the observed timing spread;
it is not promoted. Full VC is slower and its two repeated clips also fail bitwise repeatability,
requiring further diagnosis. Both remain explicit experimental choices. All 200 calibrated DiT
projections and all 144 calibrated decoder projections retain their existing FP4 weights and
low-rank branches. Norms, embeddings, attention and output heads are separate operations.

## What changed

**GPU transport.** The refreshed calibrated trace attributed 22.682 of 29.847 seconds to NCCL
residence/peer waiting, with another 2.611 seconds in transport preparation. Fused Triton kernels
pack strided QKV directly into the existing aligned INT8 packet and unpack without large FP32
intermediates. Six tests verify exact packet bytes and decoded values for FP16/BF16 and 2/7/8
destinations, including zero rows and uneven token tails.

The same-host IPC implementation shares persistent CUDA packet buffers and pulls each peer's
destination slice with GPU copies. CPU barriers explicitly protect event generations and buffer
reuse. IPC CUDA events order each peer copy without a device-wide host synchronization. Each
receiver gets a distinct IPC reference counter; sharing one counter across receivers is invalid.
Buffer caches are bounded and have collective cleanup. The default group must be single-host and all
ranks must see identical GPU numbering. This is not a multi-node collective or a claim about
Nunchux's implementation.

At eight ranks, the 104.65 MB QKV packet exchange measured approximately 41 ms with NCCL versus 9–10
ms with synchronized direct copies and 7.7–8.0 ms with event ordering. Complete clips confirm the
gain. The final hidden-state all-gathers and decoder sends still use NCCL. `NCCL_P2P_LEVEL=SYS` and
the prior one-channel/read settings remain in the launcher. Final stress coverage includes 20
exchanges without host GPU synchronization and two cycles through seven shapes, exercising eviction
from the six-entry cache. All packet checks pass, with no shared-buffer teardown warnings.

**Component placement.** GPUs 0–6 hold the denoiser and calibrated video decoder; GPU 7 keeps the
text encoder and audio decoder resident. Warm text encoding is about 0.20 s and audio decoding about
0.06 s. We avoid repeatedly loading and offloading the encoder while retaining fresh prompt
encoding.

**Parallel decoder and output conversion.** The stock causal decoder's seven independent temporal
chunks are distributed over the seven denoising GPUs. Raw chunks return to rank zero, which runs the
unchanged upstream overlap blend and finalization. Spatial tiles, temporal overlaps and decoder
weights are not changed. Converting finalized pixels to uint8 on the GPU reduces CPU transfer volume
and removes the CPU conversion pass. Both held-out clips match serial decoding pixel-for-pixel.
Isolated decode falls from about 6.2 to 1.3 s.

**Repeatability.** The original fused low-rank reduction uses floating-point atomics. Packed FP4
activations and frozen-input GEMMs were repeatable, while the low-rank sums differed by roughly 1e-7
relative error. These differences amplified through the network: unchanged serial decoder repeats
differed by about 1.45%, explaining the first failed distributed-decoder comparison.

`H3_STABLE_LOWRANK=1` adds a fixed-order native reduction using the same low-rank weights. All six
sampled calibrated layers and both full video/audio trajectories are now bitwise repeatable.
Distributed and serial decoder outputs are identical. NCCL, synchronized IPC and event-ordered IPC
produce identical latents in the paired SP7 comparisons. This does not claim identity to an
arbitrary earlier nondeterministic sample. The initial implementation still computes the original
low-rank sums before replacing them, leaving a small fusion opportunity.

## Where the time remains

The final denoiser trace spans 10.724 s, versus 10.620 s for its untraced invocation. All 42,156
recorded GPU activities have launch annotations. The following disjoint bins cover rank zero's CUDA
contexts, including its copies attributed by Nsight to peer source devices. They do not sum work
from all seven ranks.

| Denoiser activity                                | Trace time |
| ------------------------------------------------ | ---------: |
| IPC peer exchange and staging copies             |    3.239 s |
| Attention and preparation                        |    2.438 s |
| FP4 projections, including low-rank branches     |    1.967 s |
| Uncovered intervals: host gaps, event/peer waits |    1.407 s |
| Remaining NCCL transfers/peer waits              |    0.768 s |
| Transport pack/unpack                            |    0.226 s |
| Other recorded work                              |    0.679 s |

Looking only at GPU 0 would misclassify 3.164 s of peer-context copies as idle time. The analyzer
now reports both per-device timelines and their interval union. Even eliminating attention entirely
would leave most of the current denoising latency. Peer movement, launch/synchronization gaps and
FP4/low-rank execution remain relevant to the gap with MI355X.

In complete warm requests, the selected path spends about 0.200 s encoding text, 10.303 s invoking
denoising, 1.351 s decoding/converting video and 0.061 s decoding audio. Stage medians need not add
exactly to the median of whole requests. MP4 encoding remains a separate 5.50 s and is excluded from
the Nunchux-style decoded-AV comparison.

## Attention implementation and matched workloads

The new Q/K preparation fuses smoothing, padding, grouping gather, native FP4 conversion and layout
packing. The correction kernel reads original K directly, avoiding a padded/smoothed K tensor. The
correction matrix is still materialized, K's global mean is a separate reduction, and grouping
remains eager. This is not yet the paper's complete three-pass preparation or the proprietary
kernel.

On the captured 37,749-token, seven-head late-step case, full VC including preparation fell from
9.305 to 8.730 ms; dense INT8 took 10.332 ms. Operator accuracy is measured against BF16 attention
on sampled queries with every key and value retained. An operator win alone does not establish a
full-clip win.

Real 243-frame, 73,425-token inputs with all 56 heads were captured from an eight-step trajectory.
This exposed an upstream 32-bit correction-layout overflow that the seven-head tests could not
expose. VC v5 widens both native layout arithmetic and the preprocessing kernel's correction
offsets. The upstream Sage3 comparison needs explicitly labelled head chunks at this size; its
unpatched full-head descriptor fails. All full-shape VC cases now pass. For 56 heads at the late
step, fused-Q/K VC takes 286.885 ms versus 303.113 ms for the previous port and 328.106 ms for dense
INT8. Relative operator RMSE is unchanged at 2.658% for old/new VC, versus 0.282% for INT8.

At the early step, the fused VC path takes 321.727 ms plus 212.730 ms of separately measured
grouping; INT8 takes 326.387 ms without grouping. The benchmark's `median_ms` includes Q/K/V
preparation and attention, but excludes its separately reported grouping construction. This confirms
that the unfused grouping path still prevents a blanket speedup claim.

The separate 832x480/SP1 baseline takes 22.534 s through decoded AV, including staging. Keeping the
current encoder, denoiser and VAEs resident on one card ran out of memory during denoising,
including a retry with expandable allocator segments. The retry had 31.21 GiB in use and failed a
500 MiB allocation. This stack does not reproduce their single-card residency. This is distinct from
the 768p cloud workload and the paper's 243-frame test.

## Verification

The final combined GPU suite passes **20 tests**: exact INT8 transport packing, fixed-order low-rank
reduction, and VC arithmetic/preparation. The separate eight-GPU exchange stress and eviction checks
pass without cleanup warnings. The final preset rerun takes 11.735 s for its warm request; the
primary four-request result above remains 11.901 s rather than selecting the best run.

## Quality and remaining reproduction limits

The two reviewed clips retain the violin performance, moving camera, box opening and watch close-up.
Some hand motion blur and generated watch-face irregularities remain. Sparse frame review does not
establish broad visual quality. Both raw audio arrays are finite, stereo 32 kHz, with no samples
outside [-1,1]. Offline Whisper-small recovered “Look what I found!” from the dialogue clip without
receiving expected words. The input was normalized by 11.45x for recognition; this is a transcript
sanity check, not a listening or audio-quality verdict. Audio listening and lip-sync acceptance
remain open.

All current timed fixtures are T2VA. Dedicated MiniMax Ref2VA and VDN's FL2VA-based Ref2VA-like
routes remain required and preserved; neither is validated by this benchmark. The optimized
dispatcher explicitly requires the stock causal H3 decoder. See
[reference plan](VDN_REFERENCE_PLAN.md).

The
[laptop disclosure](https://www.nunchux.ai/blog/real-time-video-generation-on-a-single-laptop-locally)
uses 832x480, while the [cloud post](https://www.nunchux.ai/blog/video-generation-on-amd-mi355x)
reports 1.33 s on eight MI355X at our 768p/124-frame size. Its optimized step count, precision
allocation and parallel implementation remain undisclosed. The
[paper](https://arxiv.org/html/2609.15810v2) uses eight-step PDD at 243 frames. The
[attention post](https://www.nunchux.ai/blog/attention-is-the-video-bottleneck) distinguishes public
VC from proprietary Nunchux Attention. Our result closes part of the measured runtime gap; it does
not reproduce the 1.33-second result.

## Reproduction and evidence

On server37, root `/mnt/nvme0/h3-svdquant-20261211`:

```bash
cd /mnt/nvme0/h3-svdquant-20261211/nunchaku
bash examples/h3/run_nunchux_fast.sh ../artifacts/nunchux-runtime/new-run
```

The output directory must be new. Defaults run prompts 3/4 three times each; `H3_INDICES` and
`H3_REPEATS` override that selection. The existing calibration manifests identify model weights;
runtime outputs include their hashes and configuration. Initial checkpoint construction and
full-schedule warmup are outside warm-request latency. First complete requests, component
construction, denoising, decoded AV and MP4 timings are retained separately. Optional raw media
evidence writes occur after the reported timers.

Artifacts: `artifacts/nunchux-runtime`. Failed initial decoder parity, event ordering, single-card
residency and large-shape attention runs are retained and excluded from accepted performance claims.
The canonical progress tracker is [PLAN.md](PLAN.md).
[Machine-readable evidence](NUNCHUX_RUNTIME_RESULTS.json) includes every arm, repeated-clip
controls, attention/operator measurements, the final trace, software versions, test results and
runtime source hashes.
