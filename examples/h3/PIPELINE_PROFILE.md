# H3 full-pipeline profile — 2026-12-11

Inter-GPU exchange, video decoding and model staging dominate this deployment.
Further optimizing the DiT's FP6 projections has little remaining leverage.

## Workload and method

- Eight RTX 5090s, 400 W limits; SP8, 1344×768, 124 frames, 24 fps.
- Held-out violin prompt, index 3, seed 1003; eight trained PDD evaluations, CFG 1.
- 168 SVDQuant FP4 projections and 32 native FP6 projections; all DiT weights resident.
- Sol attention for six steps, dense INT8 for two; packed INT8 transport.
- `NCCL_P2P_LEVEL=SYS`, peer reads, one channel. All eight links were Gen4 ×16 under load.
- Runtime base `5ea86f273d20731f2e73eea3d8603bf167a55556`; ComfyUI
  `9e5ee761936faf42fea4fe90de5021e26c26caba`; Nsight Systems 2026.1.3.

The DiT trace captures rank zero after a full eight-step warmup and an untraced
control. Denoising took **30.332 s untraced versus 30.491 s traced**, a 0.52%
difference. The complete traced sampler invocation was 30.517 s.

CUDA activities are attributed to their launch-time NVTX ranges. The tables use
disjoint device timeline intervals, not sums that double-count overlapping work.
All 46,556 DiT activities had a launch annotation. This is one rank's device
timeline; NCCL kernel residence includes transfer and peer waiting.

## DiT breakdown

| Work                                           | Seconds | Share of traced invocation |
| ---------------------------------------------- | ------: | -------------------------: |
| NCCL exchanges and peer waiting                |  22.776 |                      74.6% |
| Transport quantization, packing and unpacking  |   2.610 |                       8.6% |
| Attention including its preprocessing          |   2.174 |                       7.1% |
| FP4 projections, including low-rank branches   |   1.519 |                       5.0% |
| FP6 projections                                |   0.643 |                       2.1% |
| Activation/layout work                         |   0.439 |                       1.4% |
| Normalization, modulation and fused RMS/RoPE   |   0.180 |                       0.6% |
| Device idle/host gaps                          |   0.095 |                       0.3% |
| Heads, copies, embedding and sampler remainder |   0.080 |                       0.3% |

There are **800 all-to-all kernels** (two per block × 50 blocks × eight steps),
taking 22.028 s, and eight final all-gathers taking 0.748 s. Attention's main
kernels take 2.029 s; its remaining preprocessing takes about 0.145 s. Transport
packing is a separate cost. CUDA graphs alone cannot recover the NCCL time:
the traced GPU has only 95 ms of idle gaps.

The isolated collective diagnostic matches 37,749 tokens, a 4,719-token shard,
56 heads of width 128 and hidden width **5,376**. Packed QKV/output all-to-all
inputs are 104,648,704 / 34,883,584 bytes per rank. The final BF16 all-gather
has 50,738,688 input bytes and 405,909,504 output bytes per rank. Every case
checks received values against the sending rank.

The default read/one-channel diagnostic extrapolates to approximately **23 s**
for the clip's collective count, closely matching the trace. Forcing Simple
protocol changes little; four/eight channels are slower, and peer writes are
substantially slower overall. This supports a transport bottleneck rather than
explaining the NCCL time mainly as other ranks doing more computation. It does
not establish the PCIe fabric's theoretical bandwidth limit or rule out a
better collective implementation.

| Isolated collective configuration           | Extrapolated seconds per clip |
| ------------------------------------------- | ----------------------------: |
| Peer reads, one channel, automatic protocol |                        22.957 |
| Peer reads, one channel, Simple             |                        22.941 |
| Peer reads, four channels, Simple           |                        24.034 |
| Peer reads, eight channels, Simple          |                        25.155 |
| Peer writes, one channel, Simple            |                        77.299 |

## Video decoder

The original FP16 video VAE took **13.868 / 13.958 s** in untraced warm calls
and 13.996 s traced. Its peak allocated memory in isolation was 5.94 GB.

| Video VAE device work                       | Seconds |
| ------------------------------------------- | ------: |
| FP16 GEMMs, including attention projections |  10.565 |
| FlashAttention kernels                      |   1.280 |
| Other device work                           |   0.885 |
| Device copies, predominantly output to CPU  |   0.698 |
| Idle/host gaps                              |   0.271 |
| RoPE and normalization                      |   0.297 |

This is a **36-layer transformer decoder**. The trace contains 56 decoder
invocations and 2,016 attention calls, reflecting the stock spatial tiling and
temporal overlap. This is not an OOM-triggered fallback: stock H3 uses these
semantic tiles internally. Most GEMMs have FP16 CUTLASS kernel names. No FP4/FP6
conversion has been applied to this VAE.

FP6 or SVDQuant-style FP4 can target its linears, with separate activation
calibration and pixel/motion quality checks. The DiT's quantized weights and
calibration do not transfer to this different network. Independent decoder tile
work is also a candidate for multiple GPUs, avoiding layer-by-layer all-to-all.

## Actual complete requests

`benchmark_pipeline.py` encodes the prompt afresh, broadcasts conditioning,
denoises, decodes video/audio and writes an MP4. The DiT stays resident on all
eight GPUs. The encoder and VAEs use GPU zero; the encoder is offloaded before
denoising. Gloo handles the stage boundaries so other ranks do not spin in an
NCCL barrier while GPU zero decodes.

After a DiT warmup and one complete component-warming request, two warm requests
took **55.712 / 54.783 s to decoded AV**, and **61.579 / 60.551 s to MP4**.
These are measured request wall times, not sums of standalone benchmarks.

| Stage                                    | Median seconds, two warm requests |
| ---------------------------------------- | --------------------------------: |
| Text encoding including loading onto GPU |                             4.790 |
| Encoder/prior-VAE offload and cleanup    |                             5.692 |
| Conditioning broadcast                   |                             0.004 |
| Denoise invocation                       |                            30.257 |
| Video VAE including loading onto GPU     |                            13.390 |
| Video pixel conversion                   |                             0.764 |
| Audio VAE including loading onto GPU     |                             0.205 |
| Other orchestration                      |                             0.145 |
| **Decoded AV wall time**                 |                        **55.247** |
| MP4 export, libx264 fast/CRF18 + AAC     |                             5.818 |
| **MP4 wall time**                        |                        **61.065** |

The isolated resident encoder took 0.227 / 0.232 s: **model staging is the
expensive part of the text stage**. The full runner peaked at 31.44 GB allocated
on GPU zero. Keeping a dedicated auxiliary GPU or changing residency is worth
testing; the current SP8 denoise winner need not be the complete-service winner.

Checkpoint construction, process startup and initial warmup are excluded from
these warm request times. In the trace run, DiT construction took up to 64.36 s
across ranks; the first sample invocation took 47.35 s versus 30.36 s warm.
The full runner separately constructed its encoder/VAEs in 6.30 s. Those are
startup costs, not additional per-request arithmetic.

## What can explain Nunchux, and what to try next

1. **Communication:** their single-GPU laptop path has no inter-GPU exchange.
   MI355X's eight-GPU platform has seven dedicated peer links per GPU, each
   76.8 GB/s in one direction. Our verified Gen4 ×16 links do not provide the
   same exchange fabric. Nunchux has not disclosed its exact parallel layout.
1. **Decoder:** optimizing or replacing our FP16 decoder targets roughly 14 s.
   Decoder quantization, parallel tiles and decoder distillation are plausible
   methods, but the Nunchux sources cited here do not disclose its decoder recipe.
1. **Residency:** MI355X's 288 GB per GPU allows a much larger resident working
   set. Avoiding our roughly 10.5 s encoder/staging phase matters independently
   of the transformer GEMMs. Laptop model placement remains undisclosed.
1. **Fused low-bit attention:** VC-Attention explicitly fuses preprocessing and
   uses ExpCast. This is a valid implementation target, but our current attention
   budget is only 2.17 s; their dense-BF16 speedups cannot be applied to our
   already accelerated Sol/INT8 path as an additional whole-pipeline multiplier.
1. **Few-step DWD alternative:** pi-H3 combines pi-Flow v2 at two/four steps with
   Decoding Without a Decoder (DWD). Fewer steps also reduce the number of main
   DiT exchanges. DWD replaces the stock video VAE with final-feature pixel
   prediction and a small refiner; the released pi-H3 refiner uses eight blocks.
   Audio still needs its decoder. This directly targets both major bottlenecks.

For the DWD route, use the matching released pi-H3 adapter, head/refiner and
schedule, then calibrate FP4/FP6 for that model. The current FP6 checkpoint has
the eight-step PDD adapter premerged and must not be reused as a pi-H3 checkpoint.
Attaching the pi-H3 DWD head to our PDD model is not a validated shortcut.
The current pi-H3 1.5 release also changes the sampling schedule compared with
the older handoff. No claim is made that Nunchux uses pi-H3 or DWD.

Sources: [Nunchux AMD timing boundaries](https://www.nunchux.ai/blog/video-generation-on-amd-mi355x),
[VC-Attention paper, Appendix B](https://arxiv.org/html/2609.15810),
[ROCm MI355X architecture](https://rocm.github.io/xla/scaling-book/mi355-architecture),
[pi-H3 author description](https://hanshengchen.com/blog/pi-h3/),
[released pi-H3 models and schedules](https://huggingface.co/Lakonik/pi-H3).
Nunchux's AMD numbers include text, DiT and both VAEs but exclude MP4 export.

## Reproduction and evidence

The benchmark arguments are those in `FP6.md`, selecting the hybrid SP8 arm,
one conditioning index, eight warmup steps and two repetitions. Replace
`benchmark_layout.py` with `profile_layout.py` and launch through
`torchrun --no-python bash examples/h3/profile_rank.sh ...`; set
`H3_PROFILE_OUTPUT` to a fresh directory. Only rank zero launches Nsight.

For each component, run `profile_components.py --component text|video|audio`
under `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --discard-environment=true --capture-range=cudaProfilerApi --capture-range-end=stop`.
Export reports with `nsys export --type sqlite`; analyze with
`analyze_profile.py TRACE.sqlite --component dit|text|video|audio --output REPORT.json`.
The analyzer asserts that disjoint bins reconcile exactly to the trace window.

Run `benchmark_collectives.py` with eight ranks for isolated transport. For
complete requests, substitute `benchmark_pipeline.py`, use three repetitions,
and set `H3_TEXT_ENCODER`, `H3_VIDEO_VAE`, and `H3_AUDIO_VAE` to the same checkpoints.
Discard the first complete request for warm timing. The two measured requests
are a diagnostic sample, not a broad service latency distribution.

Raw traces, SQLite databases, stage JSON, logs, videos and the machine-readable
`summary.json` are retained in the experiment root's `artifacts/pipeline-profile`.
The local evidence bundle omits model weights and raw environment metadata.
