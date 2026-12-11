# Eight-step H3 PDD + SVDQuant-style FP4 — 2026-12-11

The fastest tested configuration is **SP8 with Sol attention and `int8_packed` transport**,
at **30.790 seconds** median denoising for a 1344x768, 124-frame clip with stereo audio.
This is **11.45x** faster than the previous measured 50-step SP8 path (352.594 seconds).
The change combines a trained eight-step adapter, low-bit/sparse attention and compressed communication.
It is not an isolated FP4 speedup or a reproduction of the private Nunchux engine.

## Scope and recipe

- Eight desktop RTX 5090s; PCIe Gen4 x16 endpoints, adjacent PIX pairs sharing upstream Gen4 x16 links, no NVLink.
- Same full-resolution workload, cached conditioning, seeds 1003/1004 and CFG 1. No resolution or frame-count reduction.
- Public Alibaba PAI FL2VA PDD adapter: eight evaluations of its 32-interval, four-head-per-evaluation schedule.
- Existing rank-32 SVDQuant-style FP4 residuals, with BF16 blocks 1 and 31–37. Adapter factors join the fused BF16 branch.
- Sol sparse attention for six evaluations, dense INT8 for the final two. Text/audio prefix blocks and queries receive exact sparse coverage; this does not make the quantized computation numerically exact.
- All transformer weights remain GPU-resident. No layer streaming. SYS peer reads, 1 NCCL channel(s) for the selected SP8 configuration.
- Final repeats follow a complete eight-step warmup. GPU experiments run sequentially without competing model jobs.
- Timings below exclude loading, text encoding/refinement, VAE decoding and MP4 export. Separate component measurements are not an end-to-end service benchmark.

See [PDD.md](PDD.md) for the pinned sources, conversion details and launch command.
The [VC-Attention paper revision](https://arxiv.org/html/2609.15810) names the released eight-step adapter for its H3 experiments; this does not establish every detail of Nunchux's private cloud/laptop demonstrations.

## Layout and kernel screening

One complete timed clip per initial screening arm. The aligned-transport follow-up warms all eight evaluations; the table records the warmup count. Final two-run comparisons are below.
Sage3 is the public NVFP4 attention implementation, distinct from unreleased VC/Nunchux attention.

| Configuration | Warmup evaluations | Denoising seconds |
|---|---:|---:|
| sp8-sol-int8_packed | 8 | 30.852 |
| sp8-sol-int8 | 1 | 32.725 |
| sp8-int8-fp8 | 1 | 34.150 |
| sp8-sage3-int8 | 1 | 34.193 |
| sp2-sol | 1 | 35.172 |
| tp2sp4-sol-int8_packed | 8 | 37.601 |
| sp2-sol-int8 | 1 | 39.700 |
| sp2-sol-int8_packed | 8 | 40.269 |
| sp2-sage3 | 1 | 41.273 |
| sp2-int8 | 1 | 43.190 |
| sp4-sol-int8 | 1 | 45.187 |
| sp4-sol-int8_packed | 8 | 45.343 |
| sp2-sage3-int8 | 1 | 45.711 |
| sp4-sage3-int8 | 1 | 48.046 |
| sp1-sol | 1 | 49.689 |
| sp8-int8 | 1 | 50.415 |
| tp2sp4-int8 | 1 | 58.081 |
| sp1-sage3 | 1 | 62.520 |
| sp1-int8 | 1 | 68.080 |

## Final warm repetitions

| Prompt | Repeat 1 s | Repeat 2 s | Median s | Peak allocated GB/GPU |
|---|---:|---:|---:|---:|
| Violinist | 30.852 | 30.728 | 30.790 | 21.673 |
| Watch-box dialogue | 30.867 | 30.757 | 30.812 | 21.673 |

The aligned combined-packet candidate measured 30.790 seconds versus 32.820 seconds for separate INT8 data/scale transfers. It won the SP8 transport comparison.
An initial unaligned packet layout was rejected after a 257.84 ms block result. The implementation now aligns every destination at a 256-byte boundary.
The eight-rank routing check passed bitwise comparisons against quantization after a BF16 exchange for both QKV and output-shaped tensors, including zeros. Combining packets changes transfer routing, not the INT8 quantizer.

The subsequent SP2, SP4 and TP2xSP4 sweep uses the same Sol attention, aligned INT8 transport and full eight-step warmup. Any screening challenger is rerun on both held-out prompts before changing the final selection.
The captured block profile with separate INT8 transfers spent about 81.8 ms (69% of reported GPU time) in four all-to-all operations. PCIe communication remains a major bottleneck. Profiler categories are not independent end-to-end latency components.

## Quality and repeatability

References use the same eight-step PDD adapter and seeds with BF16 weights/attention. They use two GPUs for serial layer placement and are quality references, not a parallel performance baseline.

| Prompt | PSNR dB | Mean SSIM | Video latent relative RMSE | Audio latent relative RMSE | Raw audio SNR dB |
|---|---:|---:|---:|---:|---:|
| Violinist | 13.609 | 0.5163 | 0.7534 | 0.5666 | 1.176 |
| Watch-box dialogue | 12.390 | 0.4733 | 0.7815 | 0.5459 | -1.671 |

Both outputs decode to finite 124x768x1344 video and 32 kHz stereo audio (2x165600 samples). Raw audio clipping fractions are zero.
Six sampled frames per clip were visually reviewed for scene/action coherence. This does not establish full motion, music, voice or lip-sync quality. Differences from BF16 are substantial; neither path is near-lossless.

Unprompted offline Whisper Small transcripts (expected words were not supplied to the recognizer):

- bf16: 'Look what I found!'; mono RMS gain 11.33 for recognition only.
- fastest_layout: 'Look what I found.'; mono RMS gain 15.88 for recognition only.

| Prompt | Same-seed repeat video latent relative RMSE | Audio relative RMSE |
|---|---:|---:|
| Violinist | 0.5494 | 0.2606 |
| Watch-box dialogue | 0.4629 | 0.2437 |

Fixed seeds do not guarantee identical outputs in the fused FP4 path. Repeat variation also occurred in the original SP1 implementation; its cause remains unisolated. Reference differences cannot be assigned solely to sparse attention or transport.

The captured block transport comparison measured 2.49% relative error for FP8 and 2.08% for INT8. **Both failed the unchanged legacy 2% criterion.** The explicit `--measure-only` option records these intentional lossy differences; it does not change the strict default. INT8 was preferred over FP8 for its lower error.

Calibration still uses the small original 50-step dataset. These two held-out prompts are an engineering check, not production calibration coverage or a perceptual equivalence study.

## Separate component latency

| Resident component | Warm median seconds |
|---|---:|
| text-3 | 0.215 |
| text-4 | 0.220 |
| video-decode | 13.060 |
| audio-decode | 0.061 |

Sequential component measurements with each component resident after its first call. Sum is not a measured end-to-end service latency; model loading, inter-process handoff and MP4 encoding are excluded.

## Verification and hardware

- All 16 converter, partition and PDD CUDA tests passed on RTX 5090.
- PDD tests cover SwiGLU adapter ordering, original/compressed AdaLN separation, both trained head schedules, and rank-224 fused adapter action against explicit linear algebra.
- Packed transport routing passed on eight ranks. Strict BF16 transport checks remain available.
- Python lint, import ordering, formatting, syntax and whitespace checks passed.
- Every recorded active endpoint sample was Gen4 x16; recorded endpoint/upstream AER counters did not increase.
- Model weights, generated clips and large raw evidence are external artifacts, not committed to the repository.

Source pins and SHA-256 manifests accompany the machine-readable run report. The selected launch command is in [PDD.md](PDD.md#run).
