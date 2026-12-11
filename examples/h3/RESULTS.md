# H3 SVDQuant-style FP4 experiment — 2026-12-11

This experiment adds a working H3 conversion and inference path to Nunchaku.
It does not reproduce the unpublished Nunchux real-time recipe.

This document records the original 50-step controls. See the subsequent
[eight-step PDD results](PDD_RESULTS.md) for the distilled adapter, fast
attention, compressed transport and updated layout comparisons.

## Configuration and boundaries

- Eight desktop RTX 5090 GPUs, PCIe Gen4 x16 at each endpoint under simultaneous DMA and model load. Pairs share upstream Gen4 x16 links; there is no NVLink.
- Implementation commit: `d396c85784cfd2d62c570aab46aaa72f0dc3bd3a`.
- Python 3.10, PyTorch 2.11.0+cu130, CUDA compiler 13.3, NCCL 2.28.9.
- Source: the pinned **pruned FL2VA** BF16 checkpoint in [README](README.md), not NVIDIA's T2VA ModelOpt checkpoint.
- Three calibration prompts, 512x288, 39 frames, 50 steps; activation maxima from steps 0, 25 and 49. Two different prompts are held out.
- Held-out workload: 1344x768, 124 frames at 24 fps, stereo audio, 50 Euler steps, CFG 1, video/audio shifts 12/3.
- The same cached conditioning from an existing quantized Qwen3-VL encoder is used in every arm. This is not an all-BF16 text-to-video baseline.
- BF16 attention, native H3 norms/AdaLN/heads and identical video/audio VAEs are retained. Sampling steps are unchanged.
- Denoising latency excludes loading, compilation before the sampler, text encoding, decoding and export. The initial runs include first-sample in-loop warmup; the matched layout follow-up uses explicit warmup. No full-generation or real-time latency claim is made.

## Compression and matched block measurements

The all-FP4 converted transformer checkpoint is **12,839,410,352 bytes**, versus
**40,225,724,176 bytes** for its source (3.13x smaller). The mixed variant uses
additional original BF16 weights for blocks 1 and 31-37, so its memory use is
higher than the all-FP4 checkpoint size.

Measured on held-out full-resolution inputs (37,749 packed tokens), one GPU:

| Block | BF16 block ms | SVD-style FP4 block ms | Speedup | Plain FP4 relative RMSE | SVD-style FP4 relative RMSE |
|---|---:|---:|---:|---:|---:|
| 0 | 377.28 | 249.84 | 1.51x | 0.0387 | 0.0401 |
| 24 | 386.87 | 253.58 | 1.53x | 0.0347 | 0.0335 |
| 49 | 389.89 | 252.12 | 1.55x | 0.0760 | 0.0719 |

The four large linear operations accelerate by 3.49-5.05x, but unchanged
attention limits whole-block gains. The rank-32 branch gives modest error
reductions in most measured blocks and is **not consistently better than the
plain-FP4 control**. Both controls include the activation-range protection
needed by H3's large post-SwiGLU activations.

## First held-out clip: sensitivity ablation

Both four-GPU variants use identical quantized weights outside the retained
BF16 blocks. They ran concurrently on disjoint GPU sets, so these runs are
quality checks, not clean scaling measurements.

| Variant | Video PSNR dB | Mean SSIM | Video latent relative RMSE | Audio latent relative RMSE | Raw audio SNR dB |
|---|---:|---:|---:|---:|---:|
| All 50 blocks FP4 + rank 32 | 11.712 | 0.4373 | 0.9206 | 0.6213 | 1.370 |
| Keep blocks 1, 31-37 BF16 | 12.072 | 0.4490 | 0.9016 | 0.5645 | 1.700 |

The decoded contact sheets show coherent violinist scenes with substantially
different appearance and composition from the BF16 sample. The mixed version
is somewhat closer to the reference. These are reference-similarity metrics,
not absolute perceptual quality scores. Raw audio was measured before playback
normalization. Audio perceptual equivalence has not been established.

## Eight-GPU block transport measurements

Dedicated, synchronized warm measurements of the same full-resolution FP4
block, with five repeats after two warmups:

| Transport settings | Median block ms |
|---|---:|
| Default NCCL | 178.85 |
| SYS peer reads, 2 channels | 139.53 |
| SYS peer reads, 8 channels | 146.18 |

The default rank-0 profile spends 132.7 ms in two attention all-to-all calls
and 24.5 ms in BF16 FlashAttention; communication is approximately 82% of
that profile's GPU time. Profiler categories overlap and must not be added
as independent latency components. The direct-peer setting improves measured
block latency by about 22%, but communication remains the main cost.

The NCCL copy-engine option stalled before returning a block result and was
stopped. It is excluded from the selected configuration. No driver resets,
power changes or system-wide NCCL configuration changes were made.

The initial selected settings were process-local experimental settings, not defaults:

```sh
NCCL_P2P_LEVEL=SYS NCCL_P2P_READ_ENABLE=1 \
NCCL_MIN_NCHANNELS=2 NCCL_MAX_NCHANNELS=2 \
torchrun --standalone --nproc-per-node=8 examples/h3/runtime.py generate \
  --sequence-parallel --comfy "$COMFY" --checkpoint "$BF16" \
  --quant-dir "$RUN/fp4-r32" --conditioning "$RUN/conditioning.pt" \
  --output "$RUN/fp4-mixed-sp8" --keep-bf16-blocks 1,31,32,33,34,35,36,37 \
  --indices 3,4 --width 1344 --height 768 --frames 124 --steps 50
```

See [NCCL's environment documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)
and [peer-transport implementation](https://github.com/NVIDIA/nccl/blob/master/src/transport/p2p.cc)
for the controls. Logs confirmed `P2P/CUMEM/read` for the selected transport.

## Complete eight-GPU inference

Both held-out clips completed successfully with the selected mixed-precision
configuration and SYS peer reads with two channels. No other GPU jobs ran
during these timed samples.

| Held-out prompt | Seed | Denoise seconds | Peak PyTorch allocation per GPU |
|---|---:|---:|---:|
| Violinist in courtyard | 1003 | 359.803 | 19.395 GB |
| Man opening a watch box | 1004 | 358.204 | 19.395 GB |

These are approximately **six minutes of denoising for a 5.17-second clip**.
They are not real-time, and they exclude encoding/decoding/export. The first
sample includes its first in-loop warmup; the second follows in the same
loaded process. No fewer-step or distilled adapter was used.

All eight endpoint links were observed at Gen4 x16 during the workload.
The recorded endpoint/upstream PCIe correctable, nonfatal and fatal AER
counters showed no changes across the complete two-sample run.

## Decoded eight-GPU quality checks

| Held-out prompt | Video PSNR dB | Mean SSIM | Video latent relative RMSE | Audio latent relative RMSE | Raw audio SNR dB |
|---|---:|---:|---:|---:|---:|
| Violinist | 12.070 | 0.4634 | 0.8755 | 0.6297 | 1.233 |
| Watch-box dialogue | 13.189 | 0.5025 | 0.7042 | 0.3272 | 0.423 |

Both samples decode to finite 124-frame videos and stereo audio, with no raw
audio samples outside [-1, 1]. These differences are substantial; neither
sample is near-lossless relative to BF16. Six evenly spaced frames per final
clip were visually inspected: the requested scenes and actions are present,
with changed framing, appearance and object details. This is not a full
subjective assessment of motion or audiovisual synchronization.

An unprompted local [Whisper Small](https://huggingface.co/openai/whisper-small)
check transcribed **“Look what I found.”** from both the BF16 and FP4 dialogue
clips. For ASR only, stereo was averaged to mono, resampled to 16 kHz and
scaled toward RMS 0.1 (gains 12.55 and 19.21). The expected words were not
provided to the recognizer. This supports retention of the requested words;
it does not establish voice, music, perceptual-audio or lip-sync equivalence.

## Validation and limits

- All six converter/kernel tests passed on RTX 5090, including an independent unpacked FP4 reference, checkpoint reload, large-activation range protection and token-shard consistency.
- Ruff checks, import ordering, Black formatting and Python syntax checks passed.
- Synthetic sequence-parallel attention checks passed for two and eight GPUs; the eight-GPU relative error was about 0.32%.
- A real full-resolution block passed four- and eight-GPU comparisons against single-GPU execution, with approximately 0.23-0.31% relative error.
- Different attention/GEMM tilings are not bit-identical. A two-step smoke sample amplified these differences substantially, so it was not used as a quality or performance result.
- The BF16 whole-model references use serial layer placement across two GPUs for capacity. They are not a matched parallel speed baseline, and their approximately 983-1005 second denoising times must not be used to claim an eight-GPU FP4 speedup.
- The calibration set and two held-out prompts support an engineering proof of concept, not a production quality certification or a claim of equivalence to official SVDQuant/ModelOpt recipes.

## Matched single-clip layout follow-up

Implementation: `08221f44f11c00776dc5c42f301b6095ad7f584f`.
All layouts use the same mixed FP4/BF16 weights, cached conditioning, prompt 3,
seed 1003, 1344x768 resolution, 124 frames, CFG 1 and 50 Euler steps. Two
warmup steps use the **50-step sigma grid** before two complete timed clips.
Layouts run sequentially, without competing GPU work. These are warmed
**denoising** timings; loading, text encoding, decoding and export are excluded.

| Layout | GPUs | Run 1 seconds | Run 2 seconds | Median seconds | Peak allocated GB/GPU |
|---|---:|---:|---:|---:|---:|
| SP1 | 1 | 698.679 | 695.574 | 697.126 | 20.386 |
| SP2 | 2 | 416.755 | 415.122 | 415.939 | 22.019 |
| TP2 x SP4 | 8 | 398.858 | 398.769 | 398.814 | 11.619 |
| SP8 control, selected | 8 | 352.655 | 352.532 | **352.594** | 19.395 |

SP1 and SP2 retain the whole mixed model on each GPU. TP2 shards the main
block projections across each adjacent PIX pair: `[0,1]`, `[2,3]`, `[4,5]`,
`[6,7]`. Its SP groups are `[0,2,4,6]` and `[1,3,5,7]`. No layout streams
weights between CPU and GPU during denoising.

SP2 uses SYS peer reads with eight NCCL channels, selected from two, four
and eight channels. TP2 x SP4 uses SYS peer reads with two channels; its
warm block-0 medians were 152.77, 162.28 and 169.62 ms at two, four and eight
channels respectively. TP provides a substantial memory reduction, but its
extra within-pair reductions limit latency gains.

### TP numerical validation

The packed partitioner preserves FP4 codes, microscale bytes, channel scales,
smoothing and low-rank factors without requantization. All 11 converter and
partition tests passed, including independent direct packing and fused CUDA
linear checks.

The initial TP implementation rounded the low-rank hidden state independently
on each rank and failed the unchanged 2% real-block threshold at 2.20% error.
Summing those small FP32 states before the fused up projection reduced block-0
relative error to 1.50%. Full-resolution FP4 blocks 24 and 49 measured 0.66%
and 1.36%; smaller captured BF16 fallback blocks 1 and 31 measured 0.30% and
0.38%. These checks establish a working sharding implementation, not
bit-identical samples across layouts.

A representative TP block profile still spent about 115 ms in attention
all-to-all communication, 12 ms in reductions and 25 ms in BF16 attention.
The small FP32 low-rank reductions accounted for about 0.24 ms of that profile.
MLP token chunking can cause more than one FFN reduction per block. Profiler
categories overlap; these values are not independent wall-clock components.

### Selected layout and transport

**SP8 has the lowest measured single-clip latency.** Its two-run median is
1.98x faster than SP1, with 15.2% lower latency than SP2 and 11.6% lower latency
than TP2 x SP4. The final configuration uses `NCCL_P2P_LEVEL=SYS`,
`NCCL_P2P_READ_ENABLE=1`, and one channel (`NCCL_MIN_NCHANNELS=1` and
`NCCL_MAX_NCHANNELS=1`). TP2 remains available for its lower memory footprint.

The dedicated SP8 block-0 sweep used the same input and weights:

| SYS transport | Channels | Median block ms |
|---|---:|---:|
| Peer reads | 1 | **136.36** |
| Peer reads | 2 | 138.15 |
| Peer reads | 4 | 141.50 |
| Peer reads | 8 | 146.23 |
| Peer writes | 2 | 427.14 |
| Peer writes | 4 | 418.87 |
| Peer writes | 8 | 423.05 |

All seven SP8 transport variants passed the existing real-block correctness
threshold. Peer writes were substantially slower on this host, so they were
excluded. The one-channel setting is specific to these measured PCIe links
and workload, not a recommended global NCCL default.

### Fixed-seed repeatability limitation

Identical seeds do **not** reproduce identical outputs in the current path.
Between the two repetitions, video/audio latent relative RMSE was
0.831/0.500 for SP1, 0.811/0.575 for SP2, 0.814/0.504 for TP2 x SP4 and
0.476/0.352 for SP8. This occurs even without distributed communication;
the source of the variation has not been isolated. It does not invalidate
the latency comparison, but it prevents attributing all output differences
to the parallel layout. This remains an experimental, lossy inference path.

### Final decoded outputs and hardware checks

The selected SP8 configuration generated the second held-out prompt (seed
1004, watch-box dialogue) in **352.396 seconds**. All four layouts and that
additional clip decoded to finite 124-frame, 1344x768 video and 32 kHz stereo
audio. Raw audio clipping fractions were zero.

The second repetition of each layout was compared with the same BF16 reference:

| Violin clip layout | Video PSNR dB | Mean SSIM | Raw audio SNR dB |
|---|---:|---:|---:|
| SP1 | 12.450 | 0.4691 | 1.462 |
| SP2 | 12.236 | 0.4671 | 0.991 |
| TP2 x SP4 | 11.183 | 0.3897 | 3.118 |
| SP8, selected | 12.146 | 0.4635 | 1.115 |

SP8 versus SP1 measured 17.260 dB PSNR and 0.6294 SSIM. These differences
include the repeat variation described above; they do not isolate the effect
of changing layouts. The selected dialogue clip measured 13.465 dB PSNR and
0.5191 SSIM against its BF16 reference. None of these results is near-lossless.

Six evenly spaced frames from each layout and the final dialogue clip were
visually inspected. The requested violinist/courtyard and watch-box actions
are present, with changes in framing, appearance and object details. This
review does not establish full-motion, perceptual-audio or lip-sync equivalence.
Unprompted offline Whisper Small recovered **“Look what I found.”** from both
the BF16 reference and the final SP8 dialogue. ASR-only RMS normalization used
gains 12.55 and 15.32; the expected text was not supplied to the recognizer.

Every recorded active GPU endpoint sample during the monitored comparison
phases was Gen4 x16. No recorded endpoint or upstream correctable, nonfatal or
fatal PCIe AER counters increased. The monitors cover SP2, TP and SP8; the
initial SP1 timing completed before this follow-up monitor started. All GPU
processes released their contexts after validation.
