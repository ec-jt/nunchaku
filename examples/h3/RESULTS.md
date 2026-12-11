# H3 SVDQuant-style FP4 experiment — 2026-12-11

This experiment adds a working H3 conversion and inference path to Nunchaku.
It does not reproduce the unpublished Nunchux real-time recipe.

## Configuration and boundaries

- Eight desktop RTX 5090 GPUs, PCIe Gen4 x16 at each endpoint under simultaneous DMA and model load. Pairs share upstream Gen4 x16 links; there is no NVLink.
- Implementation commit: `d396c85784cfd2d62c570aab46aaa72f0dc3bd3a`.
- Python 3.10, PyTorch 2.11.0+cu130, CUDA compiler 13.3, NCCL 2.28.9.
- Source: the pinned **pruned FL2VA** BF16 checkpoint in [README](README.md), not NVIDIA's T2VA ModelOpt checkpoint.
- Three calibration prompts, 512x288, 39 frames, 50 steps; activation maxima from steps 0, 25 and 49. Two different prompts are held out.
- Held-out workload: 1344x768, 124 frames at 24 fps, stereo audio, 50 Euler steps, CFG 1, video/audio shifts 12/3.
- The same cached conditioning from an existing quantized Qwen3-VL encoder is used in every arm. This is not an all-BF16 text-to-video baseline.
- BF16 attention, native H3 norms/AdaLN/heads and identical video/audio VAEs are retained. Sampling steps are unchanged.
- Denoising latency excludes loading, compilation before the sampler, text encoding, decoding and export. First-sample in-loop warmup is included. No full-generation or real-time latency claim is made.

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

The selected settings are process-local experimental settings, not defaults:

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
