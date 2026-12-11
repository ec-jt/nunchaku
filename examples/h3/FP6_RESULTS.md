# Native H3 W6A6 on RTX 5090 — 2026-12-11

The selected latency path is **FP4 with native FP6 replacements for all 32 large BF16 fallback projections**, using SP8. Averaging the two prompt medians gives **30.338 s** denoising versus **30.874 s** for the fresh FP4/BF16 control: **1.74% less time**.

Replacing all 200 main projections with FP6 is slower. FP6 is useful here for the sensitive dense BF16 projections, while existing FP4 kernels remain faster for the bulk of the model.

These are denoising measurements, not end-to-end video-generation latency. Model loading, text encoding/refinement, video/audio VAE decoding and MP4 encoding are excluded. See [FP6.md](FP6.md) for conversion, build dependencies and the selected launch command.

## Matched workload

- Eight RTX 5090s on server37, PCIe Gen4 x16 endpoints, no NVLink; adjacent PIX TP pairs share a Switchtec.
- Existing 400 W power limits were retained on all GPUs; driver 615.78.08. No clock or power settings changed.
- 1344x768, 124 frames, stereo audio, eight trained PDD evaluations, CFG 1; seeds 1003/1004.
- Identical Sol-first-six / dense-INT8-last-two attention and aligned `int8_packed` transport.
- Native E2M3 W6A6, group-32 E8M0 scales, PR59 rounded-maximum exponent policy; alpha-0.5 channel smoothing.
- FP6 uses premerged PDD weights and rank zero. Existing FP4 projections keep their SVD/PDD correction branches.
- Resident models, no layer streaming. SYS peer reads and one NCCL channel. Full eight-step warmup before timed samples.
- Three timed repetitions on each of two held-out prompts. GPU experiments ran sequentially.

## Final warm measurements

| Recipe                   | Prompt             | Repeats (s)            | Median (s) | Peak allocated GB/rank |
| ------------------------ | ------------------ | ---------------------- | ---------: | ---------------------: |
| FP4 + BF16 fallback      | Violinist          | 30.941, 30.793, 30.968 |     30.941 |                 21.673 |
| FP4 + BF16 fallback      | Watch-box dialogue | 30.786, 30.923, 30.807 |     30.807 |                 21.673 |
| FP4 + FP6 fallback       | Violinist          | 30.231, 30.403, 30.271 |     30.271 |                 17.916 |
| FP4 + FP6 fallback       | Watch-box dialogue | 30.404, 30.258, 30.425 |     30.404 |                 17.916 |
| All main projections FP6 | Violinist          | 32.171, 32.135, 32.068 |     32.135 |                 20.357 |
| All main projections FP6 | Watch-box dialogue | 32.184, 32.054, 32.178 |     32.178 |                 20.357 |

Peak memory is PyTorch allocated memory, not total device usage. The hybrid has 168 FP4 and 32 FP6 main projections; all-FP6 has 200 FP6 projections. Neither has a dense BF16 fallback projection. BF16 activation boundaries, correction branches in retained FP4 modules, conditioning and other non-quantized components remain.

## Layout screening

Each screening row is one timed violinist clip after a complete eight-step warmup. The fastest layout of each recipe was rerun above.

| Recipe/layout        | Denoising (s) | Peak allocated GB/rank |
| -------------------- | ------------: | ---------------------: |
| fp6-r0-hybrid-sp8    |        30.308 |                 17.916 |
| fp6-r0-all-sp8       |        32.139 |                 20.357 |
| fp6-r0-hybrid-tp2sp4 |        37.422 |                 11.803 |
| fp6-r0-all-tp2sp4    |        39.203 |                 12.955 |
| fp6-r0-hybrid-sp2    |        43.646 |                 24.646 |
| fp6-r0-all-sp4       |        47.786 |                 22.600 |
| fp6-r0-all-sp2       |        50.424 |                 27.088 |
| fp6-r0-all-sp1       |        58.719 |                 21.839 |

## Why the gain is modest

On the 32 captured fallback inputs, the sum of per-projection median latency is 144.433 ms for BF16, 35.727 ms for FP4, and 77.029 ms for native FP6, including dynamic activation quantization. These are isolated projection measurements, not a clip timer.

The measured FP6 kernels are 1.88x faster than BF16 and 2.16x slower than FP4. Extrapolating the fallback-only saving over eight evaluations gives 0.539 s, close to the observed clip gain. FP6 does not reduce attention or SP communication. Earlier profiling of this pipeline found substantial PCIe all-to-all time; the current layout results do not support switching to fewer GPUs or TP2xSP4.

The cooperative and ping-pong schedules were screened on the same inputs. Ping-pong was selected. Disassembly confirms native `QMMA.SF.16832.F32.E2M3.E2M3.E8` instructions, with FP32 accumulation. The decoder used for numerical validation is absent from the inference path.

## Paired decoded differences

The BF16 reference uses the identical eight-step PDD adapter, seeds and dimensions. Its weights and attention are BF16. These metrics measure reference similarity, not absolute perceptual quality. The FP4 path has substantial same-seed variation, so differences cannot be attributed only to the fallback precision.

| Recipe                   | Prompt             | PSNR dB | Mean SSIM | Video latent relative RMSE | Raw audio SNR dB |
| ------------------------ | ------------------ | ------: | --------: | -------------------------: | ---------------: |
| FP4 + BF16 fallback      | Violinist          |  14.189 |    0.5218 |                     0.7148 |            1.203 |
| FP4 + BF16 fallback      | Watch-box dialogue |  12.450 |    0.4790 |                     0.7992 |           -1.948 |
| FP4 + FP6 fallback       | Violinist          |  14.161 |    0.5244 |                     0.7232 |            1.212 |
| FP4 + FP6 fallback       | Watch-box dialogue |  12.913 |    0.5111 |                     0.7272 |           -2.178 |
| All main projections FP6 | Violinist          |  13.052 |    0.5017 |                     0.7989 |            3.740 |
| All main projections FP6 | Watch-box dialogue |  13.935 |    0.5678 |                     0.6670 |           -2.281 |

All six decoded candidates contain finite 124x768x1344 video and 32 kHz stereo audio. Contact-sheet review covers six frames per clip; it does not establish full motion, music, voice or lip-sync quality. The generated MP4/WAV files accompany the external evidence packet.

Offline Whisper Small checked dialogue without receiving the expected words:

- bf16: ' Look what I found!'
- fp4: ' Look what I found.'
- hybrid: ' Look what I found.'
- all: ' Look what I found.'

## Same-seed repeat variation

Relative latent RMSE of repetitions two and three against repetition one:

| Recipe                   | Prompt             | Video            | Audio            |
| ------------------------ | ------------------ | ---------------- | ---------------- |
| FP4 + BF16 fallback      | Violinist          | 0.58013, 0.54983 | 0.29072, 0.19022 |
| FP4 + BF16 fallback      | Watch-box dialogue | 0.44729, 0.6424  | 0.18375, 0.20933 |
| FP4 + FP6 fallback       | Violinist          | 0.54031, 0.52147 | 0.2215, 0.21841  |
| FP4 + FP6 fallback       | Watch-box dialogue | 0.4187, 0.46498  | 0.19706, 0.22456 |
| All main projections FP6 | Violinist          | 0, 0             | 0, 0             |
| All main projections FP6 | Watch-box dialogue | 0, 0             | 0, 0             |

## Verification and limits

- All 26 native FP6, FP4 converter/partition and PDD CUDA tests passed on RTX 5090.
- Independent quantization/GEMM references, non-default streams, repeatability and packed TP selection passed.
- Python lint, import order, formatting, syntax, C++/CUDA formatting and whitespace checks passed.
- Every recorded active endpoint sample was Gen4 x16; endpoint/upstream AER counters did not increase.
- The calibration is still the small original 50-step set. Two held-out prompts are an engineering check, not a production quality study.
- All-FP6 also changes PDD representation and removes the rank-32 correction; this is not an isolated bit-width comparison.
- This implements the public FP6 numerical proposal on SM120, not Nunchux's private H3 optimizer or its reported end-to-end latency.

Weights, clips and detailed evidence remain external. The machine-readable report includes source pins, checkpoint and calibration hashes, full timings, environment settings, numerical differences and PCIe telemetry.
