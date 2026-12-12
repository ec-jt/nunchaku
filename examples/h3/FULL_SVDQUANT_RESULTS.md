# Full H3 PDD and decoder SVDQuant results — 2026-12-12

Full calibration is implemented and complete: **200 denoiser and 144 video
decoder projections** use native NVFP4 with rank-32 correction. On the matched
eight-RTX-5090 workload, warm latency to decoded video/audio falls from
**54.687 to 49.709 seconds**, a **9.10% reduction / 1.100x speedup**. MP4 export
brings those totals to 60.167 and 55.215 seconds.

The decoder is the strongest isolated result: about **2.19x faster**, with
42.89/48.30 dB PSNR against FP16 when decoding identical held-out latents.
The whole FP4 pipeline remains experimental: substantial same-seed variation
persists, and neither arm is near-lossless against the BF16 PDD reference.
Full calibration does not establish a universal quality improvement or
reproduce Nunchux's proprietary H3 engine.

## Matched experiment

- Server37, eight RTX 5090s, unchanged 400 W limits. During this benchmark,
  all eight endpoints were observed at **PCIe Gen4 x16 and 100% utilization**.
- 1344x768, 124 frames, 24 fps, stereo audio, eight PDD evaluations, CFG 1.
  Held-out conditioning indices 3/4, seeds 1003/1004. Calibration used only
  indices 0–2 at these dimensions and all eight steps.
- Resident SP8 denoiser; Sol attention for the first six steps and dense INT8
  for the last two; packed INT8 transport. `NCCL_P2P_LEVEL=SYS`, peer reads,
  one channel. No layer streaming or new layout claim.
- Baseline: 168 existing FP4 projections, 32 native FP6 projections in blocks
  1 and 31–37, original FP16 video decoder.
- Candidate: all 200 main projections freshly calibrated after merging PDD;
  144 calibrated video-decoder projections. No FP6 main projection remains.
  Norms, modulation, boundary projections, embeddings, decoder convolutions,
  attention and the audio decoder retain their configured precision.
- Run baseline then candidate, with all calibration workers stopped. Each arm
  has three complete requests for each prompt after a separate eight-step
  denoiser warmup. Drop the first full request per prompt: **four warm requests
  per arm**. This is a small engineering sample, not a confidence interval.
- Fresh text encoding, request-time transfers, denoising and both decoders
  are timed. CPU checkpoint construction/process startup and initial warmup
  are excluded. MP4 export is reported separately.

## Pipeline timing

| Measurement                                | Baseline seconds | Calibrated seconds | Baseline / calibrated |
| ------------------------------------------ | ---------------: | -----------------: | --------------------: |
| Denoising                                  |           30.215 |             29.778 |                1.015x |
| Video decoder stage, including GPU loading |           13.268 |              6.254 |                2.121x |
| Complete decoded video/audio               |           54.687 |             49.709 |                1.100x |
| Complete MP4                               |           60.167 |             55.215 |                1.090x |

All rows are medians of the four retained requests. Medians of individual
stages need not sum to the median request wall time. Pipeline peak allocated
memory on GPU zero falls from **31.436 to 30.198 GB** (decimal GB, not total
device usage).

| Per-prompt warm median        | Baseline denoise | Candidate denoise | Baseline decoded AV | Candidate decoded AV |
| ----------------------------- | ---------------: | ----------------: | ------------------: | -------------------: |
| Violinist, seed 1003          |           30.209 |            29.778 |              55.774 |               50.489 |
| Watch-box dialogue, seed 1004 |           30.220 |            29.730 |              53.875 |               49.144 |

The decoder-stage saving is about 7.01 s, but it is partly offset elsewhere.
Text encoding/loading medians are 4.182 / 5.949 s; encoder/prior-VAE offload
and cleanup are 5.494 / 6.295 s. The benchmark records these costs rather than
subtracting them or replacing them with isolated resident timings. Their
change has not been separately attributed.

Denoising saves only 0.438 s. The prior profile attributed roughly 22.78 s of
its 30.5-second traced invocation to NCCL exchanges and peer waiting; see
[PIPELINE_PROFILE.md](PIPELINE_PROFILE.md). That is prior-profile evidence,
not a fresh trace of this candidate. It explains why eliminating the remaining
FP6 projections is not enough to approach Nunchux's end-to-end claim.

## Decoder isolation

Both precisions decode the **same baseline repeat-one latent files**. Each
case has an untimed warmup followed by three synchronized timed calls. Hooks
confirm all 144 quantized layers execute 56 times during each FP4 warmup.

| Held-out latent               | FP16 median seconds | FP4 median seconds | Pixel PSNR dB | Mean SSIM | Minimum frame SSIM |
| ----------------------------- | ------------------: | -----------------: | ------------: | --------: | -----------------: |
| Violinist, seed 1003          |              13.266 |              6.063 |        42.892 |   0.99080 |            0.98778 |
| Watch-box dialogue, seed 1004 |              13.306 |              6.077 |        48.296 |   0.99455 |            0.99093 |

The means of the per-prompt latency medians are 13.286 / 6.070 s (2.189x).
Peak allocated memory is **5.943 / 2.605 GB**, a 56.2% reduction. Image metrics
cover all 124 uint8 frames per clip with the same 11x11 Gaussian SSIM definition
used by `compare_outputs.py`. These metrics isolate decoder error; they are
not full-pipeline similarity scores or a broad perceptual acceptance test.

A separate correctness run decoded the BF16 PDD violin latents at 45.409 dB
PSNR. That different latent input explains its different score. It ran during
calibration and supplies no latency measurement.

## Whole-pipeline reference differences

Both arms are compared to existing BF16 PDD references with matching prompts,
seeds, dimensions, adapter hashes and schedules. BF16 attention and the
reference execution differ from our accelerated path, so these are total
reference differences, not an isolated quantization ablation. The reviewed
samples are the predefined repeat-one outputs; no best-looking run is selected.

| Arm        | Prompt             | Pixel PSNR dB | Mean SSIM | Video latent relative RMSE | Raw audio SNR dB |
| ---------- | ------------------ | ------------: | --------: | -------------------------: | ---------------: |
| Baseline   | Violinist          |        13.493 |   0.51303 |                    0.74876 |            1.606 |
| Calibrated | Violinist          |        12.523 |   0.48408 |                    0.82030 |           -0.109 |
| Baseline   | Watch-box dialogue |        12.473 |   0.48606 |                    0.78797 |           -2.480 |
| Calibrated | Watch-box dialogue |        13.071 |   0.53730 |                    0.72096 |           -0.202 |

Calibration is worse on some reference-similarity measurements and better on
others. Given the large repeat variation, two clips do not establish a causal
quality ranking. Their approximately 12–13 dB full-video scores must not be
confused with the decoder-only 43–48 dB result.

Representative frames across both clips show coherent subjects and requested
actions: the blue-dressed violinist and the man opening a box followed by a
pocket-watch close-up. Camera framing and details differ from the reference.
This sampled-frame review does not establish continuous-motion or lip-sync
equivalence.

All four reviewed audio arrays are finite stereo, 165,600 samples/channel at
32 kHz, with zero samples outside [-1,1]. Offline Whisper Small, without the
expected text, transcribes baseline **“Look what I found.”** and calibrated
**“Look what I found!”**. ASR uses stereo averaging, 16 kHz resampling and RMS
normalization to 0.1 (gains 12.65 / 11.10). This checks retained words only.
Audio listening was unavailable in this session; voice/music quality and
audiovisual synchronization remain unaccepted. Reviewable MP4/WAV files are
preserved with the experiment.

## Repeatability and recommendation

| Adjacent-repeat latent relative RMSE, range over both prompts |    Baseline |  Calibrated |
| ------------------------------------------------------------- | ----------: | ----------: |
| Video                                                         | 0.561–0.625 | 0.398–0.605 |
| Audio                                                         | 0.172–0.257 | 0.210–0.487 |

Fixed seeds do not yield identical outputs in either FP4 path. Full calibration
does not fix this issue. The cause remains unisolated; the upstream deterministic
low-rank reduction proposal is a diagnostic lead, not an established remedy.
Do not promote this as a deterministic or near-lossless service.

The calibrated SP8 arm is the **fastest of these two measured full-pipeline
arms** and remains available for experimentation. The decoder has the clearest
independent evidence for adoption. Keep the existing hybrid denoiser available;
the combination of that denoiser with the new decoder was not separately timed
here. No claim is made that SP8 remains globally optimal after every future
model or residency change.

Next latency work should target communication and component staging. Next
quality work should isolate repeatability and expand held-out coverage.
[Related-author research](AUTHOR_RESEARCH.md) records DeltaQuant's dynamic
video-activation decomposition, FourTune's quantized distillation, public VC
code and streaming/decoder scheduling. These are separate research candidates,
not techniques implemented by this calibration or confirmed in private H3.
The [active plan](PLAN.md) tracks those decisions and open limits.

## Validation and reproducibility

- Implementation commit: `44b51136910982450dc8f16af2912c78375d1715` on
  `codex/h3-full-svdquant-calibration`, based on `6e9ebb3`.
- Five targeted calibration/runtime tests passed after the accumulator-scale
  fix; the two FP16/BF16 calibration tests also passed with added early-format
  reload coverage. Native packing was independently checked for every layer;
  maximum relative error was 0.00718 denoiser / 0.00321 decoder.
- All layers evaluated 39 smoothing candidates; low-rank refinement stopped
  within 43 denoiser / 41 decoder iterations. This is the published search and
  refinement algorithm adapted to H3, with three calibration prompts and
  256 sampled rows per invocation, not the original FLUX dataset coverage.
- A real FP16 overflow was fixed by applying global weight scale to the FP32
  accumulator before FP16 conversion. Non-finite/packing validation remained
  enabled; no rejected layer or lowered threshold was substituted into results.
- Python format/lint/syntax, shell syntax and whitespace checks passed for the
  implementation. Full-resolution decoder and both pipeline integrations passed.
- DeepCompressor `69f3473f5e1c1504bae35cc50c7858ef900a9b17`; ComfyUI
  `9e5ee761936faf42fea4fe90de5021e26c26caba`; Torch 2.11.0+cu130, CUDA compiler
  13.3, driver 615.78.08. No Torch, clock or power-limit replacement.

The [machine-readable report](FULL_SVDQUANT_RESULTS.json) records exact source,
adapter, conditioning and manifest hashes, all request medians, repeat errors,
decoder timings and quality measurements. Model weights remain on server37:

- `/mnt/nvme0/h3-svdquant-20261211/models/h3-pdd-full-svdq-r32`
- `/mnt/nvme0/h3-svdquant-20261211/models/h3-decoder-full-svdq-r32`

Detailed evidence is under
`/mnt/nvme0/h3-svdquant-20261211/artifacts/full-svdquant/`: `benchmark-baseline`,
`benchmark-calibrated`, `decoder-benchmark`, `quality-*.json`, `provenance.json`,
`audio-sanity.json`, `dialogue-asr.json`, `pcie-under-benchmark.json`, calibration
captures/logs and each `*-preview` folder. The serial runner completed normally.
Selected JSON and four review MP4s are also copied to the local workspace's
`artifacts/full-svdquant` directory. See [FULL_SVDQUANT.md](FULL_SVDQUANT.md) for
the calibration and benchmark commands.
