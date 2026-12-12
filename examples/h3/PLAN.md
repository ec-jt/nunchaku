# H3 on eight RTX 5090s — active plan

## Hard requirement: retain both reference modes

User clarified on 2026-12-12 that **dedicated MiniMax Ref2VA and VDN's
FL2VA-based Ref2VA-like mode must both remain available**. Evaluate VDN at
the existing eight-evaluation budget. Do not substitute the FourTune four-step
pilot for this work, conflate the two reference modes, or apply FL2VA adapters
to the dedicated Ref2VA checkpoint without validation.

The dedicated INT8 checkpoint is present on the server. Current Nunchaku timing
and quality fixtures are T2VA-only, so reference compatibility is an outstanding
gate. Pinned research, assembly constraints and the separate validation matrix
are in [the VDN/reference plan](VDN_REFERENCE_PLAN.md).

- [x] Inspect the released architecture, SM120 paths, reference conditioning,
  adapter merge order, memory requirements and Ulysses communication.
- [x] Locate the existing dedicated Ref2VA checkpoint; preserve it and its route.
- [ ] Validate both reference modes independently before adopting an optimized
  reference path. Retain each model's supported sampling schedule.
- [ ] Benchmark VDN at eight evaluations on the same workload, then calibrate
  the correct merged VDN model for FP4 and compare suitable layouts.

## Active follow-up: DeltaQuant, FourTune and VC

Authorized 2026-12-12 after the completed calibration comparison. Development
branch: `codex/h3-delta-fourtune-vc`, based on `afe89e5`, published as
[draft PR #5](https://github.com/ec-jt/nunchaku/pull/5), stacked on PR #4.
Preserve the calibrated eight-step baseline and its model artifacts.

- [x] Recheck public sources: DeltaQuant code link remains a placeholder;
  FourTune has no verified released H3 implementation; public FlashInfer VC
  supports SM100/SM103, not SM120.
- [x] Implement DeltaQuant video-cube decomposition and native GPU reduction,
  quantization, residual packing, low-rank packing and output restoration.
  Native FP4, FP6 and FP8 core options are benchmarked on real H3 captures.
  Global sequence-shard cube sharing is unsupported; do not enable shard-local
  cubes as a substitute. The paper's fused core-accumulation GEMM is not reproduced.
- [x] Implement SM120 VC ExpCast-FP4, quantized probability normalization,
  V-mean restoration, video-only grouping and first-quarter smoothing.
  Native V gather/mean/FP4 transpose packing matches Sage3's packed bytes.
- [x] Implement FourTune-style frozen transposable 16x16-scaled residuals,
  frozen stabilizers, trainable LoRA and native FP4 forward/input-gradient GEMMs.
  Two H3 QKV layers each completed 128 optimizer steps with lower held-out error.
- [ ] Finish the full-resolution 8-to-4 progressive-distillation pilot, its
  held-out evaluation and export validation. This objective is independent of
  the paper's FLUX pi-Flow experiment, and three training prompts are not
  sufficient to establish production video/audio quality.
- [ ] Compare the declared student on SP1/SP2/SP8 with the eight-step baseline
  and a matched four-step control without trained LoRA. Keep the final two
  evaluations dense in every Sol arm. Measure full pipeline on the fastest layout.
- [ ] Decode and inspect held-out clips/audio, record repeat variation and
  keep candidates experimental when quality or latency gates fail.
- [ ] Publish final code, evidence and updated recommendation in PR #5.

### Execution checkpoint: 2026-12-12

Implementation scope, source pins and reproduction commands:
[DeltaQuant/FourTune/VC notes](DELTA_FOURTUNE_VC.md).
Artifacts: `/mnt/nvme0/h3-svdquant-20261211/artifacts/delta-fourtune-vc`.

- **Tests:** 14 quantization/training building-block tests, six VC tests and
  one differentiable H3 block equivalence/backward test pass on SM120.
- **DeltaQuant:** eight full-resolution H3 QKV captures, prompts 0/3, steps
  0/7, blocks 0/36. Median case times: baseline FP4 13.29 ms, native FP4 core
  17.26 ms, native FP6 core 18.27 ms, native FP8 core 24.47 ms. Mean relative
  errors: 6.07%, 6.08%, 5.26%, 5.20%. No latency win over existing FP4.
  FP6 cores require additional packed W6 weights; the full-token residual stays
  FP4. An earlier low-rank packing bug is fixed and covered by regression;
  `linear-operators-invalid-lora-layout.jsonl` is retained only as invalid evidence.
- **VC:** v2 reduced ~90 ms to ~20 ms, still slower than INT8 (~10.24 ms)
  and Sage3 (~8.45 ms). v3 adds direct probability encoding/mass reduction,
  skips unnecessary mean restoration and uses native V preparation. Six tests
  pass; uncontended v3 timing is pending. Builds are preserved at
  `work/h3-vc-sm120`, `work/h3-vc-sm120-v2` and `work/h3-vc-sm120-v3`.
- **Distillation:** BF16 teacher capture is complete: 16 paired endpoints,
  prompts 0–3, four coarse intervals per prompt. Prompts 0–2 train; prompt 3 is
  held out. Capture command from the remote repo:
  `PYTHONPATH=. ../.venv/bin/python examples/h3/train_fourtune.py --root /mnt/nvme0/h3-svdquant-20261211 --mode capture`.
- **Training completed:** all 32 full-model optimizer updates and 35,200 native
  FP4 backward calls completed with finite gradients. Mean held-out normalized
  endpoint loss decreased from 0.0658351 to 0.0646027 (1.87%); the last interval
  worsened slightly. This single pilot evaluation is not a clip-quality approval.
  The exported student is `models/h3-fourtune-pilot-4step`; the adapter snapshot
  is `distillation/adapters-latest.pt`. Logs: `distillation-train.log` and
  `distillation/training.jsonl`. The snapshot is not an optimizer-resume state.
  Original BF16 weights and PDD were merged before transposable quantization.
- **Native VC conversion:** a fourth isolated build at `work/h3-vc-sm120-v4`
  replaces scalar E2M1 rounding with paired hardware FP4 conversion and exact
  register expansion for probability-mass normalization. All six attention
  tests pass on this build. v3 and v4 timing remain separate measurements.
- **Running validation:** `artifacts/delta-fourtune-vc/run-followup.sh` performs
  export auditing, v3 operator timing, and serial baseline/student/control
  layout comparisons. Its progress is in `followup.log`; no timing overlaps
  training. The v4 timing comparison follows without concurrent GPU work.
- **Next:** derive the untrained control, validate all 200
  exports plus fused-adapter equivalence, retime VC, run layout and quality
  comparisons. No four-step inference speedup or quality acceptance is claimed yet.

The prior trace puts roughly 23 of 30 denoising seconds in communication.
DeltaQuant/VC optimize local arithmetic; FourTune can enable fewer trained
steps, which also reduces communication. None is an automatic multiplier on
the existing pipeline. Further work must target measured single-clip latency.

Last synchronized: **2026-12-12, after calibration, timing, quality checks and results review**. This is the canonical execution
plan. Update its status and evidence after every completed experiment or
material failure. Research candidates are not completed implementation.

Completed experiment: [results and recommendation](FULL_SVDQUANT_RESULTS.md),
[machine-readable evidence](FULL_SVDQUANT_RESULTS.json). The current fastest
measured full-pipeline arm is calibrated FP4/SP8 at **49.709 s decoded AV**.
It remains experimental; repeatability and perceptual audio acceptance are
open. The decoder-only change has the clearest isolated evidence.
Code, plan and evidence are published in
[draft PR #4](https://github.com/ec-jt/nunchaku/pull/4), stacked on profiling PR #3.

## Objective and accepted scope

Implement the published SVDQuant calibration procedure for the **eight-step
PDD H3 model and video decoder**, compare it against the existing FP4/FP6
path on identical workloads, and select the best measured single-clip path
with reviewable video/audio quality. Continue the work through benchmarking
and delivery in the user's `ec-jt/nunchaku` fork.

The user relaxed the earlier byte-identical/near-lossless restriction. Lossy
experiments are authorized; numerical similarity still needs reporting and
video/audio review. The old pi-H3 handoff is background, not the active plan.
Do not silently substitute a different model, resolution or step count.

## Fixed comparison

- Host: `ubuntu@10.101.8.137` (server37), eight RTX 5090s, unchanged 400 W limits.
- Fresh benchmark evidence confirms **all eight GPUs at Gen4 x16 and 100%
  utilization**: `artifacts/full-svdquant/pcie-under-benchmark.json`.
  Idle Gen1 is power management. Endpoint width does not imply unshared
  upstream bandwidth.
- Workload: 1344x768, 124 frames, eight PDD evaluations, CFG 1, held-out
  conditioning indices 3/4 and seeds 1003/1004.
- Current winning layout: SP8, resident denoiser, Sol attention for six steps
  and dense INT8 for the last two, packed INT8 transport.
- `NCCL_P2P_LEVEL=SYS`, peer reads enabled, one NCCL channel. Previous SP1,
  SP2 and TP2xSP4 results remain documented; no layout change without a fresh
  matched comparison after the model changes.
- Time fresh text encoding, denoising and both decoders. Report MP4 export
  separately. Report checkpoint construction separately; request transfers
  stay inside request timing. Never benchmark latency alongside calibration.
- Three full requests per held-out prompt after denoiser warmup. Exclude the
  first full request per prompt from warm medians. Report the small sample
  count and same-seed variation.

## Completed work

- [x] Existing native FP4 and FP6 paths, PDD integration and layout comparison.
- [x] Full pipeline profile: [PIPELINE_PROFILE.md](PIPELINE_PROFILE.md).
- [x] Upstream FLUX recipe, branches and open PR audit:
  [FLUX_SVDQUANT_RESEARCH.md](FLUX_SVDQUANT_RESEARCH.md).
- [x] Related-author research and public VC implementation audit:
  [AUTHOR_RESEARCH.md](AUTHOR_RESEARCH.md).
- [x] Implement pinned DeepCompressor smoothing search, iterative low-rank
  refinement, attention-output scoring for QKV, native packing and manifests:
  [FULL_SVDQUANT.md](FULL_SVDQUANT.md).
- [x] Merge fixed PDD weights before quantization, preserving the remaining
  PDD components and avoiding double application at runtime.
- [x] Capture fresh BF16 PDD activations from calibration indices 0–2 at the
  target resolution, frames and eight-step schedule: all 200 projections.
- [x] Capture decoder inputs from those teacher latents: all 144 projections.
- [x] Validate FP64 Gram eigendecomposition against leading full-SVD
  reconstructions, FP16/BF16 packing and checkpoint reload, and decoder
  dispatcher execution: five targeted tests passed.
- [x] Run one calibrated decoder QKV layer through the actual full-resolution
  ComfyUI decoder: finite 124-frame output, 56 quantized calls, FP8 scales intact.
- [x] Complete all 144 decoder projections and assemble the decoder manifest.
  Full integration executes all 144 layers (56 calls each) and produces finite
  124-frame video. The first held-out fixed-latent comparison achieves
  **45.409 dB PSNR** against FP16 decoding. This concurrent correctness run
  supplies no latency claim; the clean serial decoder benchmark below is complete.
- [x] Prepare paired pipeline, isolated decoder and summary scripts.

## Completed comparison and delivery

- [x] Complete 200 denoiser projections: **200/200 saved**.
  All calibration workers have stopped. Maximum saved native-packing relative error is
  0.00718. This is implementation agreement, not whole-video quality.
- [x] Complete 144 decoder projections: **144/144 saved**.
  Workers 0/3/4/5 hit FP16 intermediate overflow and completed after a fix.
  The global weight scale must run on the FP32 accumulator before conversion,
  not in the later channel-scale stage. The isolated failed layer's error fell
  from about 3,200 to 0.00128 against the native reference. The five targeted
  tests passed again with amplified-input coverage. New checkpoints persist
  the scalar in layer metadata; loading early checkpoints folds their uniform
  channel scale into the accumulator scale. Both modern and early checkpoint
  reload regression cases pass. Full decoder execution now passes too.
  The corrected path completed the paired benchmark and quality checks.
- [x] Assemble both manifests after complete validated coverage.
- [x] Confirm all calibration processes have ended and GPUs are otherwise idle.
- [x] Run the baseline full-pipeline arm: six requests complete, four retained
  for warm medians. **30.215 s denoising, 54.687 s decoded AV, 60.167 s MP4**.
- [x] Run the calibrated full-pipeline arm serially after baseline: six requests,
  four retained for warm medians. **29.778 s denoising, 49.709 s decoded AV,
  55.215 s MP4**. Decoded-AV latency falls 9.10%; denoising falls only 1.45%.
- [x] Run the decoder-only comparison on identical held-out latents, with
  hooks proving all 144 quantized modules execute 56 times per warmup.
  Per-prompt medians: FP16 **13.266 / 13.306 s**; FP4 **6.063 / 6.077 s**.
  Peak allocated memory: **5.943 / 2.605 GB**. Three timed calls per case.
- [x] Compare both arms to matched BF16 PDD references, and isolate decoder
  error by comparing identical latents through FP16 vs FP4 decoding.
  Decoder-only isolation is complete: **42.892 / 48.296 dB PSNR**,
  **0.99080 / 0.99455 mean SSIM**, across all 124 frames of each held-out clip.
  Whole-pipeline PSNR is **13.493 / 12.473 dB baseline**, **12.523 / 13.071 dB
  calibrated**. Neither path is near-lossless; two variable samples cannot
  establish a causal quality ranking.
- [x] Review representative video frames and objective raw-audio measurements, including
  clipping. Both arms' representative frames have been inspected; subjects and
  actions remain coherent in these samples. Audio listening is unavailable
  in this model session; supply reviewable clips and leave perceptual audio and
  audiovisual synchronization acceptance explicitly open. PSNR/SSIM/latent
  error alone cannot establish acceptability.
  All four audio arrays are finite with no clipping. Unprompted cached Whisper
  Small recovered “Look what I found” from both dialogue clips. This is a
  word-retention check, not subjective listening or synchronization approval.
- [x] Measure same-seed repeat variation. Adjacent-repeat video latent relative
  RMSE is **0.561–0.625 baseline / 0.398–0.605 calibrated**; audio is
  **0.172–0.257 / 0.210–0.487**. These are substantial differences, not noise
  to omit. Full calibration does not resolve repeatability.
- [x] Retain both paths and state the quality limits. The full FP4 candidate
  is fastest in this matched pair, but not promoted as deterministic or
  near-lossless. Existing hybrid DiT plus new decoder is a possible ablation,
  not a measured third arm. Broader quality/sensitive-layer work remains a
  follow-up rather than a silently substituted result.
- [x] Save timings, quality measurements, source/checkpoint hashes and media;
  update this plan and the final results report.
- [x] Commit/push the final results (`0a48676`) and open
  [draft PR #4](https://github.com/ec-jt/nunchaku/pull/4).

## Open limits and next decision

- Isolate substantial same-seed FP4 variation before service promotion.
- Complete human listening and audiovisual synchronization review on the
  saved clips; expand calibration and held-out coverage before broad claims.
- For further latency work, measure communication/residency alternatives on
  the complete request, retaining identical workload and explicit timing bounds.
- Keep the research candidates below separate from completed implementation.
  DWD/pi-H3, a new distilled student, DeltaQuant and an SM120 VC port are not
  part of this completed SVDQuant/PDD experiment.

## Why the remaining gap is not just GEMM precision

The previous profile measured about 30.3 s denoising, 55.25 s to decoded AV
and 61.07 s through MP4. Approximately 22.78 s of traced denoising was NCCL,
2.61 s transport packing, 2.17 s attention, 1.52 s FP4/low-rank computation
and 0.64 s FP6 computation. Video decoding was about 14 s, including 10.57 s
of FP16 GEMMs. Encoder execution/loading and cleanup cost about 10.48 s.

These are prior measurements, not results from the new calibration. Faster
local GEMMs cannot eliminate the communication budget. Decoder quantization
has a larger direct opportunity; component staging remains a separate cost.

## Research-driven next candidates, conditional on the current result

Before promotion, isolate the FP4 repeat variation; upstream deterministic
low-rank reduction PR #820 is a diagnostic lead, not a proven fix. For latency,
prioritize measured communication and component staging. DeltaQuant remains
the strongest video-specific *quantization-quality* lead; its paper does not
show that another GEMM optimization will remove our communication budget.

| Research track | Candidate and evidence                                                                                                             | What must be demonstrated before adoption                                                                                                                                                           |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Quality        | DeltaQuant: eight shared VC authors; FP8 local means plus FP4 activation residuals; custom Nunchaku W4A8/core accumulation kernels | H3 token geometry and joint audio/text handling; actual accuracy gain and native SM120 speed. Current calibration does not implement it. No official implementation found in the inspected sources. |
| Systems        | Communication and decoder scheduling, informed by StreamDiffusionV2                                                                | Reduce actual single-clip critical-path transfers or overlap work. Streaming FPS and multiple in-flight clips cannot be substituted for one-clip latency.                                           |
| Attention      | Public VC-Attention in FlashInfer/TRT-LLM                                                                                          | Port/benchmark on SM120; current public support is SM100/SM103. Preserve joint-sequence token handling. The public recipes are not the paper's native NVFP4 5090 kernel.                            |
| Training       | FourTune: quantized training/distillation with a frozen numerical stabilizer and trainable LoRA                                    | Training code, data/compute plan and H3 validation. Its published speedup is training throughput. The public package is currently a placeholder.                                                    |
| Kernels        | QKV/RMS/RoPE and SwiGLU fusions; deterministic low-rank reduction PR                                                               | Fit H3's layouts and prove numerical behavior and speed. These are independent from the completed calibration algorithm.                                                                            |
| New model      | DC-VideoGen, Radial Attention, DWD or a new few-step student                                                                       | New model adaptation/quality experiment. No claim of drop-in decoder replacement or identical model semantics.                                                                                      |

Concrete DeltaQuant details: 16-token cubes (4x1x4) during the initial
25–30% of steps, 64-token cubes (4x2x8) later, rank 128 for Wan and 64 for
LTX, FP8 core-token groups of 64, and 6-bit cross-attention K/V projections.
Its combined Wan benchmark is on an RTX 5090; it is not an H3 benchmark.

Correction preserved: VC-Attention now has public merged implementations
(FlashInfer #6296/#6306/#6721, TensorRT-LLM #20068). The earlier blanket
statement that no public code exists is outdated. The inspected Nunchaku
branches still did not reveal the private H3 engine.

Nunchux confirms custom MXFP6 and joint post-training/runtime optimization,
but its H3 step count, full precision allocation and multi-GPU recipe remain
undisclosed. Author overlap makes techniques plausible, not confirmed.
Their MI355X timing includes VAE decoding. **DWD removes a decoder; DMD
reduces diffusion steps. They are separate techniques.**

## Reproducibility and recovery

- Local checkout: `/Users/jamestrappett/Documents/Codex/2026-12-11/can/work/nunchaku`.
- Remote root: `/mnt/nvme0/h3-svdquant-20261211`; checkout `nunchaku`, Python
  `.venv/bin/python`, ComfyUI `ComfyUI`, source dependency `deepcompressor`.
- Branch: `codex/h3-full-svdquant-calibration`, based on
  `6e9ebb3513d60b2def270ffbfae523ff621202fb`. Implementation and research were
  committed and pushed as `44b51136910982450dc8f16af2912c78375d1715`.
  The GPU checkout was verified against the same committed tree.
- DeepCompressor: `69f3473f5e1c1504bae35cc50c7858ef900a9b17`.
- ComfyUI: `9e5ee761936faf42fea4fe90de5021e26c26caba`.
- Torch 2.11/CUDA 13.3; calibration uses `TORCH_CUDA_ARCH_LIST=12.0` and
  `omniconfig==0.1.10`. Research-only PDF dependencies live separately under
  `artifacts/full-svdquant/research/lib`.
- Captures/manifests: `artifacts/full-svdquant/calibration/{dit,decoder}` and
  `dit-manifest.json` / `decoder-manifest.json` in that parent directory.
- New weights: `models/h3-pdd-full-svdq-r32` and
  `models/h3-decoder-full-svdq-r32`.
- Worker logs: `artifacts/full-svdquant/calibrate-{dit,decoder}-{0..7}.log`.
- Denoiser worker PIDs in GPU order: 3108570, 3099779, 3099780, 3099781,
  3099782, 3099783, 3099784, 3099785 are historical. Finished layers were retained
  and unfinished work redistributed; final PIDs were 3198068–3198075, with
  `calibrate-dit-balanced-N.log` logs. Exact assignments are recorded in
  `artifacts/full-svdquant/balanced-workers.json`.
- Decoder worker PIDs in GPU order: 3153048–3153055; worker 4/PID 3153052
  and workers 0/3/5 failed on the old scaling path. Resumed workers 0/3/4/5
  are PIDs 3188986/3188987/3188988/3188989, with `-resume1.log` suffixes.
  PIDs are historical identifiers; check process identity before
  sending any signal.
- Baseline weights: `models/h3-svdq-fp4-r32` plus native FP6
  `models/h3-w6a6-pdd-r0` for blocks 1 and 31–37.
- BF16 PDD references: `artifacts/pdd-v2-benchmark/bf16-reference/sample-{3,4}.pt`;
  decoded references: `artifacts/pdd-v2-benchmark/bf16-{3,4}-preview/decoded.pt`.
- Full comparison: `examples/h3/run_svdquant_comparison.sh`;
  decoder isolation: `benchmark_svdquant_decoder.py`;
  quality metrics: `compare_outputs.py`; aggregation: `summarize_svdquant.py`.
- Completed serial runner: `artifacts/full-svdquant/finalize.py`, progress in
  `finalize.log` and `runner-stage.json`. It waits for complete calibration and
  idle GPUs, assembles manifests, runs baseline/candidate serially, then decoder
  isolation and held-out decode/quality checks. It completed normally; no
  calibration or benchmark jobs remain. Its output directories must not be
  overwritten. Frame review and separate audio sanity/ASR checks followed.
- Full decoder integration evidence: `decoder-integration.json` and
  `decoder-integration-pixels.pt` under `artifacts/full-svdquant`.
- Final calibration coverage/statistics: `calibration-summary.json` in that
  directory. All layers used 39 smoothing candidates; refinement stopped within
  43 iterations for the denoiser and 41 for the decoder. Maximum recorded
  native-packing error was 0.00718 / 0.00321, respectively.

Calibration uses three designated prompts and 256 sampled rows per call,
covering all eight steps; decoder capture uses eight tile invocations per
prompt. This is the full published search/refinement algorithm adapted to H3,
not identical coverage to the original FLUX calibration dataset or proof of
generalized perceptual quality. Checkpoint manifests record the actual data.

## Completion criteria

The work is complete only when both full calibrations have validated outputs,
paired timing and quality results are recorded, the recommended runtime is
identified with explicit limitations, and the code/results are reviewable in
the fork. A failed experiment is still reportable evidence, but is not a
successful speed/quality claim. Keep incomplete or conditional items visible.
