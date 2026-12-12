# H3 on eight RTX 5090s — active plan

## Active follow-up: DeltaQuant, FourTune and VC

Authorized 2026-12-12 after the completed calibration comparison. Development
branch: `codex/h3-delta-fourtune-vc`, based on `afe89e5`. Preserve PR #4's
baseline and model artifacts. No claim of speedup before matched measurement.

- [x] Recheck public sources: DeltaQuant code link is still a placeholder;
  FourTune has no verified released H3 implementation; public FlashInfer VC
  supports SM100/SM103, not SM120.
- [x] Port VC's ExpCast-FP4, quantized probability normalization and block-mean
  restoration to the pinned working SM120 SageAttention3 execution path.
  Validate masking, odd sequence tails, value offsets and non-default streams
  against an independent reference before H3 measurements. Add video-only
  grouping and the first-quarter smoothing schedule without moving audio/text.
  Native SM120 build and four attention invariants pass. Initial H3 operator
  implementation was ~90 ms versus ~8.5 ms Sage3; scalar conversion has been
  replaced and the optimized build passes those tests. Retiming is pending.
- [x] Implement DeltaQuant video-cube decomposition with FP8 core tokens and
  FP4 residuals; preserve SVDQuant's original low-rank contribution. Verify
  geometry and partial cubes. Measure actual H3
  activation error and complete operator latency, including the core path.
  Thirteen quantization/training building-block tests pass. Native GPU cube
  reduction, core quantization, residual packing and restoration are implemented.
  Explicit FP4, FP6 and FP8 core variants have been tested and benchmarked.
  Global sequence-shard cube sharing remains unsupported and is not enabled.
- [ ] Implement FourTune's frozen residual/stabilizer plus trainable LoRA and
  quantized backward path. Validate gradients and an actual optimization run.
  Training kernels alone do not create a fewer-step H3 checkpoint: keep student
  distillation, data coverage and held-out clip validation as explicit gates.
- [ ] Benchmark usable candidates against the retained calibrated FP4 path,
  including the established SP8 layout and promising lower-communication layouts.
  Preserve resolution/frames; label any trained step-count change separately.
- [ ] Update this plan with measured successes/failures, code/source pins,
  current jobs and recovery commands; publish a separate reviewable change.

### Execution checkpoint: 2026-12-12

- Artifacts: `/mnt/nvme0/h3-svdquant-20261211/artifacts/delta-fourtune-vc`.
  Captures use full 1344x768/124-frame calibrated-FP4 trajectories, prompts 0/3,
  steps 0/7, blocks 0/36. Attention captures contain seven actual heads.
- Eight DeltaQuant/FourTune tests and four optimized VC tests pass. The first
  DeltaQuant H3 run exposed a low-rank activation packing bug; its results are
  retained as `linear-operators-invalid-lora-layout.jsonl`, never used as final
  evidence. The complete packed-layout regression now passes.
- Corrected DeltaQuant reduces captured linear error, but the initial separate
  core path is 2–3x slower than calibrated FP4. Native FP8-MMA core expansion is
  a separate candidate; its additional weight rounding needs measurement.
  Full-SP cube sharing is not implemented; do not treat shard-local cubes as
  equivalent to the paper's global video cubes.
- FourTune uses native FP4 forward and backward, exactly transposed 16x16-scaled
  residual weights, frozen stabilizers and trainable LoRA. Two actual H3 QKV
  layers each completed 128 optimizer steps, improving held-out error. This
  is quantization recovery, not a fewer-step model or inference speedup.
- Actual full-resolution 8-to-4 progressive-distillation pilot is now prepared.
  Capture command: `PYTHONPATH=. ../.venv/bin/python examples/h3/train_fourtune.py --root /mnt/nvme0/h3-svdquant-20261211 --mode capture` from the remote repo.
  It uses BF16 eight-step PDD endpoints, training prompts 0–2 and held-out prompt
  3\. Training runs only after block-gradient validation and complete captures.
  This is an independently chosen progressive objective, **not** the paper's
  FLUX pi-Flow experiment. Four prompts cannot establish production quality.
  Logs: `distillation-capture.log`, `training-tests.log`, `distillation/training.jsonl`.
- VC build directories preserve both versions: `work/h3-vc-sm120` and
  `work/h3-vc-sm120-v2`. Do not time inference during teacher capture or training.

### Native implementation and distillation checkpoint

- Details and reproduction commands: [implementation notes](DELTA_FOURTUNE_VC.md).
- Corrected native H3 operator medians across eight QKV captures: baseline
  FP4 13.29 ms; DeltaQuant FP4 core 17.26 ms, FP6 core 18.27 ms, FP8 core
  24.47 ms. Mean relative errors: 6.07%, 6.08%, 5.26%, 5.20%, respectively.
  No DeltaQuant latency win over current FP4. The FP6 core uses additional
  packed W6 weights; the main residual GEMM remains FP4.
- VC v2 reduced ~90 ms to ~20 ms but remains slower than INT8 (~10.24 ms)
  and Sage3 (~8.45 ms). v3 now builds at `work/h3-vc-sm120-v3`. It removes
  unnecessary mean restoration when smoothing is disabled and optimizes
  probability encoding/mass reduction. Native V gather/mean/FP4 transpose
  packing is implemented. All **six** VC tests pass, including bitwise
  comparison with Sage3's native V packing. Retiming v3 is pending.
- BF16 full-resolution teacher capture is complete: **16 paired endpoints**,
  prompts 0–3, four coarse intervals per prompt. All are retained under
  `artifacts/delta-fourtune-vc/distillation/`.
- The differentiable H3 block equivalence/backward test passes. Actual
  full-model training is running: PID **3363041** (verify command identity
  before signaling), 32 optimizer iterations, about 69 s/update. All 200
  projections receive gradients via 1,100 native FP4 backward calls/update
  (MLP chunks account for repeated calls). First eight updates and an adapter
  snapshot are saved; gradients are finite. Source BF16 weights are merged
  with PDD before the transposable block quantization.
- Current run command: `PYTHONPATH=. ../.venv/bin/python examples/h3/train_fourtune.py --root /mnt/nvme0/h3-svdquant-20261211 --mode train --iterations 32`. Logs: `distillation-train.log` and
  `distillation/training.jsonl`. `distillation/adapters-latest.pt` is a
  trainable-factor snapshot every eight updates, not an optimizer-resume state.
- Next gates: finish training and held-out evaluation; export and reload the
  declared four-step checkpoint; derive the untrained four-step control;
  run uncontended SP1/SP2/SP8 denoising and baseline comparisons; decode and
  inspect held-out clips/audio; keep failed quality or latency candidates
  experimental. No four-step quality or denoising speedup is claimed yet.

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
