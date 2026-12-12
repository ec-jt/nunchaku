# H3 on eight RTX 5090s — active plan

Last synchronized: **2026-12-12, after all 344 projections completed calibration**. This is the canonical execution
plan. Update its status and evidence after every completed experiment or
material failure. Research candidates are not completed implementation.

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
- PCIe endpoints are x16; Gen4 x16 was observed under load in the earlier
  hardware checks. Idle Gen1 is power management. Recheck active links when
  running the final comparison; do not confuse endpoint width with shared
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
  supplies no latency claim; the clean serial decoder benchmark remains pending.
- [x] Prepare paired pipeline, isolated decoder and summary scripts.

## Current work and immediate issue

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
  **Next action: finish the queued matched comparison.**
- [ ] Assemble both manifests only after complete validated coverage.
- [x] Confirm all calibration processes have ended and GPUs are otherwise idle.
- [ ] Run the baseline and calibrated full-pipeline arms serially.
- [ ] Run the decoder-only comparison on identical held-out latents, with
  hooks proving all 144 quantized modules execute.
- [ ] Compare both arms to matched BF16 PDD references, and isolate decoder
  error by comparing identical latents through FP16 vs FP4 decoding.
- [ ] Review video frames/motion, raw audio, clipping, dialogue/music and
  synchronization. PSNR/SSIM/latent error alone cannot establish acceptability.
- [ ] Measure same-seed repeat variation. The old FP4 path had substantial
  variation; the new implementation must not hide this by selecting one run.
- [ ] If full FP4 fails quality, identify sensitive layers and evaluate a
  clearly labelled mixed-precision candidate. Keep the existing baseline
  available; do not promote an invalid or unreviewed candidate.
- [ ] Save timings, quality measurements, source/checkpoint hashes and media;
  update this plan and a final results report; commit/push and open a draft PR.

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

| Priority | Candidate and evidence                                                                                                             | What must be demonstrated before adoption                                                                                                                                                           |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1        | DeltaQuant: eight shared VC authors; FP8 local means plus FP4 activation residuals; custom Nunchaku W4A8/core accumulation kernels | H3 token geometry and joint audio/text handling; actual accuracy gain and native SM120 speed. Current calibration does not implement it. No official implementation found in the inspected sources. |
| 2        | Communication and decoder scheduling, informed by StreamDiffusionV2                                                                | Reduce actual single-clip critical-path transfers or overlap work. Streaming FPS and multiple in-flight clips cannot be substituted for one-clip latency.                                           |
| 3        | Public VC-Attention in FlashInfer/TRT-LLM                                                                                          | Port/benchmark on SM120; current public support is SM100/SM103. Preserve joint-sequence token handling. The public recipes are not the paper's native NVFP4 5090 kernel.                            |
| 4        | FourTune: quantized training/distillation with a frozen numerical stabilizer and trainable LoRA                                    | Training code, data/compute plan and H3 validation. Its published speedup is training throughput. The public package is currently a placeholder.                                                    |
| 5        | QKV/RMS/RoPE and SwiGLU fusions; deterministic low-rank reduction PR                                                               | Fit H3's layouts and prove numerical behavior and speed. These are independent from the completed calibration algorithm.                                                                            |
| 6        | DC-VideoGen, Radial Attention, DWD or a new few-step student                                                                       | New model adaptation/quality experiment. No claim of drop-in decoder replacement or identical model semantics.                                                                                      |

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
  and unfinished work redistributed; current PIDs are 3198068–3198075, with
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
- Queued serial runner: `artifacts/full-svdquant/finalize.py`, progress in
  `finalize.log` and `runner-stage.json`. It waits for complete calibration and
  idle GPUs, assembles manifests, runs baseline/candidate serially, then decoder
  isolation and held-out decode/quality checks. Inspect this existing runner
  before launching anything duplicate. Do not treat its exit as media review.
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
