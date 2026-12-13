# H3 eight-step student comparison

This study separates artifacts of the released eight-step student from changes
introduced by the inference port, attention quantization, SVDQuant FP4,
distributed serving and decoding. It starts from `5f39180` on
`codex/h3-student-quality`. The target remains eight evaluations, 1344×768,
124 frames at 24 fps, stereo audio, with both separate reference routes.

## Matched native controls

The four existing review prompts cover face/speech, guitar fingers, a violinist
with camera motion, and a man showing a watch. Each is evaluated at seeds
`1000 + index` and `2000 + index`. The original cached conditioning is used,
not the later structured prompt rewrites. Video noise is drawn first with a
CPU generator, followed by audio noise; the exact tensors are supplied to each
native pipeline. Hashes and executed-forward counts are recorded.

The 50-step base, BF16 PDD8 and BF16 SMD8 share NVFP4 text-encoder conditioning
and the same FP16 video / FP32 audio decoders. “BF16” describes the denoiser;
this is not an independently all-BF16 text-to-media pipeline. The primary
50-step clips are reused from the verified prior study. Their receipts identify
the conditioning path and exact initial-noise hashes. New secondary controls
also record hashes of the first forward's full tensor inputs.

The independent native modular PDD runner reproduces all four prior primary
PDD video and audio latents exactly. This rules out a difference between those
two sampling-loop implementations as the cause of their shared artifacts.
It does not prove that every choice in the released distilled model is optimal.

Native control times use four GPUs holding consecutive layers, with explicit
synchronization for provenance. They exclude text encoding and decoding and
must not be presented as optimized serving latency.

Across eight cases, the capacity-control median is 1006.790 s for native50,
169.786 s for PDD8 and 161.630 s for SMD8. All eight initial-noise comparisons
pass; all new secondary first-forward tensor fingerprints match across the
three arms. All 24 native clips are decoded and visually inspected.

SMD is the candidate selected for the optimization stage. Both violin seeds
show cleaner bow-hand contours in inspected SMD frames than PDD, including
the primary 3.5 s interval and secondary 5 s frame. Fingering blur remains.
The primary guitar and face retain content closer to the teacher; the second
guitar still has pronounced fast-finger blur, and the second native50 guitar
preserves clearer hand detail. The second native50 watch chooses an overhead
view while both students choose different coverage. These framing and motion
differences prevent treating a lower pixel/latent distance as a quality win.
The conclusion is a scene-dependent improvement, not universal 50-step parity.

## SMD identity and numerical contract

- T2VA: `zjwfufu/SMD-MiniMax-H3-T2VA-8step`, revision
  `dfc34974c134b442d108c408383711033232157a`.
- Dedicated Ref2VA: `zjwfufu/SMD-MiniMax-H3-Ref2VA-8step`, revision
  `43c63243aeac06216e1bfb2143c21b0e1679090f`.
- Both actual inventories contain 624 BF16 LoRA tensors: 312 modules,
  rank/alpha 128, and no additional replacement tensors. The requested base
  revision differs from our base only in README; all weight/config blobs match.
- Eight Euler evaluations use a raw final-segment scale of 0.5 and independent
  video/audio shifts 12/3. Nine sigma points describe eight forward calls.
- The released CPU PEFT merge rounds the FP32 low-rank product to BF16 before
  adding it to the BF16 base. A single final cast is numerically different.
  All 208 mapped main/token-refiner projection tensors match the actual native
  fused export exactly. All 332 tensors in the FP4 loader's unquantized skeleton
  match the BF16 base exactly.
- The separate SMD exact AdaLN cache checks 816 projection groups and repeated
  labels. Its table SHA256 is
  `f9dbfa13d1650bc240d46c16000ead79c69230313a1c721a65d5f989e10aed95`.

The SMD sampler and T2VA cache reject reference payloads. Dedicated Ref2VA uses
its own base, adapter, native packed layout and runner. VDN's FL2VA-based
Ref2VA-like route remains a different model with its own released DMD8 schedule.

## Precision and serving acceptance

The SMD comparison ladder holds capacity placement and the common decoder
fixed while changing native BF16 → ported BF16 → BF16 with VC8 → FP4 with VC8.
Native residual/QK rounding is retained in these ported SMD controls. A fresh
rank-32 SVDQuant calibration uses only calibration prompts 0–2, distinct from
the four review prompts. Up-branch refit and joint channel-gain refit use
prompts 0/1 for fitting and prompt 2 for selection. The actual native fused
SMD weights are the teacher; the PDD calibration is never reused for SMD.
SMD's QKV smoothing objective also retains the native BF16 normalization and
rotary multiplication/addition boundaries. Resuming or assembling a different
attention-calibration recipe is rejected. Twenty-two CPU regression tests pass,
including direct consistency with the native QK control.

Exact merged weights do not imply exact full-trajectory output. The first
primary violin BF16 port control has video/audio latent relative L2 differences
of 15.77%/13.98% from native SMD. This is recorded separately from subsequent VC
and FP4 errors and is not interpreted as a perceptual quality score.

Full serving uses SP7 plus one auxiliary GPU, VC for all eight steps, INT8 peer
packets, the resident FP4 video decoder and streaming NVENC/audio export.
PDD controls bracket SMD runs on otherwise idle GPUs. Three repeats per prompt
allow exact latent/raw/media repeatability checks and warm latency reporting;
the first full request for each prompt is discarded. Startup and evidence
serialization are excluded. Complete-MP4 latency includes text encoding,
denoising, video/audio decoding and export. It differs from the Nunchux
advertised TE+DiT+VAE boundary.

Identical SMD serving latents are also decoded through the stock FP16 decoder
to measure whether the existing FP4 decoder adds visible degradation for this
new student. Numerical latent/pixel distances describe incremental error;
they are not scores for motion quality or rankings between different students.

## Review and audio limits

The review includes both seeds, synchronized playback, frame stepping, zoom,
the exact prompts, and the images used for one-/two-reference acceptance.
Frame-count, geometry, timestamps, stereo channels, finite audio and repeated
encoded stream hashes are checked independently of visual inspection.

ASR is diagnostic. The unusual final-word transcription in the “blue paper
bag” prompt also appears for the 50-step base. Whisper's short utterances on
music clips are not evidence that those clips actually contain speech.
SyncNet's clear face tracks show small offsets for both students; the short
second-seed watch tracks have low confidence and cannot support a lip-sync
verdict. Listening and perceptual preferences are exposed through the review,
not replaced with those automatic scores.

## Reproduction

Run on host137 with the existing pinned environment and model roots. Each
phase acquires `work/h3-gpu-phase.lock` and uses new output directories.

```bash
bash examples/h3/run_smd_calibration_phase.sh
bash examples/h3/run_student_serving_phase.sh
bash examples/h3/run_student_acceptance_phase.sh
bash examples/h3/run_student_audits.sh
```

The calibration phase requires the completed matched native controls and
does not silently regenerate them. The serving/acceptance phases require its
completion marker. Source, intermediate failure logs and full tensor evidence
are retained under `artifacts/student-quality` on the benchmark host.
