# H3 eight-step student comparison

SMD8 improves the native violin bow-hand contours in the two inspected seeds,
but the optimized SMD path does not establish a dependable ghosting repair.
The fast candidate takes 11.230 s / 11.279 s through MP4 for the two seed sets;
the current PDD control takes 11.033 s before and 11.083 s after it. SMD is
available as an opt-in comparison, with no default promotion. Fast guitar
fingers and fine watch detail remain weaker than the native 50-step reference.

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

The host137 link check at 18:20:24 UTC on 2026-12-13 observed all eight GPUs
at 88–100% utilization with PCIe Gen4 ×16 links. The timestamped device receipt
is retained as `artifacts/student-quality/pcie-under-load.json`.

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
the four review prompts: dog/beach, woman/kitchen and rainy tram, rather than
face/speech, guitar, violin and watch. Up-branch refit and joint channel-gain refit use
prompts 0/1 for fitting and prompt 2 for selection. The actual native fused
SMD weights are the teacher; the PDD calibration is never reused for SMD.
SMD's QKV smoothing objective also retains the native BF16 normalization and
rotary multiplication/addition boundaries. Resuming or assembling a different
attention-calibration recipe is rejected. Twenty-two CPU regression tests pass,
including direct consistency with the native QK control.

All 200 projections completed calibration and both refits. Calibration prompt 2
selects the joint channel-scale/correction candidate for every projection.
This is layer-output validation, not a whole-video quality result. The base
calibration manifest SHA256 is
`d9eeeffe45392f2b9d25c2e239029355613272c5d46eae4665fd6db571e0e264`.

Exact merged weights do not imply exact full-trajectory output. The first
primary violin BF16 port control has video/audio latent relative L2 differences
of 15.77%/13.98% from native SMD. This is recorded separately from subsequent VC
and FP4 errors and is not interpreted as a perceptual quality score.

The four BF16 and four VC port controls are complete. Early violin/watch
inspection preserves the overall scenes, while VC changes finger positions,
dress highlights and watch-shot timing. This is a separate observable change
before FP4 is introduced, not evidence of native-quality attention parity.

Full serving uses SP7 plus one auxiliary GPU, VC for all eight steps, INT8 peer
packets, the resident FP4 video decoder and streaming NVENC/audio export.
PDD controls bracket SMD runs on otherwise idle GPUs. Three repeats per prompt
allow exact latent/raw/media repeatability checks and warm latency reporting;
the first full request for each prompt is discarded. Startup and evidence
serialization are excluded. Complete-MP4 latency includes text encoding,
denoising, video/audio decoding and export. It differs from the Nunchux
advertised TE+DiT+VAE boundary.

All 48 full requests complete; 32 remain after the warmup rule. Repeated video
and audio latents, raw decoded media, and decoded MP4 streams are exact in
each arm. Both PDD brackets also match the prior accepted PDD controls.

| Serving arm | Warm requests | Denoising | Decoded AV ready | Complete MP4 |
| --- | ---: | ---: | ---: | ---: |
| Current PDD8, opening control | 8 | 9.398 s | 10.919 s | 11.033 s |
| SMD8, primary seeds | 8 | 9.600 s | 11.120 s | 11.230 s |
| SMD8, secondary seeds | 8 | 9.634 s | 11.157 s | 11.279 s |
| Current PDD8, closing control | 8 | 9.437 s | 10.971 s | 11.083 s |

These are medians across four prompts, with two retained requests per prompt.
SMD has similar latency, approximately 1.6% above the midpoint of the PDD
brackets for the matched primary seed set; it is not a speed improvement.
Its native residual/QK arithmetic also differs from the established PDD
serving preset, so this is a candidate-level comparison, not an isolated
measurement of sampler overhead. Fresh text encoding takes about 0.200 s,
and post-denoising streaming about 1.405 s. Decoder, audio and export
intervals overlap and must not be added. An independent untimed replay of
the resident text encoder reproduces cached BF16 context and modality tags
exactly for all four prompts, twice each.

Identical SMD serving latents are also decoded through the stock FP16 decoder
to measure whether the existing FP4 decoder adds visible degradation for this
new student. Numerical latent/pixel distances describe incremental error;
they are not scores for motion quality or rankings between different students.

The primary violin at 3.500/3.542 s remains visibly smeared with the stock
FP16 decoder on the fast path's latents. The identical-latent FP4/FP16
decoder comparison for this clip is 43.830 dB PSNR, 0.937 mean absolute
8-bit pixel error, with exact audio. Decoder quantization does not explain
the larger bow-hand change. The lossless-transfer FP4 capacity control has
cleaner bow-hand contours at this interval than the full serving result,
while both have altered pose/framing relative to BF16. This points to the
remaining denoising/serving arithmetic as a further isolation target; this
study changes multiple serving boundaries and cannot assign causality to
INT8 packets alone.

All four fixed-latent decoder checks are complete:

| Scene | FP4 versus FP16 raw-video PSNR | Mean absolute error, 8-bit pixels | Raw audio |
| --- | ---: | ---: | --- |
| Face | 50.649 dB | 0.407 | Exact |
| Guitar | 46.010 dB | 0.597 | Exact |
| Violin | 43.830 dB | 0.937 | Exact |
| Watch | 46.755 dB | 0.645 | Exact |

Across the eight served SMD clips, faces remain coherent in sampled frames.
Both guitar seeds retain fast-finger blur, the second violin still blurs its
moving hand, and the primary watch has malformed dial numerals. Changes in
composition and movement are visible before and after FP4. Neither exact
same-seed repeatability nor lower calibration error proves native-quality
parity. The native SMD gain is useful, but not fully retained by this preset.

## Review and audio limits

The review includes both seeds, synchronized playback, frame stepping, zoom,
the exact prompts, and the images used for one-/two-reference acceptance.
Frame-count, geometry, timestamps, stereo channels, finite audio and repeated
encoded stream hashes are checked independently of visual inspection.
All 56 unique clips pass the 124-frame, 1344×768, 24 fps, uniform-timestamp,
stereo and finite-audio checks. The inspection record describes sampled frames
and selected dense intervals, not continuous native-fps human playback or a
blind perceptual study.

ASR is diagnostic. The unusual final-word transcription in the “blue paper
bag” prompt also appears for the 50-step base. Whisper's short utterances on
music clips are not evidence that those clips actually contain speech.
SyncNet's clear face tracks show small offsets for both students; the short
second-seed watch tracks have low confidence and cannot support a lip-sync
verdict. Listening and perceptual preferences are exposed through the review,
not replaced with those automatic scores.

The served SMD face tracks estimate offsets of -0.04/+0.04 s, with confidence
3.72/5.95 for primary/secondary seeds. The served watch tracks have low
confidence (0.36/0.47), so their -0.48/-0.24 s estimates are not reliable
evidence of synchronization failure. The secondary native50 watch is overhead
and has no qualifying face track. No audio-listening approval is claimed.

Reference acceptance starts from the existing cached image/text fixtures.
Their normalized ComfyUI image latents use the posterior mean; the released
native image encoder samples its posterior. The fixtures preserve our existing
reference workflow but are not a byte-identical reproduction of that encoder.
Reference timings exclude raw-image/text encoding. The dedicated BF16 SMD8
and VDN DMD8 routes remain separate from the T2VA FP4 serving preset.
Both routes complete one- and two-image fixtures, with eight executed
evaluations and finite latents. Dedicated SMD8 denoising takes 175.771/189.331 s
on four capacity-sharded GPUs; VDN takes 159.522/152.872 s on seven, followed by
24.853/18.603 s of decoding/export on the auxiliary GPU. These are individual
acceptance runs, including first-use work, not warm serving medians or an
architecture-to-architecture speed ranking. The dedicated one-image repeat
matches the earlier smoke run exactly in video/audio latents and encoded MP4.

Sampled frames preserve the blonde/pink-shirt subject in both routes; the
two-image fixtures also retain the cafe setting. Cup lifting and speaking
motion are coherent in these samples. Unprompted ASR recovers “The coffee is
ready” from all four reference clips. This is a diagnostic word-retention
result, not listening approval. Existing dedicated and FL2VA-based runners
remain available; the SMD T2VA checkpoint is not applied to either reference
architecture.

## Evidence and disposition

Implementation and measured results are in
[draft PR #17](https://github.com/ec-jt/nunchaku/pull/17), stacked on #16.

The [56-clip local review](http://127.0.0.1:8766/student-quality/) contains ten
groups with synchronized players, frame stepping, zoom and reference images.
Its local files, all media hashes, all 116 HTTP assets and JavaScript syntax
were checked. Browser interaction testing was unavailable because the CUA
connection could not be opened. The review's `index.html` is also retained
under `work/research-evidence/student-quality/review` in the local workspace.

[Compact results](STUDENT_QUALITY_RESULTS.json) preserve timings, input and
repeatability checks, calibration identity, incremental precision differences,
media diagnostics, reference results, visual observations and receipt hashes.
Complete raw tensors, model manifests and logs remain at
`/mnt/nvme0/h3-svdquant-20261211/artifacts/student-quality` on host137.
The implementation and study runners were recorded at `0c271ccc`; the final
source receipt additionally covers the fresh-conditioning audit and completed
review generator. Twenty-two CPU tests pass, and the fresh-conditioning helper
passes its actual GPU integration check. No new timed inference code was
changed after the benchmark.

The requested comparison and opt-in optimization are complete. Dependable
ghosting repair and general native50 quality parity remain unestablished.
The next targeted quality experiment is to isolate the SMD serving changes
on identical FP4 inputs, especially peer-packet precision and reduction/
fusion boundaries. These results do not justify treating the FP4 decoder as
the main source of the observed violin blur or replacing the current default.

## Reproduction

For the already calibrated T2VA candidate on host137, use a new output path:

```bash
root=/mnt/nvme0/h3-svdquant-20261211
H3_SMD_ROOT="$root/models/smd8-t2va" \
H3_SVDQ_DIT="$root/models/h3-smd-native-best-r32" \
H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-smd8-v2" \
H3_ARITHMETIC_MODE=both H3_ATTENTION=vc H3_QKV_FUSION=off \
H3_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt" \
H3_INDICES=3,4,1,2 H3_SEED_BASE=1000 H3_REPEATS=3 H3_SAVE_MEDIA=1 \
bash examples/h3/run_nunchux_fast.sh "$root/artifacts/NEW_SMD_COMPARISON"
```

This invokes eight evaluations and VC on every evaluation. It is a T2VA
experiment; the separate dedicated SMD Ref2VA and VDN Ref2VA-like runners
must be used for references. Do not pass their weights or image payloads to
the T2VA adapter/cache. The final SMD quantization manifest SHA256 is
`cc25e8b36c612d7e8d7ed0bf73e1759fd67e791f94fe88933ba27e53cf9c3937`.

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
