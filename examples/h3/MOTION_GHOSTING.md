# H3 FP4 motion ghosting investigation

Completed controlled investigation on `codex/h3-motion-ghosting`, based on `2663d76`.
Published in [draft PR #16](https://github.com/ec-jt/nunchaku/pull/16), stacked on #15.
Artifacts: `/mnt/nvme0/h3-svdquant-20261211/artifacts/motion-ghosting`.
**No dependable ghosting repair was established. The current preset is retained.**
The artifact survives decoder, export and lossless-transfer controls; the
remaining problem is in the generated denoising trajectory. Precision changes
improve some frames but change motion and do not consistently remove artifacts.

## Fixed workload and baseline

All new T2VA generation retains eight PDD evaluations, VC at every evaluation,
1344×768, 124 frames at 24 fps, and stereo audio. The baseline is the preceding
study's `fp4-vc-port`: joint correction/channel-scale refit, exact AdaLN,
current arithmetic, SP7 plus one auxiliary 5090, INT8 peer packets, the FP4
decoder, and streaming NVENC/audio export. The original calibrated checkpoint
remains the repository default; this study uses the explicit review overlay.

Violin and pocket-watch prompts use original conditioning indices 3/4 and
seeds 1003/1004. Fresh text encoding is included in serving times. Startup,
warmup and evidence serialization are excluded. Each completed serving arm
has three requests per prompt, with the first per prompt discarded, leaving
four warm observations. These small samples are not population estimates.

Dedicated Ref2VA retains its separate 50-step checkpoint; VDN Ref2VA-like retains
its BF16 eight-evaluation DMD route. Neither receives the PDD T2VA overlay.

## Isolation results

- Stock FP4 decoding and the distributed/resident FP4 decoder produce exactly
  the same raw pixels for both saved baseline latents. The observed doubled
  moving-hand contours exist before video encoding.
- Replacing only the decoder with FP16 leaves the artifact. Fixed-latent
  FP16/FP4 pixel PSNR is 42.819 dB for violin and 46.740 dB for the watch;
  audio is identical. These values measure decoder agreement, not ghosting.
- Lossless BF16 QKV and return packets retain doubled contours while increasing
  warm complete-MP4 latency from 11.011 s to 15.487 s. The BF16 packet codec is
  a diagnostic implementation with explicit copies, not an optimized kernel.
- Matched BF16 and FP4 denoisers both use VC in four-head calls, merged PDD,
  exact AdaLN, lossless two-GPU layer placement and stock FP16 decoding. FP4
  retains more obvious doubled fingers in inspected windows. Framing and pose
  also change, preventing an unqualified perceptual ranking from pixel error.
- The original FP4 calibration also exhibits the artifact. Reverting the
  correction refit is not sufficient.
- Capture hooks reproduce the complete FP4 trajectory exactly. Replacing only
  its final one or two evaluations with BF16 retains the observed ghosting on
  that saved prefix. These are eight-evaluation causal controls, not extra
  refinement steps or serving latency measurements.

## Targeted projection experiments

The original PDD-merged BF16 weights are restored for explicit projection
families. PDD merging uses the same CPU FP32 multiplication/addition and BF16
rounding boundary as the matched BF16 control. The loader verifies source and
adapter identity and rejects missing/incompatible recipes before replacement.

Attention outputs have the largest average local calibration error; MLP outputs
also have large late-block errors. Their BF16 controls preserve the remaining
FP4 projections. Attention-output-only and MLP-output-only controls retain
visible artifacts. The combined control looks cleaner in the inspected violin
window, but it changes composition. Broader quality-only controls still show
blurred dancer arms and a ball trail; the serving version fails capacity tests.

| Serving arm                       | Warm complete MP4 |
| --------------------------------- | ----------------: |
| Current FP4 path                  |          11.011 s |
| Lossless peer packets             |          15.487 s |
| BF16 attention-output projections |          11.768 s |
| BF16 MLP-output projections       |          12.763 s |
| BF16 both output families         |          13.714 s |
| FP8 both output families          |          11.600 s |
| FP8 QKV only                      |          11.723 s |
| FP8 QKV + both output families    |          12.455 s |
| Closing current FP4 control       |          11.018 s |

Native E4M3 output projections are an explicit mixed FP4/FP8 candidate. They
quantize the original merged BF16 weights per output channel and activations
per row, use native scaled GEMM, and fuse BF16-boundary SwiGLU with activation
packing. All five GPU tests pass, including actual H3-sized GEMMs, padded rows,
exact zero-row bias and fused SwiGLU packing against explicit BF16 activation.
Six complete requests each pass for FP8 outputs and FP8 QKV. All final
latents, raw video/audio and decoded MP4 streams repeat exactly within each arm.
Eight broader requests also pass for current and FP8-output serving. FP8 QKV alone retains watch-hand
trailing in the inspected window.

Closing baseline median is 11.018 s against the 11.011 s opening baseline.
FP8 output projections cost about 11.600 s (+5.3%); FP8 QKV alone costs
11.723 s (+6.4%). The broader current and FP8-output medians are 11.057 s and 11.760 s.
FP8 outputs still smear the guitar chord transition and retain a ball trail.
The combined FP8 QKV/output candidate completes all six primary and eight
broader requests at 12.455 s and 12.463 s respectively. It is 13.1% slower
than the mean of the opening/closing primary medians. The watch looks cleaner
in sampled frames, but its hand motion differs. The guitar holds a chord where
the other candidates change chord, and the violin still has smeared fingers.
It is not selected as a general ghosting repair.

## Retained failures and limits

The first combined BF16-output serving attempt failed when NVENC opened its
encoder session. A retry using a 90% PyTorch allocator cap completed six
requests, but the broader run failed with the same encoder status. An 85% retry completed four requests and then hit CUDA OOM on the
third prompt. A subsequent single-shape peer-cache trial also completed four
requests and failed with CUDA OOM. The single-shape option passes 16 distributed
parity/lifetime cases. The four completed prefix requests also match the
two-entry trial exactly in latent, raw AV and decoded MP4 output, but both
trials fail on the third prompt; no capacity fix is established.
Broader BF16-output quality is recovered separately with lossless layer
placement and FP16 decoding; those results are not serving benchmarks. These allocator changes are diagnostic; they do not
establish the cause or a robust fix.

The observed NVENC status is **6 / invalid pointer**, not the API's out-of-memory
status ([NVIDIA error definitions](https://github.com/NVIDIA/video-sdk-samples/blob/master/Samples/Utils/NvCodecUtils.h)).
The initial memory-allocation interpretation is withdrawn. Failed directories
`bf16-both-outputs-failed-nvenc` and `broader-bf16-outputs-failed-nvenc`, with their
logs, are retained and excluded from successful-request timing summaries.

Full BF16 QKV serving failed during resident video decoding. This arm has no
accepted whole-clip timing. QKV and complete attention-projection quality
controls use the matched two-GPU layer placement instead; capacity timings
must not be substituted for the fast pipeline's complete-MP4 boundary.

All eight GPUs were observed under load at PCIe Gen4 ×16. All nine primary arms (54 requests) and three broader arms (24 requests)
repeat exactly in final latents, raw video/audio and decoded MP4
streams. The fresh baseline matches the previous study exactly. This rules out
the tested repeatability/export faults; it does not establish BF16 quality.

Eighteen scope/adapter tests pass with one unrelated CUDA case skipped. The
two packet unit tests and five FP8 tests also pass: 25 unique unit cases in
total. Six projection cases are already included in the 18 scope cases.
Sixteen distributed packet/cache cases, each across four generations with
retained outputs across eviction, pass. Full reference renders have not been repeated in this study;
their existing runners and fixtures are unchanged.

## Review and interpretation

The [56-clip synchronized review](http://127.0.0.1:8766/motion-ghosting/)
includes primary scenes, four broader prompts excluded
from calibration, native eight-step and full 50-step references, and the prior
one/two-image clips for both reference routes. Select any pair, slow playback,
step frames and zoom around moving contours. All new clips use 24 fps and stereo. All 56 local clip hashes
and 114 HTTP resources pass, and the generated JavaScript passes syntax checks.
Safari playback, candidate switching/reset and paired one-frame seeking were
verified through the native UI. Other controls were not exhaustively exercised.

The visual assessment is sampled frame inspection, not a blind panel or a
validated ghosting metric. Pixel and latent comparisons against the matched
capacity BF16 reference include different transport and decoder paths when the
candidate uses serving. Changed pose, framing and motion confound a direct
pixel ranking. These metrics are diagnostic only.

All nine completed media audits report finite unclipped stereo audio and
uniform video timestamps. Whisper-small transcribes the watch line correctly
for all five checked primary variants. The broader speech phrase ends in
"paperprabic" / "paper prabic" for current, FP8-output and BF16-output controls; the combined FP8 candidate
ends in "paper brabac",
instead of establishing speech-quality parity. ASR is not a listening or
lip-sync acceptance test.

## Reproduction

Run from the prepared checkout with the existing environment and source weights.
Every output directory must be new; failed attempts are retained. The `run_motion_*`
scripts record the actual study sequence and phase markers; they are not a
single unattended clean-install recipe.

To regenerate merged projection weights from the original source:

```bash
root=/mnt/nvme0/h3-svdquant-20261211
PYTHONPATH=. "$root/.venv/bin/python" examples/h3/motion_precision.py \
  --root "$root" --output "$root/models/my-pdd-projection-control" \
  --families attn.qkv_proj,attn.out_proj,mlp.fc2
```

For the current eight-VC baseline, set these variables and launch a fresh run:

```bash
export H3_SVDQ_DIT="$root/models/h3-pdd-native-best-r32"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-pdd8"
export H3_ARITHMETIC_MODE=port H3_ATTENTION=vc H3_SAVE_MEDIA=1
export H3_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt"
export H3_REPEATS=3 H3_INDICES=3,4 H3_CUDA_MEMORY_FRACTION=0.9
export H3_QKV_PACKET_PRECISION=int8 H3_RETURN_PACKET_PRECISION=int8
export H3_QKV_FUSION=off H3_HEAD_PIPELINE_CACHE_SIZE=2
unset H3_BF16_PROJECTIONS_DIR H3_BF16_PROJECTION_FAMILIES H3_PROJECTION_DTYPE
bash examples/h3/run_nunchux_fast.sh "$root/artifacts/my-motion-baseline"
```

For an explicit FP8 candidate, additionally set the projection directory,
`H3_BF16_PROJECTION_FAMILIES=attn.qkv_proj,attn.out_proj,mlp.fc2` and
`H3_PROJECTION_DTYPE=fp8`, then use a different output directory. Despite the
legacy BF16 environment-variable name, the dtype selects native FP8 execution.
The 50 MLP input/gate projections remain calibrated FP4. This is not a new
pure-FP4 checkpoint. No projection control is applied to either reference route.

The broader scripts use `artifacts/fusion-acceptance/broader-conditioning.pt`,
indices `0,1,2,3`, two requests per prompt and one warm observation per prompt.
`audit_motion_serving.py` verifies workload identity and complete repeatability;
`prepare_motion_review.py` and `build_motion_review.py` build the review;
`summarize_motion_results.py` collects compact evidence without encoder traces.

## Remaining quality work

Subsequent user review identifies ghosting in native BF16 PDD8 too, while the
native 50-step base is acceptable for the motion being compared. The controls
share prompts, initial noise and decoder; native PDD8 has neither FP4 denoiser
weights nor VC attention. Therefore the shared motion problem must first be
investigated in the PDD adapter/sampling configuration or distilled model.
This observation does not yet distinguish a recipe error from learned
distillation loss, nor does it exclude additional FP4 degradation.

The requested quality repair remains open. This study did not identify one
faulty decoder, transport packet or projection family that can be corrected to
recover native motion. The fixed-prefix experiment also shows that switching
only the last one or two evaluations is insufficient for these samples.

After an acceptable native eight-step baseline is established, a quantization
experiment could test calibration across the earlier generated
trajectories and the remaining FP4 MLP-input/gate projections, or perform
quantization-aware reconstruction with a temporal objective. Those are untested
hypotheses, not demonstrated fixes or identified ingredients of Nunchux's run.
The original serving default, eight-VC review path and both reference models
remain available; no quality regression is silently accepted as a speed trade.
