# BF16 baseline quality: faces, hands and fine detail

Branch `codex/h3-bf16-quality`, based on `06d9f3c`. The user accepts the
correction + channel-scale FP4 refit as perceptually close enough to the
current BF16 denoiser, but finds the BF16 baseline itself insufficient.
This study investigates that baseline before further quantization work.
Eight PDD evaluations remain the serving target. Both existing reference
routes and the serving preset are preserved.

## What the baseline actually contains

The current quality control uses the released eight-evaluation PDD adapter,
BF16 denoiser linears, dense attention, full-precision layer transfers and
the FP16 video decoder. Text conditioning comes from the NVFP4 Qwen3-VL
encoder. The Comfy checkpoint also compresses the base AdaLN time-conditioning
projections. It is not an entirely BF16 pipeline or the original full-step
model. The model's FP32 input/output islands remain as released.

The original checkpoint is already CFG-distilled, so CFG 1 is intentional.
The PDD example's `num_inference_steps=nfe+1` includes the terminal sigma;
it means eight transformer calls, not nine. Our eight Euler intervals
coincide with every fourth boundary of the 32-interval trained grid. Video
and audio shifts remain 12 and 3. The released duration-weighted head fusion
and SwiGLU row conversion are covered by the existing PDD algebra tests.

Primary sources: [MiniMax model card](https://huggingface.co/MiniMaxAI/MiniMax-H3),
[PDD release](https://huggingface.co/alibaba-pai/MiniMax-H3-Acc-LoRAs), and
[the official prompt guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md).
MiniMax distinguishes its public 768p base model from its hosted context
processing and 2K regeneration stages. The local structured-prompt experiment
below follows the public guide; it does not reproduce the hosted system.

## Controlled comparisons

Four scenes target a speaking face, guitar fingering, violin playing and
hands holding a pocket watch. Seeds are 1001–1004, with identical initial
noise, 1344×768, 124 frames, 24 fps and stereo. Each experimental column
changes one factor from the current control:

| Column                  | Denoiser                                  | Text encoder | Prompt     |
| ----------------------- | ----------------------------------------- | ------------ | ---------- |
| Current                 | BF16, eight-step PDD                      | NVFP4        | Original   |
| Full-step diagnostic    | BF16 base, 50 evaluations, no PDD adapter | NVFP4        | Original   |
| Text precision          | BF16, eight-step PDD                      | BF16         | Original   |
| Structured conditioning | BF16, eight-step PDD                      | NVFP4        | Structured |

The full-step violin and watch controls are retained from the original
matched BF16 study; guitar and speaking-face controls are fresh. Record
the historical controls explicitly rather than presenting them as fresh
latency measurements. All columns use the same FP16 decoder. Two-GPU layer
placement provides memory capacity; these runs do not measure the optimized
SP7 serving latency. Different trajectories can change identity, composition
and action timing despite paired seeds. Pixel similarity is not a quality rank.

Structured prompts retain the original subjects, actions and spoken words.
They add the guide's three fields, shot continuity, explicit hand/object
contact and `<d>[English] ...</d>` dialogue markup. The exact reviewed inputs
are in [bf16_quality_prompts.json](bf16_quality_prompts.json). These are
explicit evaluation fixtures, not an automatic prompt-rewriting service.

## Numerical audit

`audit_adaln_curves.py` downloads only original projections for blocks
0, 24, 49 and the final layer from MiniMax revision
`12253298adb81e36757eabebb81d2ba1c0cc70cc`. It checks HTTP byte ranges,
records original tensor hashes and evaluates all 15 distinct time labels
on the eight-step video/audio schedule. The compressed branch is evaluated
through the actual Comfy manual-cast operator: its stored weights are FP16,
while its interpolated-coordinate computation is FP32. The original branch
uses BF16 projections after the original FP32 time embedder and SiLU.

Relative L2 errors are 0.1533%, 0.1685%, 0.1697% and 0.1336%, respectively.
These sampled operator differences do not prove perceptual equivalence or
exclude an error elsewhere in the model. An initial audit used FP16 compute
for the compressed branch; `adaln-audit-v2.log` corrects that measurement.

The four original-prompt BF16 text embeddings differ from the existing
NVFP4 embeddings by 0.9765–1.0810% relative L2, with cosine similarity
0.999944–0.999954. Reductions use CPU float64. Small input differences can
still alter the sampled trajectory; full videos determine usefulness.
The BF16 encoder file is pinned to Comfy revision
`4b53a35191437de05370da548e59aeabe2a5a09a` and has expected SHA-256
`600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d`.

## Reproduction

Server root: `/mnt/nvme0/h3-svdquant-20261211`. Evidence is under
`artifacts/bf16-quality`. Run independent capacity controls on distinct GPU
pairs. Complete them before any whole-server latency measurement.

```bash
root=/mnt/nvme0/h3-svdquant-20261211
cd "$root/nunchaku"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=.
H3_BF16_MODE=base H3_QUALITY_DEVICES=0,1 H3_QUALITY_INDICES=2 \
  H3_QUALITY_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt" \
  bash examples/h3/run_bf16_diagnostic.sh "$root/artifacts/new-base50-guitar"

CUDA_VISIBLE_DEVICES=4 python examples/h3/prepare_conditioning.py \
  --comfy "$root/ComfyUI" \
  --encoder "$root/models/bf16-encoder/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors" \
  --dtype bfloat16 --prompts "$root/artifacts/bf16-quality/original-prompts.json" \
  --output "$root/artifacts/new-bf16-conditioning.pt"

H3_BF16_MODE=pdd H3_QUALITY_DEVICES=4,5 H3_QUALITY_INDICES=1,4 \
  H3_QUALITY_CONDITIONING="$root/artifacts/new-bf16-conditioning.pt" \
  bash examples/h3/run_bf16_diagnostic.sh "$root/artifacts/new-bf16-text-control"
```

For the structured arm, prepare conditioning with the existing NVFP4
encoder and `--prompts examples/h3/bf16_quality_prompts.json`, then use
`H3_BF16_MODE=pdd`. Do not apply the T2VA prompts or PDD adapter to either
reference route. Dedicated Ref2VA retains its released 50-step checkpoint;
VDN Ref2VA-like retains its separate eight-evaluation DMD checkpoint.

## Result and review

The initial 16-clip diagnostics are complete; a dependable fix for faces, hands and fine
geometry has **not** been established. Keep the eight-step serving preset
and both reference routes unchanged. In particular, neither a more expensive
text encoder nor the 50-evaluation base model is promoted as a quality cure.
The user's acceptance of the previous joint FP4 refit is retained; this study
does not reopen its calibration selection.

| Intervention                  | Observation in these paired examples                                                                                                                           | Decision                                                                                     |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Original base, 50 evaluations | Different faces/compositions and more detailed dress texture in the violin example. Guitar contact remains questionable and the watch still invents lettering. | Useful diagnostic; not an eight-step solution or a demonstrated general anatomy improvement. |
| BF16 text encoder             | Similar scene structure and the same kinds of watch-lettering and instrument-hand limitations.                                                                 | No dependable visual gain established; retain the faster existing encoder.                   |
| Structured prompts            | Closer views make faces, hands and instrument detail easier to inspect. The watch adds a sharp but malformed subsidiary dial at 4–5 s.                         | Keep as optional prompt fixtures, not an automatic visual-quality upgrade.                   |

These are qualitative observations from sampled frames, not blinded quality
ratings or a test of physically correct musicianship. Closer framing and
different identities complicate comparisons. The four selected scenes do not
establish a general quality ranking. No face restoration, sharpening or
upscaling has been applied to disguise the underlying detail.

One conditioning improvement is supported by the speech diagnostic: unprompted
Whisper-small recovers “Please bring me the blue paper bag.” from the structured
prompt, while the current PDD, 50-evaluation base and BF16-text versions produce
transcripts ending in “paper prabic” or “paper, Prabig.” All four watch clips
recover “Look what I found.” This is an ASR result, not listening or lip-sync
acceptance, and it does not by itself prove which part of the prompt rewrite
caused the change.

Both text-encoder variants reproduce all five cached input embeddings and tags
exactly in separate processes. The BF16 encoder's complete file hash matches
the pinned release. All 16 latent samples pass workload, PDD-presence, seed,
conditioning and finiteness checks. All 16 MP4s have 124 uniformly timed 24 fps
frames at 1344×768 with stereo; all local copies match server hashes. The eight
dialogue clips additionally pass the audio/container audit. Four PDD algebra
tests pass; the unrelated native FP4 GPU test is explicitly skipped in this
CPU-only audit. Formatting, lint, Python and shell syntax checks pass.

`build_bf16_review.py` supplies paired playback, individual soundtrack selection,
matched-frame seeking, zoom, original clips, exact prompts and six-moment contact
sheets. Local review: `http://127.0.0.1:8766/bf16-baseline/`. HTTP delivery and an
actual served video hash pass. Browser automation is unavailable because the
native pipe is missing, so interactive playback controls remain unverified.
The existing detached server is still healthy; an initial sandboxed connectivity
check failed, while the normal host-side request returned HTTP 200.

Measured evidence is in [BF16_QUALITY_RESULTS.json](BF16_QUALITY_RESULTS.json).
No optimized serving latency claim is made for these capacity controls. The
next quality work should target conditioning/reference fidelity or the learned
generator/refinement process. The native controls below independently exercise the released denoiser and
video decoder. They expose implementation-dependent trajectories, without
establishing that replacing the port repairs the underlying visual defects.

## Native denoiser control

`native_bf16_control.py` loads the original Diffusers transformer at MiniMax
revision `12253298adb81e36757eabebb81d2ba1c0cc70cc`, using Diffusers 0.41.0.
The PDD helper is byte-identical to the pinned Alibaba release at revision
`335001fb9e5455d68a0caa18ec2e319072150328`; its SHA-256 is
`7a4c04bd364f84c1e6dfecf816bdd991eb7092e3c69693fea64b8e6db778e4c9`.
The comparison retains the original AdaLN projections, separate PDD low-rank
branches, native packing/rotary grids and native scheduler operations. FP32
input, timestep and output modules remain as defined by Diffusers.

This isolates the denoiser implementation: cached original NVFP4 text
conditioning, exact CPU-generated initial noise and the FP16 decoder are
shared with the existing control. It is not an independent text-to-MP4
pipeline audit. Four GPUs provide capacity, with no serving-latency claim.

`audit_native_bf16.py --layout-only` confirms identical video patchification,
unpatchification, modality row indices and both nine-point/eight-evaluation
sigma grids. Spatial coordinates differ by at most 1.42e-14 in FP64 due to
grid arithmetic, but become byte-identical in FP32 before both RoPE modules.
All four native samples complete eight evaluations with identical initial
noise, correct workload metadata and finite outputs. Video latent relative
L2 differences from the current control are 11.16%, 40.35%, 61.21% and 49.15%
for face, guitar, violin and watch respectively; audio differences are 6.75%,
19.30%, 29.37% and 45.55%. These are trajectory differences, not quality scores.
The four-GPU capacity runs take 169–173 seconds of denoising and do not measure
optimized parallel serving.

The speaking face is visually very close at 0/2/4 seconds. Guitar finger
placement and wrist details change, with similar contact limitations. The
native violin scene adds a music stand and changes the framing, dress and
finger poses; those changes require visual judgment rather than a claim of
matched output. The native watch close-up has different framing and clearer
looking detail in places, but still invents the lettering. These four examples
do not establish a dependable general anatomy improvement. The native version
is retained as an independent comparison baseline, without replacing serving.

Unprompted ASR still reports “Please bring me the blue paper prabic.” for the
native speaking face and “Look what I found!” for the watch. No listening or
lip-sync acceptance is claimed. All four native MP4s pass the same 124-frame,
24-fps, 1344×768 stereo checks as the initial 16 clips. There are now 20 videos
in the review, plus two decoder-only frame comparisons.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python examples/h3/native_bf16_control.py \
  --model "$root/models/native-diffusers" --pdd-helper "$root/models/pdd" \
  --pdd-adapter "$root/models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors" \
  --conditioning "$root/artifacts/bf16-quality/original-conditioning.pt" \
  --indices 1,2,3,4 --output "$root/artifacts/new-native-pdd8/latents"
```

Download the pinned MiniMax `transformer/*`, `scheduler/*`,
`audio_scheduler/*` and `model_index.json` into the native model directory.
Decode the generated samples with `decode.py` and the same two VAE files
used by `run_bf16_diagnostic.sh`. The review builder's `--include-native`
option adds the four native clips as a fifth column. The completed local gallery
uses `review-v2`, served at the same `/bf16-baseline/` URL.

## Decoder implementation control

`native_vae_control.py` downloads the original FP32 VAE checkpoint at the same
MiniMax revision, runs its native Diffusers decoder in FP16 with the released
FP32 normalization/scaling modules, and retains the default spatial tiling.
It decodes fixed current BF16 face/watch latents, using the released latent
and ImageNet pixel normalization. Thus this comparison changes only decoding.

Across all 124 raw RGB frames, face/watch PSNR against the current FP16
decoder is 57.83/53.88 dB, with mean absolute differences of 0.071/0.103 on
the 0–255 scale. Isolated pixel maxima are 31/92, so this is not byte parity.
The watch comparison retains the same malformed markings and geometry;
changing to this native decoder does not repair them. These measures quantify
implementation differences, not image quality. Evidence includes full decoded
frame tensors and paired 0/2/4/5-second contact sheets under `native-vae/`.

```bash
CUDA_VISIBLE_DEVICES=5 python examples/h3/native_vae_control.py \
  --root "$root" --output "$root/artifacts/new-native-vae"
```
