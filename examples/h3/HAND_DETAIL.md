# Curated hand-detail recovery experiment

Completed 2026-12-14 after both previous recovery exports retained blurry
moving fingers. **Neither new export passed visual review.** The unchanged
SMD8 serving weights remain in place.
The serving constraints remain eight evaluations, VC8, rank-32 FP4 factors,
both separate reference routes and approximately 11.2-second complete-clip
latency on the eight RTX 5090s.

Teacher curation is frozen before training: training indices 0, 2, 4, 5, 6;
validation 8, 9, 10; rejected 1, 3, 7, 11. The twelve complete clips were
sampled at 2 fps and dense hand crops inspected at native 24 fps. Rejected
moving hands were soft or obscured; even native50 candidate 11 smeared fast
finger bends. These are local detail labels, not whole-clip correctness
certificates. [Decisions and hashes](results/hand-detail-curation.json).
A preflight inspection found that broad hand boxes admitted background-only
edge windows. The first attempt was stopped before any optimizer update and
preserved under `superseded-broad-boxes-before-updates`. Curation was refined
using teacher pixels alone: each of the 27 final regions is exactly one
inspected native loss window (16 training, 11 validation). Crops contain
visible finger contours, nails or skin creases. The crop guard rejects broad
boxes that would create additional uninspected windows.
All 27 final crops pass the preview/loss-decoder alignment check at
57.44–58.86 dB; [receipt](results/hand-detail-preview-alignment.json).

The full-model probe passes again on the final finger crop: video/audio match
both the unchanged sampler and saved physical SP7 output exactly, decoded
loss has finite endpoint-gradient norm 0.05603, and all factor gradients are
finite. Both loss networks remain frozen; peak Torch allocation is 23.27 GiB.
[Gradient receipt](results/hand-detail-gradient-contract.json) and
[sampler receipt](results/hand-detail-rollout-contract.json). No optimizer
update occurred in the probe. The two training arms independently generate
all baseline outputs and validation results before their 48 updates.

The latent-only arm has completed 48 updates. Its best trained checkpoint is
update 32, with validation objective 3.32381 versus 3.67663 at initialization
(9.6% lower); update 48 scores 3.42582. At update 32, ukulele and marble crops
improve while the button scene regresses slightly. Audio/outside-region
anchors also change. The matched decoded-detail arm also completed 48 updates;
its best checkpoint is update 16 at 3.40366 (7.4% below initialization).
Updates 32 and 48 regress to 3.69732 and 3.89955. Both arms start with exactly
the same validation score. Updates count optimization steps. Every timed
render uses eight denoising evaluations.
[Latent records](results/hand-detail-latent-training.json) and
[decoded-detail records](results/hand-detail-decoded-training.json).

## Acceptance results

**Moving hands.** The [sampled visual review](results/hand-detail-visual-review.json)
covers 16 new review clips and 12 extra validation renders, with consecutive
frames for selected hand regions. On guitar seed 1002, frames 88–99, and
watch seed 1004, frames 48–59, latent-only training produced smeared or
doubled fingers. The detail and motion run reduced that extra ghosting but
did not consistently improve on unchanged. Inspect violin seed 1003 at
frames 70–81 for fingers that still merge. The synchronized viewer opens
on the two new exports and includes unchanged and native50 controls.
Matching seeds do not lock pose, identity, position or timing.

**Why the score is misleading.** At frames 22–27 in the marble scene
(seed 6109), the same coordinates can contain a teacher fingertip and a
student marble. To test what the decoded loss rewards, we introduced
controlled degradation only in tensors used for scoring. The targets,
crop coordinates, latents, weights and review files were held fixed.
The table counts windows where a perturbation produced a lower decoded
loss than the original. Windows overlap and are not independent samples.

| Scored against native50 | 3×3 mean | 7×7 mean | 25% previous frame |
| --- | ---: | ---: | ---: |
| Unchanged, training | 12/16 | 12/16 | 15/16 |
| Unchanged, validation | 8/11 | 8/11 | 11/11 |
| Latent update 32, validation | 10/11 | 8/11 | 11/11 |
| Detail update 16, validation | 9/11 | 7/11 | 10/11 |
| Teacher against itself, both splits | 0/27 | 0/27 | 0/27 |

For five of the eleven detail-trained validation windows, adding a trail
strictly improved **all five** individual terms, including VGG LPIPS.
Any nonzero, nonnegative weighting of those terms still favors the trail in
these cases. This [post hoc sensitivity test](results/hand-detail-blur-probe.json)
shows a failure of the score. It cannot establish what caused the original
ghosting. Before further optimization, check correspondence of visible
fingers across frames and reject objective variants that reward synthetic
blur or trails on held-out motion.

**Serving.** All nine [selection scores and components](results/hand-detail-served-selection-metric-audit.json)
reproduced exactly from actual SP7 validation latents with the native
loss decoder. Both arms had identical initial samples and schedules
([training audit](results/hand-detail-training-and-validation-audit.json)).
Using the deployed FP4 decoder, the equal-scene decoded loss before/after
MP4 export was 0.69711/0.69596 unchanged, 0.61386/0.61261 latent-only and
0.63194/0.63140 detail plus motion. These [paired measurements](results/hand-detail-served-pixels.json)
use unencoded teacher pixels. Small average shifts do not rule out local
compression artifacts. Both exports updated all 200 rank-32 factor pairs
and kept the quantized weights and scales fixed.

| Complete MP4, warm median | Primary seeds | Secondary seeds |
| --- | ---: | ---: |
| Unchanged, opening / closing | 11.398 / 11.303 s | No fresh timing |
| Latent update 32 | 11.306 s | 11.322 s |
| Detail update 16 | 11.287 s | 11.479 s |

Each median uses eight warm requests across four prompts. All 72 timed
requests include resident text encoding through NVENC and stereo mux.
Repeats matched exactly for latent, raw and encoded outputs. All eight
GPUs reported Gen4 ×16 at every [loaded sample](results/hand-detail-pcie-audit.json).
There is no reliable speedup or demonstrated 11.2 s ceiling.
[Timed samples, media checks and hashes](results/hand-detail-acceptance.json).

**Speech.** All 44 inspected files passed structural checks at 1344×768,
124 frames, 24 fps and finite 32 kHz stereo. Whisper recovered the expected
final word “bag” for detail seed 1001 but missed it for 2001. The historical
unchanged control also missed 2001. Latent-only missed both and added
“Now” to one watch line. Face-scene SyncNet offsets were within one
25 fps frame. Several watch tracks had low confidence. These are automated
diagnostics. Listening quality and lip sync remain unapproved.

**Reference routes.** Both dedicated Ref2VA SMD8 cases and two-image VDN
FL2VA DMD8 matched prior video and audio latents. The first one-image VDN
run differed by relative L2 0.26942 video and 0.22836 audio. The cup action
remained, but the glass by the laptop disappeared. Both VDN cases matched
the prior latents and MP4 hashes on an [independent repeat](results/hand-detail-vdn-repeat-audit.json).
The recorded configurations matched apart from load duration and output
path. The first failure stands and its cause remains unresolved. Both
reference routes use separate models outside the timed T2VA path.

### Reproducing the diagnostics

Run `run_hand_detail_acceptance.sh` after benchmarks and reference generation.
It writes per-export diagnostics, continues independent media checks and
returns a failure if either export audit fails. The original run stopped
at the reference mismatch. We ran the outstanding checks separately and
preserved both the failed result and the independent repeat. The study has
a `media-review-complete` marker only, with no acceptance marker.

For the post hoc probe, use the original environment and a free GPU.
For repeatability, use a fresh VDN process with the original fixtures and
an unused output directory. The following assumes the original run root in
`H3_RUN_ROOT`, no concurrent GPU jobs and the repository as working directory.

```bash
root="$H3_RUN_ROOT"
study="$root/artifacts/hand-detail"
export PYTHONPATH="$root/nunchaku:$root/nunchaku/examples/h3:$root/ComfyUI"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=7 "$root/.venv/bin/python" examples/h3/probe_hand_detail_objective.py \
  --root "$root" --output "$study/blur-probe.json"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "$root/.venv-vdn/bin/python" examples/h3/benchmark_reference_routes.py \
  --root "$root" --fixtures "$root/artifacts/fusion-acceptance/reference-fixtures" \
  --route vdn --vdn-fp32-statistics --output "$study/vdn-independent-repeat"
"$root/.venv/bin/python" examples/h3/audit_hand_detail_repeat.py --root "$root"
"$root/.venv/bin/python" examples/h3/build_motion_review.py \
  --spec "$study/reference-review-spec.json" --output "$study/reference-review"
```

## Protocol fixed before training

Generate twelve native BF1650 candidates at 1344×768, 124 frames and seeds
6100–6111. Indices 0–7 are proposed training scenes and 8–11 validation;
the original violin, guitar, face and watch review prompts/seeds are excluded.
Two-GPU placement failed during weight loading, before producing labels.
Three-GPU placement runs two independent teachers, leaving two GPUs available
for decoder verification and prompt preview decoding.

Inspect each endpoint clip and dense moving-hand windows before accepting a
label. Record prompt, seed, source hashes, accepted frame ranges and hand
boxes, rejection reasons and inspection limitations in an immutable curation
manifest. Require at least four accepted training and two accepted validation
scenes. A generated label is not automatically good training data. Curation
is based on teacher quality alone, before seeing any new student output.

Both arms start from the unchanged SMD8 FP4 checkpoint, use the same accepted
data and shuffled schedule, and execute all eight steps with current weights.
Only the final denoising evaluation carries gradients. This truncation bounds
the training cost but omits the derivative of the first seven evaluations;
it may fail to fix errors created earlier in the trajectory. This is not
full-rollout differentiation, on-policy teacher continuation, or DMD.

The denoiser forward uses actual calibrated FP4 projections, native SwiGLU,
VC and INT8 packet rounding. Its backward uses the existing BF16/FP32
surrogate and packet straight-through estimator. Physical PCIe copies are
represented by local packet round trips. Verify that the eight-step training
sampler matches the unchanged sampler before any optimizer update.

The training-only decoder is the frozen native mixed-FP16/FP32 decoder.
It reads one native 256-pixel spatial tile and seven-latent temporal window;
losses use only unblended interiors intersecting the approved hand regions.
The temporal indices include the native three-frame leading trim. Crop
output must match the corresponding native full-temporal decode, and the
loss must give finite, nonzero gradients through the decoder to its inputs.
The serving FP4 decoder remains unchanged; its arithmetic differs from this
native loss decoder. No extra inference component is introduced.
Also compare native loss-decoder crops with the uncompressed ComfyUI preview
pixels used for curation. Check every inspected loss window and require
every crop to exceed 50 dB PSNR; bind this receipt to the frozen curation hash.
This verifies geometry and preview fidelity, not student quality. The initial
six-crop check on three provisionally accepted scenes measured 58.69–58.85 dB.

Compare two arms, each with 48 optimizer updates and relative-RMS AdamW
learning rate 1e-4, weight decay zero, per-device gradient norm clipped at 1:

1. **Latent control:** relative latent MSE to native50 in approved hand
   regions (weight 0.25), preservation of the unchanged student's latents
   outside those regions (0.05), and preservation of its audio latents (1).
2. **Decoded detail:** the same anchors plus a decoded objective (weight 5).
   It combines Charbonnier pixel error (1), spatial edge error (2),
   adjacent-frame difference error (2), and temporal changes of spatial
   edges (1), and frozen VGG LPIPS 0.1 (0.5). LPIPS consumes RGB in [-1,1];
   crops smaller than 64 pixels are enlarged only for the perceptual term.
   The dependency is pinned to lpips 0.1.4 and its weights are hashed.
   Temporal terms match the teacher's motion; they do not minimize
   motion toward zero. All teacher pixels contributing directly to decoded
   loss are inside approved regions. Latent masks round to native patch cells.

The audio anchor uses the unchanged student's audio, not an uncurated
teacher soundtrack. This is a video-detail study, not speech retraining.
Targets are native decoded float tensors, not compressed MP4 frames.

Validate at updates 0, 8, 16, 32 and 48 using the same combined objective for
both arms and up to four fixed windows per accepted validation scene. Save baseline,
best trained and final checkpoints; retain update 0 as a valid winner. Stop an
arm if two consecutive validation scores exceed baseline by more than 25%.
No review prompt contributes gradients or checkpoint selection. Paired
teacher/student compositions can differ, so these losses do not establish a
perceptual ranking or prevent regression by themselves.

## Acceptance

Render new exports on both existing review seed sets. Check moving-finger
contours in adjacent frames, hand/object continuity, face/detail stability,
motion, speech and lip-sync diagnostics. A visibly blurred result fails the
user's quality target regardless of its training loss. Audio diagnostics do
not constitute listening acceptance.

Benchmark complete MP4 latency against fresh unchanged controls with the same
SP7 layout, three repeats, warm medians and exact-repeat audits. Preserve both
dedicated Ref2VA SMD8 and VDN Ref2VA-like DMD8 with one-/two-image checks;
these are separate capacity routes, not the timed T2VA preset. Publish new
comparisons with teacher curation and source identities. Promotion requires
visible quality improvement without losing the latency target.

The timed phase contains six arms and 72 complete requests (48 warm): opening
control, both trained arms on primary and secondary seeds, and closing
control. Afterwards, render the unchanged checkpoint and both trained arms on
all four new validation candidates once each, giving twelve additional visual
diagnostics excluded from the latency aggregates. Compare those directly to
the native50 teachers, including rejected teachers clearly marked as such.
Validation scenes select checkpoints; they are not a separate blind test set.

After serving, also measure the same up to four fixed hand windows per accepted
validation scene using raw FP4-decoder RGB and RGB decoded from the final MP4,
against uncompressed native50 teacher pixels. Report the decoded objective,
its components and PSNR for each arm. These measurements expose changes after
the served decoder/export; they remain paired-distance diagnostics, not proof
of anatomical correctness or a perceptual ranking when poses differ.

Also recompute the original native-decoder checkpoint-selection objective from
the physical SP7 latents for the unchanged checkpoint and both selected
exports. Compare every validation component to the recorded training values
(absolute tolerance 1e-5; scene/mean score 1e-4). This checks whether a
disappointing rendered result reflects the selection objective or an
export/serving discrepancy. Matching metrics does not prove exact latent
identity or perceptual quality.

The curation viewer publishes all twelve candidates and overlays approved
regions only during their accepted frame intervals. Curation records include
exact sample, preview and conditioning hashes. The trainer rejects an
incomplete decision set, changed sources, overlapping review prompts or
insufficient accepted scenes before loading the model.

## Research boundary

[Adaptive Video Distillation](https://arxiv.org/html/2603.21864) motivates
explicit temporal objectives and filtering training data.
[Radian](https://arxiv.org/html/2609.40037) tests decoded representation
supervision alongside on-policy DMD in another video architecture. Neither
paper establishes this H3 recipe. This experiment uses simple paired detail
and motion losses, not either paper's complete algorithm or an adversarial
discriminator. Nunchux's private H3 recipe remains undisclosed.
The [LPIPS authors' implementation](https://github.com/richzhang/PerceptualSimilarity)
supports backpropagating its frozen perceptual distance. It supplements the
pixel/edge objectives; it does not guarantee anatomical correctness or solve
teacher/student motion-phase differences.
