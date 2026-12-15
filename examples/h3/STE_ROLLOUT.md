# Motion-aware training through the FP4 and VC denoising steps

The [follow-up study](POSE_QAT.md) trains existing SVDQuant rank
factors on local contours verified against native50.

**Keep the current SMD8 FP4 model with VC on all eight steps.** The
joint correction produced an extra finger trail while the last-step
correction left the blur in place. Neither saves enough time to
matter. Both are available only in the diagnostic launcher.

## Video review

The [local comparison](http://127.0.0.1:8766/ste-rollout/) covers
11 prompt and seed pairs, with the current model and joint correction
shown first. Either menu also offers the last-step correction,
native BF16 at 50 steps and the previous rollout fit. The last three
pairs were used for checkpoint selection. Each player offers frame
stepping, quarter speed, sound selection and a 3× inspection button.

- [Watch, seed 1004](http://127.0.0.1:8766/ste-rollout/#g2).
  Inspect frame 59, then step forward. A faint reddish finger-shaped
  trail appears above the crown with the joint correction. It is
  absent at that position in both the unchanged and final-step versions.
- [Guitar, seed 1002](http://127.0.0.1:8766/ste-rollout/#g0).
  During the chord change the joint finger's [edge width](results/ste-rollout-edge.json)
  increased from 21.50 to 26.75 px at frame 96 and decreased from
  9.43 to 7.60 px at frame 97, using luma levels 50 and 105. Both
  directions persisted at levels 60 and 100. This local measurement
  depends on the position of the finger and the background.
- [Violin, seed 1003](http://127.0.0.1:8766/ste-rollout/#g1).
  Fingertips still run together during frames 74–78. With seed 2003
  the joint version occasionally separates the fingers more clearly,
  but the tips still smear in motion. On the selection clips the
  ukulele strum remains blurred and the fingertips at the marble
  and the button shift slightly.

These observations come from reviewing the matched MP4 crops, including
all eight review pairs and all three selection pairs. This was an
unblinded inspection. Different motion and composition in native50
make its pixels an unreliable direct target.

## Matched end-to-end benchmark

The [serving records](results/ste-rollout-acceptance.json) cover
78 full requests at 1344 × 768, 124 frames, 24 fps, on eight RTX 5090
GPUs. Seven ran sequence-parallel denoising and decoding. The eighth
handled auxiliary work. Every sampled link under load reported PCIe
Gen4 ×16. All arms used the same SMD8, VC8, INT8 peer transfers,
text encoding, stereo audio and NVENC export.

Eight review seeds × three arms × three repeats gave 72 renders.
The first call per seed and arm was excluded. Six extra selection
renders were compared with archived controls and excluded from
timing. All repeated review renders matched in both latent streams,
decoded video and audio, and final MP4 bytes within each arm. The
24 current-model renders also matched the previous study.

| Arm | Median through MP4, 16 warm calls | Median denoising | Median paired change by seed | Mean raw PSNR vs current |
| --- | ---: | ---: | ---: | ---: |
| Current FP4 | 11.569 s | 9.846 s | — | — |
| Joint, steps 4–7 | 11.545 s | 9.840 s | −17 ms | 32.87 dB |
| Final step, update 4 | 11.563 s | 9.844 s | −12 ms | 47.38 dB |

The timing ranges overlap. PSNR describes differences from the
unchanged FP4 output. It does not measure fidelity to native50.
The joint correction changed the video and audio latents by 10.35%
and 18.43% mean relative L2 on the eight review seeds. The last-step
correction changed video by 0.019% and preserved the raw audio exactly.
See the [per-scene crops](results/ste-rollout-crops.json) and
[summary](results/ste-rollout-summary.json).

## Quality checks and decision

No joint trial improved the hand loss on any of the seven matched
scenes across the 12 signed trials. The result holds with the drift
penalties removed. The 84 comparisons reuse the same seven scenes.
The [exported joint replay](results/ste-rollout-replay.json)
reproduced all four crop losses and six drift values on the frozen
training decoder with zero measured error. The selected final-step
version reproduced its saved selection latents exactly.

The production decoder gives a separate [hand measurement](results/ste-rollout-endpoints.json).
This score uses the original served crop as the spatial reference.
Each of the three selection scenes has equal weight. Lower is better.

| Arm | Ukulele | Marbles | Buttons | Mean | Synthetic defects ranked correctly |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current FP4 | 0.0000 | 0.1609 | 0.0160 | 0.0590 | 32/32 |
| Joint | 0.4266 | 0.2861 | 0.5348 | 0.4159 | 30/32 |
| Final step | 0.1141 | 0.1795 | 0.0930 | 0.1289 | 32/32 |

**The post-training quality check failed.** On the joint output,
adding 3×3 blur on the ukulele crop reduced loss by 0.02888. Pinching
one button crop reduced it by 0.03166. The test remains a failure
in the audit. The [prior objectives](results/ste-rollout-cross-score.json)
also disagree on the final-step edit. Its anchored error fell from
0.2620 to 0.2265 while its energy error including the noise penalty
rose from 0.06324 to 0.06405. We therefore give greater weight to
inspecting actual movement. We have no reliable numerical measure of
finger anatomy here.

Before a larger fit, score a blinded set of real edits against human
rankings of finger separation and trails. Check hand pose correspondence
before using a native50 edge as a geometric target. Reusing the
current model's contour as the spatial target can preserve errors
that the fit should repair.

### Speech and reference inputs

All 78 outputs decoded with regular frame timestamps, finite stereo
at 32 kHz and no clipped samples. Whisper-small, without the prompt,
returned the same words across the three arms for each speech seed.
Both watch seeds and face seed 1001 matched the requested words.
Face seed 2001 produced “blue paper popping” in the transcripts
instead of “blue paper bag” in all three versions.

For the two face close-ups, SyncNet estimated −1 frame on seed
1001 and +1 frame on seed 2001 across all three versions at the
tool's resampled 25 fps. Confidence ranged from 3.72 to 6.04.
The watch clips yielded low confidence (0.35–0.47) and inconsistent
offsets. They are inconclusive. Neither speech recognition nor this
offset estimate establishes subjective audio quality.

The [reference checks](results/ste-rollout-references.json) cover
dedicated SMD8 Ref2VA and VDN's FL2VA-based reference route. Their
code hashes were checked and archived one- and two-image results
matched the original video, audio and MP4 fixtures. These routes
were not rerendered or timed here. The new training and inference
entry points accept only text-to-video inputs.

## What was trained

This experiment tests the [step-five sensitivity finding](STEP5_PRECISION.md).
A ten-thousandfold reduction of the earlier residual had still moved
the final video latent by about 10%. We replaced finite differences
with a straight-through estimate of the gradient. The goal was to
learn a small, fast correction to the already quantized model. We
froze all base weights, including the rank-32 SVDQuant factors.

### Joint correction

- The same four prompts train the correction, with six tracked hand
  regions in piano, tapping, playing cards and typing. Four regions
  in ukulele, marbles and buttons select or diagnose checkpoints. The
  eight review prompt and seed pairs never contribute model gradients.
- We reuse the existing native50 clips. The native tracks provide
  contrast-normalized strengths of edges and changes in moving edges.
  They do not supply corresponding finger coordinates. The original
  student supplies spatial phase. The loss registers each moving patch
  over a ±3 pixel window. Signed edge direction, curvature, high-frequency
  noise and abrupt offset changes constrain the result.
- The first two versions of this loss failed two and one of 240
  injected defects respectively. In particular, restoring contrast
  could compensate for distorting a fingertip. The signed contour
  term fixed that case. The third version passed 240/240 checks on
  ten original crops, ten production crops, four prior candidate
  crops and six additional action clips. The latter use their own
  unaltered patches to test synthetic damage. These checks influenced
  the design. They cannot certify anatomical correctness.
- The trainable correction has six coefficients for spatial, temporal
  and combined detail, shared over steps 4–5 and 6–7. We replay the
  unmodified prefix through the fourth prediction. The changed
  state enters steps 5–8, including the joint video and audio model,
  using the real rank-32 FP4 projections, VC attention, INT8 packets
  and fused SwiGLU. A frozen native decoder supplies differentiable
  hand windows from the final video. All seven original endpoints
  and all ten unmodified decoded crops matched exactly.
- For each training scene we recompute the last four evaluations,
  one at a time, in reverse order. All 16 recomputations reproduced
  the two original predictions exactly. The [backward pass](ste_backward.py)
  uses the actual residual states before attention and MLP, plus
  FP4 QKV and FC1 values. Linear gradients use the released fused
  BF16 SMD matrices streamed from host memory. Dense BF16 FlashAttention
  approximates the derivative of VC. The two packet roundings use
  identity derivatives. FP32 accumulates the residual gradients
  through both Euler schedules. This is a surrogate for the discrete
  kernels. The 800 block derivatives were finite.
- The [joint trainer](train_ste.py) computes one full-batch gradient at
  zero correction. At that point the direct input derivative of the
  correction and the derivatives of the two squared drift penalties
  vanish. We take a normalized negative gradient and try both signs
  with coefficient norms 0.005, 0.05 and 0.5. We keep zero if the
  training-selected descent step fails to beat zero on training and
  selection. No unsuccessful step seeds another update.

### Signed tests on the deployed path

Lower is better. Each value averages the three selection scenes, with
equal scene weights. Loss includes the hand objective and squared
relative video and audio drift weighted by 0.15 and 0.04. The signs
refer to travel along or opposite the predicted descent direction.

| Coefficient norm | Mean gradient, along | Mean gradient, opposite | Balanced, along | Balanced, opposite |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.06287 | 0.06287 | 0.06287 | 0.06287 |
| 0.005 | 0.37840 | 0.41313 | 0.32769 | 0.41825 |
| 0.05 | 0.37391 | 0.33144 | 0.32527 | 0.32400 |
| 0.5 | 0.31096 | 0.33292 | 0.36889 | 0.35810 |

The playing-card gradient had norm 0.222. The others were 0.039,
0.012 and 0.028. The original update predicted deterioration on two
training prompts. A [second test](ste_balanced.py) normalized each
scene's gradient to unit length before averaging. That gave a predicted
descent direction for all four prompts. It also failed on the actual
model. Across the 12 signed trials, selection video latent drift
averaged 9.95–10.44% within each trial, despite the 100× scale range.
The corresponding audio drift ranged from 15.37% to 17.34%.

The original training split selected the 0.05 descent step for a
diagnostic render. Its training loss rose from 0.19171 to 0.49777.
Its selection loss was 0.37391, including a hand term of 0.37121.
The anchor penalties explain little of that increase. We did not
choose the best-looking seed or the best selection loss among the
12 trials for rendering.

### Applying the correction once

A [separate comparison](train_ste_branch.py) reads the original
FP4+VC predictions without feeding edited inputs into the next step.
An FP32 residual collects three detail bands from each of steps 4–8
or from step 8 alone. It modifies only the final video velocity. The
original audio trajectory is unchanged. The frozen trajectory makes
the residual differentiable without approximating any subsequent
denoiser. We ran 24 full-batch Adam updates for each version and
independently replayed all 48 updates from saved gradients.

| Correction | Train | Selection |
| --- | ---: | ---: |
| Unchanged | **0.19171** | **0.06287** |
| Steps 4–8 features, update 24 | 0.18783 | 0.06812 |
| Step 8 features, update 4 | 0.19193 | 0.06370 |

Update four of the last-step-only variant was the best trained
checkpoint on the selection scenes. It was retained for review.
These residuals have 15 and three parameters respectively. Failure
of these small corrections cannot rule out joint quantization-aware
training of a larger part of the denoiser on a larger dataset.

## Reproduction

Use the pinned experiment environment with the [prior rollout
inputs](ROLLOUT_LOSS.md), prefix tensors, native50 pairs, prior serving
records and fused BF16 SMD export. This study writes to
`artifacts/ste-rollout`. Use a fresh output directory. No base checkpoint
is modified.

```bash
export H3_RUN_ROOT=/mnt/nvme0/h3-svdquant-20261211
cd "$H3_RUN_ROOT/nunchaku"
export PYTHONPATH="$PWD:$PWD/examples/h3:$H3_RUN_ROOT/ComfyUI"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python="$H3_RUN_ROOT/.venv/bin/python"
CUDA_VISIBLE_DEVICES="" "$python" examples/h3/ste_gate.py --root "$H3_RUN_ROOT"
bash examples/h3/run_ste.sh train
CUDA_VISIBLE_DEVICES=7 "$python" examples/h3/train_ste_branch.py --root "$H3_RUN_ROOT"
bash examples/h3/run_ste.sh benchmark
CUDA_VISIBLE_DEVICES=0 "$python" examples/h3/ste_replay.py --root "$H3_RUN_ROOT"
status=0
H3_MOTION_EXPERIMENT=ste bash examples/h3/run_motion_audit.sh serving || status=$?
"$python" examples/h3/summarize_ste.py "$H3_RUN_ROOT/artifacts/ste-rollout"
echo "Acceptance status $status"
CUDA_VISIBLE_DEVICES=7 "$python" -m pytest -q \
  examples/h3/test_{ste,step5_precision,rollout,policy,geometry,motion_acceptance,motion_loss,hand_detail_loss}.py
```

For this run the independent residual fit on GPU 7 overlapped the
joint backward pass on GPUs 0–6 after the seven exact baseline replays.
Neither fit overlapped the timed benchmark. The balanced-gradient
test runs before warm-up, then releases the training decoder.
`run_ste.sh` activates the diagnostic entry point only for this job.
Standard T2VA and both reference launchers remain independent.

The first live attempt stopped because the IPC buffers created during
inference could not be updated outside PyTorch inference mode. The
successful run scopes inference mode to the deployed model call and
keeps the backward work separate. This required no serving kernel changes.

On this run the audit finishes the independent media, speech and
lip-sync checks, then returns status 1 for the two misranked defects.
The [summary script](summarize_ste.py) checks provenance, trial counts,
decoded media, and the review files. It reports the failed tests
without overriding that status. All 62 software tests passed, including
a CUDA attention derivative test against a dense autograd reference.

The numerical records include the [preflight](results/ste-rollout-gate.json)
and [training trajectories](results/ste-rollout-training.json).
In the serving JSON, `motion` in `timing` refers to the final-step
correction. The same key under `joint_timing` contains the joint arm.
The individual requests identify all three arms explicitly.
