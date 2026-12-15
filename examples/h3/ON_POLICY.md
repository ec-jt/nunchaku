# Native H3 supervision on eight-step FP4 trajectories

**Retain the existing FP4 model.** The trained projections reduced the
teacher error and kept essentially the same latency. They did not
consistently improve fast fingers. A change that helped the start of one
guitar shift blurred the leading edge on the other seed. The last word
of the harder speech sample remained unclear.

[Open the local viewer](http://127.0.0.1:8766/on-policy/) to compare the
current model, trained model, native BF16 at 50 steps and earlier correction.
The first eight scenes are review prompts. The last three contributed to
checkpoint selection. The visual assessment is unblinded.

## Matched benchmark

One resident process on eight RTX 5090s interleaved three calls per
version for each of eight prompt and seed pairs. The first call in each
cell and three additional selection renders were excluded from timing.
This leaves 16 warm observations per arm from 51 full requests. Each
call includes fresh text encoding, 1344×768 video with 124 frames,
stereo audio and streaming NVENC export. Seven GPUs ran the sequence-
parallel transformer and video decoder. GPU eight handled auxiliary
work. All eight showed PCIe Gen4 ×16 in every sample with at least 50%
utilization. Startup and model loading are excluded.

| Warm median, seconds | Current FP4 | First fit |
| --- | ---: | ---: |
| Text encoding | 0.201 | 0.201 |
| Denoising | 9.796 | 9.791 |
| Video decoder | 1.343 | 1.332 |
| Audio decoder, overlapped | 0.548 | 0.564 |
| Prompt to decoded audio and video | 11.366 | 11.377 |
| Prompt to stereo MP4 | **11.493** | **11.502** |

The MP4 medians differ by 8.8 ms (0.08%). The median paired change was
+4.3 ms across seeds. Three of eight were faster. The paired changes
ranged from −28.7 to +58.4 ms. This gives no clear speed advantage.
Some stages overlap. All within-arm repeats match for both latents,
both raw decoder outputs and MP4 bytes. All 24 control requests match
the prior study on the same five hashes. The three selection renders
match the selected capture's audio and video tensors exactly.

## What to inspect

- **Guitar 1002 at 4.0 s.** The left [finger edge](results/on-policy-edge.json)
  spreads over 24.0 pixels versus 21.5 in the control at frame 96 with
  50–105 luma crossings. Both tested threshold pairs show a wider edge
  through frame 99. The result depends on contrast and position.
- **Guitar 2002 at 3.0 s.** The [gap between fingers](results/on-policy-separation.json)
  looks darker and a little narrower at frames 71–72, then wider in
  frames 73–74. This shadow alone does not identify an anatomical error.
- **Violin 1003 near 3.1 s.** Adjacent fingers still merge in frames
  74–77. More space opens in frames 79–81. The second violin seed shows
  shifting contact without a consistent improvement. Native50 changes
  pose and timing. Its guitar also shows some motion blur during a shift.
- **Watch 1004 at 2.46 s.** I do not see the raised trail above the crown
  from the earlier geometry experiment. Neither seed gives a clearly
  sharper moving grip than the unchanged model.
- **Selection clips.** The average motion-energy error fell from 0.06324
  to 0.05347. The entire gain came from marbles. Ukulele and buttoning
  worsened on this diagnostic. The original position-sensitive loss
  also increased from 0.262 to 1.079. All 20 synthetic degradations and
  120 noise probes were penalized. No such proxy establishes correctness
  on a moving hand.

## Audio and media

All 51 files had 124 uniformly timed frames at 24 fps and finite,
unclipped 32 kHz stereo audio. The audio changed within each matched
pair. Relative waveform L2 ranged from 0.20 to 0.86. This metric is
sensitive to timing and phase. The ASR and listening checks were more
informative for the two speaking prompts.

- Seed 1001 clearly asks for the blue paper bag in both versions.
  Seed 2001 still garbles the last word. Unprompted Whisper-small
  transcribed it as “popping” for the current version and “bbq” for
  the trained one. The watch sentence was transcribed correctly in all
  four sampled watch clips.
- SyncNet estimated −1 frame for both versions of face seed 1001 and
  +1 frame for both versions of face seed 2001 at its 25 fps analysis
  rate. The watch tracks end early with low confidence. Their lip sync
  remains inconclusive.

[Per-request timing, audio, repeatability and crop evidence](results/on-policy-acceptance.json)

## Reference routes

Both separate eight-step runners completed. They use their own attention
and weights. The T2VA projection experiment and its 11.5 s timings do
not apply to them.

| Route, seed 821 | One image, denoise only | Two images, denoise only |
| --- | ---: | ---: |
| Dedicated SMD8 Ref2VA | 175.65 s | 189.44 s |
| VDN DMD8 Ref2VA-like | 158.67 s | 153.03 s |

The strict audit **failed for one-image VDN**. Compared with the original
fixture, relative latent L2 was 26.94% in video and 22.84% in audio. The
glass beside the laptop is absent in the rerun. The rerun matched
the previous geometry study's alternate latents and MP4 exactly. Both
dedicated cases and two-image VDN matched the original video and audio
tensors. All four MP4s match the previous geometry study.

[Compare reference clips locally](http://127.0.0.1:8766/on-policy-references/)
or inspect the [reference hashes and timing](results/on-policy-references.json).
The last command below returns a failure status when any original
fixture differs, after building the comparison viewer.

## Implication for the next experiment

The correction learned the local objective, but the end result still
depends heavily on the later denoising trajectory. Increasing the number
of fits on these same four prompts looks unlikely to address that.
Before a larger training run, measure whether a loss evaluated after
replaying the remaining steps can consistently rank corrections by
visible hand separation. Keep actual FP4 and VC rollouts for acceptance.
Use moving crops from the candidate itself and speech checks on both seeds.
The fixed teacher targets cannot account for different hand timing.

## Prediction accuracy

Both rounds completed, including 56 native queries and 14 actual
eight-step FP4 trajectories. The unmodified replay matched all seven
previous baselines exactly. All 112 joint Euler transitions recomputed
exactly across the two rounds. The largest projection replay error
over the two sampled datasets was 0.000062 in video, zero in audio.

| Relative midpoint MSE on three selection prompts | Video | Audio | Weighted |
| --- | ---: | ---: | ---: |
| Original projections | 1.00000 | 1.00000 | 1.00000 |
| First fit on original states | 0.97652 | 0.99791 | 0.98186 |
| First fit on refreshed states | 0.97666 | 0.99771 | **0.98192** |
| Second fit on refreshed states | 0.97665 | 0.99788 | 0.98196 |

The last two rows compare the same sampled inputs and targets. The
tiny difference selected round one for rendering. The second fit used
the same regularization settings as the first. It added little.

There is a separate way to check whether the initial improvement
survived a fresh generation. Take **all** 37,296 video rows and 414
audio rows in each step, including the video rows omitted by fitting.
Compare each model to the teacher on its own trajectory. Average the
per-step ratios equally across the three selection scenes. Video MSE
fell 1.75% and audio MSE fell 3.36%. Audio error rose 2.10% for the
button scene. The teacher targets moved between these evaluations.
These are local velocity errors and cannot establish how fingers
or speech improved.

Even the bounded update produced 9.6–11.1% relative L2 change in final
video latents and 13.0–24.0% in audio on the selection prompts. Applying
one step's correction to the original state had little predictive power
for the direction of the final change. Mean video cosine similarity by
step was 0.050, 0.048, 0.042 and 0.040. This compares an individual
step's edit at sampled rows against the full rollout with *all four*
edits and their interactions. It does not isolate each step's causal
effect. See the [per-query and fitting records](results/on-policy-training.json).

## What the teacher sees

The [earlier correction](EARLY_GEOMETRY.md) learned against the native
model's own states. We changed which states reach the teacher. Every
target here uses a segment from an actual SP7 SMD rollout with the
rank-32 NVFP4 export, VC on every step and INT8 peer packets.

- Fit on piano, tapping, cards and typing. Use ukulele, marbles and
  buttoning for selection. The eight review clips use four separate prompts
  and two seeds. Those prompts have been used to inspect earlier studies.
- Verify the hashes of all ten initial transformer inputs for every scene
  against its stored native50 request. The seed, prompt, token layout,
  conditioning, latent order and initial noise must match.
- For each of steps 4–7, take the midpoint in unshifted schedule time.
  Shift video by 12 and audio by 3, giving different fractions of the
  two Euler segments. Interpolate each state using its actual FP4 velocity.
  Preserve both streams and the original text when querying the native model.
  Negate the native vector field to match the sampler's sigma direction.
- Each round uses 28 individual native queries. Two independent workers
  each place the frozen BF16 model across four devices by layer. These
  are single vector-field evaluations with no adapter or extra guidance.
  The 50-step clips for visual review were already available. This run
  does not time a full TP2×SP4 native render.
- After the first fit, run the sampler again, including the updated
  projections. Recompute all 28 query points and teacher targets from
  that rollout. Evaluate both fits on the same refreshed inputs.
  Selection compares the average of per-step, per-scene relative errors
  with weights of 75% for video and 25% for audio. The baseline score is 1.
  This chooses which trained arm to render. Visual acceptance is separate.

A midpoint velocity is an estimate of what one coarse step should do.
The teacher may also steer a state back towards its own distribution.
There is no paired ground truth for the correct finger geometry here.
This tests one form of on-policy regression. It does not implement
adversarial distribution matching, backpropagation through all eight
steps or a proprietary Nunchux recipe.

## What we fit and serve

We capture 4,096 uniformly sampled video rows and all 414 audio rows
per scene and step from the inputs of the two final linear layers.
Row indices are fixed across rounds. The two training matrices have
65,536 and 6,624 rows, each with 5,376 features. The four training scenes
are the independent examples. Nearby rows are strongly correlated.

Each output has a separate rank-eight update, shared across steps 4–7.
There are 87,040 factor parameters in total. If the sampler velocity is
`s = -(X Wᵀ + b)` and the teacher velocity is `t`, the training target for
`X ΔWᵀ` is `s - t`. Normalize each segment by its base residual RMS. Solve
ridge regression with Cholesky, then project the fitted map onto the top
eight directions of the regularized output covariance. Try three penalties
of 1, 10 and 100 times the mean diagonal of the design Gram matrix.
Select separately for each stream using its three selection prompts.

Limit the largest training segment's relative RMS change to 1% for
video and 0.5% for audio. In round two refit the complete delta against
the original projection on refreshed features. These caps apply to
the direct projection change on sampled training rows. Later steps
can amplify or reverse an edit.

An opt-in runner installs the merged FP32 weights before step four and
restores the originals before step eight or on error. Neither output
projection gains another matrix multiply. The FP4 transformer, attention,
sampler, decoder and export path are unchanged. Controls and references
use the existing weights. Only T2VA accepts this experimental runner.

## Reproduction

Use the experiment checkout with the pinned ComfyUI and Diffusers
environments and the cached conditioning, native50 receipts, trace
files and baseline media from the linked studies. The commands create
fresh output directories under `$H3_RUN_ROOT/artifacts/on-policy`.
Keep completed runs separate. Run from the repository root.

```bash
export H3_RUN_ROOT=/mnt/nvme0/h3-svdquant-20261211
study="$H3_RUN_ROOT/artifacts/on-policy"
bash examples/h3/run_policy_teacher.sh 0
bash examples/h3/run_policy_student.sh capture 0
bash examples/h3/run_policy_fit.sh 0
bash examples/h3/run_policy_student.sh capture 1
bash examples/h3/run_policy_teacher.sh 1
bash examples/h3/run_policy_fit.sh 1
if grep -q '"best_trained_iteration": 2' "$study/training/selection.json"; then
    bash examples/h3/run_policy_student.sh capture 2
fi
CUDA_VISIBLE_DEVICES="" "$H3_RUN_ROOT/.venv/bin/python" examples/h3/audit_policy.py --root "$H3_RUN_ROOT"
bash examples/h3/run_policy_student.sh benchmark
H3_MOTION_EXPERIMENT=policy bash examples/h3/run_motion_audit.sh serving
H3_REFERENCE_STUDY="$study" bash examples/h3/run_hand_detail_references.sh
H3_REFERENCE_STUDY="$study" bash examples/h3/run_motion_audit.sh references
```

The captures and paired requests are distinct jobs. Only the last paired
serving job provides latency numbers. The first three candidates in the
review menus share the prompt and seed. Native50 can follow a different
motion path. The last menu option is the earlier geometry trial.
