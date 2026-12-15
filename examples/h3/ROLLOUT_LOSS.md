# Training on the final hand motion of an eight-step FP4 rollout

**Keep the unmodified FP4 model.** The strongest trained checkpoint
cost about 13 ms more per clip. It changed the motion, but the improvement
on the first guitar seed was brief. Violin fingering still smeared and a
second guitar clip showed a wider finger gap during the shift.

[Open the local comparison](http://127.0.0.1:8766/rollout-loss/).
The two menus show current FP4, final-hand-loss training, native50 and
the previous on-policy fit. Each comparison shares its seed and prompt.
The native model can follow a different motion path. This was a visual
review of selected frames and clips with the model labels visible.

## Paired performance

Seven RTX 5090s ran sequence-parallel denoising and parallel video
decoding. The eighth handled auxiliary work. All eight reported PCIe
Gen4 ×16 when sampled at or above 50% utilization. The workload was
1344×768 at 24 fps, 124 frames, stereo audio and streaming NVENC.
The 51 requests included three repeats of each arm on eight prompt
and seed pairs, plus three selection renders. We excluded selection,
the first call per arm and seed, startup and component loading.
Each arm had 16 warm measurements with fresh text encoding.

| Warm median, seconds | Current FP4 | Update 2 |
| --- | ---: | ---: |
| Text encoding | 0.200 | 0.200 |
| Denoising | 9.866 | 9.868 |
| Video decoder | 1.334 | 1.346 |
| Audio decoder, overlapped | 0.549 | 0.554 |
| Prompt to decoded audio and video | 11.446 | 11.457 |
| Prompt to stereo MP4 | **11.562** | **11.575** |

The median paired change was +15.4 ms. The candidate was faster on
two of eight seeds. A 12.946 s control render on face seed 2001
raised the control mean. It remains in the data. Repeats within
each arm matched exactly in both latent streams, raw video, raw audio
and MP4 bytes. All 24 controls reproduced the prior study's outputs.
The three selection scenes reproduced the trained suffix endpoints
exactly in both streams, starting the benchmark from initial noise.

## Quality

- Guitar 1002, frame 95. The [moving edge](results/rollout-loss-edge.json)
  narrows from 17.0 to 12.7 pixels with one contrast threshold pair and
  from 11.2 to 8.7 with the other. At frame 96 the two pairs disagree.
  Blur is still visible during the fast movement.
- Guitar 2002, frames 70–75. The [finger gap](results/rollout-loss-separation.json)
  looks darker at 71–72, but spreads at 72–74 under both measurement
  spans. The measured shadow can change with lighting and pose.
- Violin 1003, frames 74–77. The tips still merge as they cross the
  strings. More separation appears near frame 80. Violin 2003 has
  no consistent gain in definition. Neither close watch grip shows a
  clear improvement. The moving ukulele thumb still blurs.
- Face 1001 spoke the requested line in both versions. Face 2001
  garbled the final word “bag” in both. Unprompted Whisper-small
  transcribed “popping” for current FP4 and “having” for the candidate.
  SyncNet estimated identical offsets within each pair, −1 and +1 frame
  respectively at its 25 fps analysis rate. Watch speech was transcribed
  correctly but face tracking there gave inconclusive sync estimates.

All 51 MP4s had uniform frame timestamps at 24 fps and finite 32 kHz
stereo audio with no detected clipping. See the [per-clip timings,
hashes and quality checks](results/rollout-loss-acceptance.json).

### Limits of the score

With the production FP4 decoder, the new hand loss on the three selection
prompts rose from 0.01921 to 0.13286. All four tracked regions scored
worse. This score anchors contours to the original hand, and two regions
started near zero. A realistic change in placement can therefore hurt the
score. Conversely, it rewarded an injected pinch at the marble contact.
Only 31 of 32 injected defects made the candidate score worse with the
target fixed. This is a failed post-training check.

The older motion-energy score fell from 0.06324 to 0.05466. It also
rewarded a synthetic 25% trail on one button track and failed its own
post-training check. Neither metric alone is adequate for promotion.

## Reference modes

Both eight-step reference models ran unchanged with one and two images.
The T2VA filter is never applied to either route. The latency figures
above do not apply to these separate runners.

| Denoising only, seed 821 | One image | Two images |
| --- | ---: | ---: |
| Dedicated SMD8 Ref2VA | 191.07 s | 189.50 s |
| VDN DMD8 Ref2VA-like | 159.36 s | 152.67 s |

All four runs matched the original reference fixtures in both video
and audio tensors and in MP4 bytes. One-image VDN differs from the
previous on-policy study. The glass beside the laptop is visible this
time. One successful replay does not resolve that intermittent variation.
[View reference clips locally](http://127.0.0.1:8766/rollout-loss-references/)
or inspect the [reference receipts](results/rollout-loss-references.json).

## Training result

The seven original audio and video endpoints and all ten hand windows
replayed exactly with zero correction. Fitting took 515 seconds after
model setup. We independently recomputed each signed perturbation,
gradient estimate, update and checkpoint score from the saved records.

| Update | Training loss | Selection loss |
| --- | ---: | ---: |
| 0, current FP4 | **0.06438** | **0.02110** |
| 2 | 0.21728 | 0.11412 |
| 4 | 0.22537 | 0.13609 |
| 6 | 0.24959 | 0.14413 |
| 8 | 0.24550 | 0.12662 |

Even the best of the 16 signed probes scored 0.19670 on the four training
prompts. The best trained checkpoint was update two. Its hand loss alone,
excluding both drift penalties, was 0.11158 on the selection scenes.
The unmodified sampler had the lowest loss. A larger number here
does not measure how much worse a video looks to a person.

### What happens when the edit is smaller

These controls kept the selected weights fixed. Scale means the factor
applied to the velocity correction after its tanh. Each row is a fresh
replay of the remaining joint steps on three selection prompts.
Changes are relative L2 versus the current endpoint, averaged by scene.
The hand score uses the frozen crop decoder and excludes drift penalties.

| Intervention | Video change | Audio change | Hand loss |
| --- | ---: | ---: | ---: |
| Disabled | 0 | 0 | 0.02110 |
| Steps 4–7, full scale | 9.97% | 15.73% | 0.11158 |
| Steps 4–7, 1% | 10.47% | 15.88% | 0.14537 |
| Steps 4–7, 0.01% | 10.52% | 15.08% | 0.11285 |
| Step 4 alone | 10.13% | 16.85% | 0.11461 |
| Step 7 alone | 6.08% | 5.58% | 0.08289 |
| Step 7 alone, 1% | 6.08% | 5.60% | 0.09127 |

At 0.01% strength, the video state after step four differed by just
3.1–5.6 × 10⁻⁹ in relative L2. The *next* video velocity differed by
7.61–9.19% before its own correction. These exact forward evaluations
give poor local gradient estimates for this fit. Most of the endpoint
movement persisted when shrinking the direct correction 10,000-fold.
[Fitting, controls and perturbation data](results/rollout-loss-training.json)

### Is the amplification coming from INT8 peer traffic?

We repeated evaluation five with the same 0.01% edit to the step-four
prediction. For each transfer mode, compare edited and unedited video
inputs with identical audio, text, weights and attention. Both QKV
and attention return packets use the stated precision. Each unedited
repeat reproduced both velocities exactly. The INT8 velocity differences
also matched the previous independent sensitivity measurement.

| Measurement, mean over three prompts | INT8 packets | Lossless BF16 packets |
| --- | ---: | ---: |
| Tokens changed at the first block input | 976 | 976 |
| Tokens changed after block 1 | 11,679 | 7,301 |
| Tokens changed after block 2 | 37,770 | 37,770 |
| Hidden state relative L2 after block 2 | 2.18% | 1.95% |
| Step-five video velocity relative L2 | **8.41%** | **8.09%** |

Counts cover all unpadded tokens on all seven ranks. A token counts
when any channel differs. Every token differed by block two, including
with lossless peer packets. The paired difference in final velocity
sensitivity was 0.32 percentage points. This measures sensitivity,
not image quality. It rules out peer quantization as a necessary cause
of this amplification. It cannot distinguish quantized linear layers,
VC arithmetic or the denoiser's inherent sensitivity.
[Block-by-block measurements](results/rollout-loss-layers.json)

The next useful diagnostic is the same paired input on a matched
BF16 SMD8 step with and without VC, comparing against FP4 in both
attention modes. Measure changes within each precision choice. Keep
the eight-step production path fixed during that test. Before another
fit, require a loss that can rank plausible alternative hand shapes
and reject the observed pinch and trail on previously unseen clips.

## What is being optimized

The [on-policy experiment](ON_POLICY.md) fit local velocity targets. This
experiment gives the optimizer a score only after the last denoising
evaluation and the hand crop decoder. It uses the unchanged production
SMD8 rank-32 FP4 denoiser, eight VC evaluations, SP7, the same INT8 peer
packets and separate video and audio noise schedules.

The trainable part is a small spatiotemporal filter inside the video
velocity prediction. At each intervened step it estimates clean video
latents from the current state and velocity. It takes three residuals
from that estimate, using a 3×3 spatial mean, a three-sample temporal
mean and the temporal residual of the spatial detail. Two groups of
three scalar weights control steps 4–5 and 6–7 respectively. A tanh
bounds each direct change to 0.015 in velocity units. The audio velocity
has no direct edit. Later joint evaluations can change both streams.
Step eight has no correction. The backbone and decoders are frozen.

### Exact forward replay and approximate gradients

- Reuse the state and unmodified prediction at step four from the saved
  SP7 trajectories. Those calculations are independent of all six
  coefficients. Apply the intervention, advance the two Euler states,
  then run model evaluations 5–8 again for each perturbation. Every
  changed state feeds the next model call. No later velocity is cached.
- Compare a zero-coefficient replay to each original final video and
  audio latent and to every original decoded training crop. Require
  exact equality before updating. Keep the four review prompts out of
  fitting and selection.
- The deployed low-bit kernels expose no full backward path. Use two
  symmetric evaluations of the actual forward computation to estimate a
  directional derivative. For direction `u` and radius `h`, the gradient
  estimate is `u (L(w+h u) − L(w−h u)) / (2h)`. Each side includes all
  four training prompts. The eight sign directions form an orthogonal
  design across the six coordinates. The center moves after each pair,
  so these are approximate gradients at different points. No automatic
  differentiation through the transformer is claimed.
- Use a bounded normalized update with radii 0.18 then 0.105 and
  learning rates 0.075 then 0.04. Evaluate the unperturbed weights after
  updates 2, 4, 6 and 8 on all scenes. Pick the lowest selection loss
  **among trained candidates** for the serving comparison. Keep the
  unmodified zero row as an independent acceptance threshold.
- There are 99 full remaining trajectories, including seven initial
  replays, 64 paired training evaluations and 28 checkpoint evaluations.
  That is 396 new joint denoising calls before the separate sensitivity
  measurements. All timed requests start at the initial noise and run
  the full eight evaluations.

### Final decoded loss

We used the same ten annotated moving fingertip and nail regions as
the prior study. Piano, tapping, cards and typing contribute six tracks.
Ukulele, marbles and buttoning contribute four tracks for model selection.
The review set covers guitar, violin, a pocket watch and a face speaking,
each at two seeds. Earlier studies also inspected these prompts.

We decode only the selected temporal chunks and spatial windows during
training with the frozen native crop decoder. The final production
comparison uses the full FP4 decoder. A local search around each annotated
point follows the candidate's low-frequency appearance up to three pixels
in each axis. Dynamic programming penalizes rapid changes in displacement.
Integer offsets avoid interpolation blur. The alignment can fail when
the hand changes shape or travels farther than the search window.

Native50 tracks contribute contrast-normalized detail strengths. The
student's original hand supplies the target pose and edge directions.
This avoids treating a differently posed teacher hand as a pixel match.
It also means the loss can prefer an existing anatomical mistake. Signed
gradients at two spatial scales and their temporal differences measure
contour strength and agreement. The loss includes noise and tracking
jitter penalties. The optimizer also pays 0.15 times squared relative
video drift and 0.04 times squared relative audio drift. We average
tracks within a scene, then scenes equally.

Before any updates we tested ten tracks, two decoder paths and eight
defects. All 160 increased the corresponding score. The defects included
two blur sizes, two trail strengths, a double edge, a local pinch, temporal
jitter and noise. This test measures sensitivity to artificial defects
on the original crops. The post-training audit repeats it on candidate
pixels with the original target fixed.

## Reproduction

Use the pinned H3 experiment environment and frozen assets from the
earlier geometry and on-policy runs. A fresh output directory is required
for each new training run. Start in the repository root.

```bash
export H3_RUN_ROOT=/mnt/nvme0/h3-svdquant-20261211
study="$H3_RUN_ROOT/artifacts/rollout-loss"
python="$H3_RUN_ROOT/.venv/bin/python"
export PYTHONPATH="$PWD:$PWD/examples/h3:$H3_RUN_ROOT/ComfyUI"
CUDA_VISIBLE_DEVICES="" "$python" examples/h3/rollout_gate.py --root "$H3_RUN_ROOT"
bash examples/h3/run_rollout.sh train
bash examples/h3/run_rollout.sh benchmark
H3_MOTION_EXPERIMENT=rollout bash examples/h3/run_motion_audit.sh serving
H3_REFERENCE_STUDY="$study" bash examples/h3/run_hand_detail_references.sh
H3_REFERENCE_STUDY="$study" bash examples/h3/run_motion_audit.sh references
bash examples/h3/run_rollout.sh layers
```

The benchmark command measures sensitivity before warm-up. It then
releases the crop decoder and runs a full warm-up. Only the paired
requests contribute to the reported timing. The reference audit returns
a failure if any original fixture differs. Its viewer is built even
if that happens. The serving audit likewise returns a failure on the
older motion-energy check described above. The layer diagnostic only
requires the completed training and sensitivity records.
