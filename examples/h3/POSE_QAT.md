# Pose-matched quantization-aware training for H3

**Keep update 16 as an opt-in alternative for text-to-video.** The
matched-pose measurements improved and the rendered faces picked up
some definition. The fast guitar and violin changes still show merged
or smeared fingertips. The original FP4 path remains the default.

[Compare labelled clips](http://127.0.0.1:8766/pose-qat/) · [Hide labels and randomize sides](http://127.0.0.1:8766/pose-qat/?blind=1) · [Reference inputs](http://127.0.0.1:8766/pose-qat-references/)

The review links are local to the workstation. Both sides can also
show full BF16 at 50 steps and the earlier small joint correction.
For an offline review, open the index in the saved review directory
together with its media folder.

## Actual prompt-to-video performance

The [serving records](results/pose-qat-acceptance.json) cover
51 renders on eight RTX 5090 GPUs with PCIe Gen4 ×16 under load.
Seven GPUs ran sequence-parallel inference and decoding. The eighth
handled auxiliary work. Both arms kept SMD8, VC on all eight steps,
rank-32 FP4, INT8 peer packets, 1344 × 768, 124 frames at 24 fps,
fresh prompt encoding, stereo audio and NVENC export. We interleaved
three calls per arm on eight review seeds. Exclude the first per arm
and seed and three additional checkpoint-selection calls.

| Median of 16 warm calls | Current FP4 | QAT update 16 |
| --- | ---: | ---: |
| Denoising | 9.844 s | 9.842 s |
| Complete MP4 | **11.516 s** | 11.557 s |

The median MP4 time increased 41 ms (0.36%). The median of the
eight within-seed changes was +22 ms. Only one seed was faster.
All repeats matched in video and audio latents, raw decoded data and
MP4 bytes per arm. All 24 current-model controls matched the previous
run. The three new selection endpoints on physical SP7 were identical
to their locally emulated outputs in both streams.

On the eight review seeds QAT changed the video and audio latents by
6.35% and 5.29% mean relative L2. Mean full-frame PSNR relative to
the current output was 38.68 dB. These describe changes from current
FP4, without using native50 as a target.

## What to inspect

I reviewed [six sampled frames per scene](pose_review.py) with sides
randomized and recorded the [observations](results/pose-qat-review.json)
before reading the mapping. I had seen the controls in earlier
experiments. These are qualitative assistant judgments, with no
independent human votes. I preferred QAT in three of eight review
pairs, with five ties. The three selection scenes were assessed
separately.

- [Violin, seed 2003](http://127.0.0.1:8766/pose-qat/#g5).
  The center gap looks a little clearer around frames 71–73. The
  fingertips still blur. On seed 1003 both versions merge several
  contours around frames 75–77.
- [Guitar, seed 1002](http://127.0.0.1:8766/pose-qat/#g0).
  In the earlier edge test the 50–105 luma transition narrowed from
  17.04 to 11.93 pixels at frame 95. At 96 it widened from 21.50 to
  22.08, while the narrower intensity range produced the opposite
  ranking. Both still smear. On seed 2002 at frame 72 the finger
  shadow deepened from 43 to 51.5 levels at a 20-pixel span, with
  the same 18-pixel width. Position and illumination affect both
  measurements. See the [guitar and audio data](results/pose-qat-summary.json).
- [Watch, seed 1004](http://127.0.0.1:8766/pose-qat/#g2).
  Neither version shows the pronounced raised trail at frame 59
  seen with the [previous joint fit](STE_ROLLOUT.md). Seed 2004 is
  still soft around the pinch.
- [Faces, seeds 1001](http://127.0.0.1:8766/pose-qat/#g3) and
  [2001](http://127.0.0.1:8766/pose-qat/#g7). Lip and tooth
  boundaries look slightly sharper with QAT.
- Among the three selection clips I preferred QAT for the fingertip
  by the marble. The moving ukulele thumb blurred in both, and the
  button clip was effectively tied. The [two prior scores](results/pose-qat-cross-score.json)
  disagreed. The energy objective improved from 0.06324 to 0.04053
  and the anchored objective worsened from 0.26197 to 0.39985.
  Neither establishes correct anatomy. The [old energy diagnostic](results/pose-qat-checks-served.json)
  passed all 20 injected defects and 120 noise samples.

### Audio and reference conditioning

All 51 clips decoded with regular timestamps, finite 32 kHz stereo and
no clipped samples. The eight speech transcripts matched between arms.
I listened to the two trained face clips. Seed 1001 ends in “bag”
and 2001 still sounds like “popping”. The transcription also contains
the latter error on the original. SyncNet reported the same face
offsets for both arms (−1 and +1 frames at 25 fps). The two watch
clips have low confidence and inconclusive lip sync.

We reran both dedicated SMD8 Ref2VA and VDN's FL2VA-based reference
mode with one and two images, seed 821. All four matched the prior
video latents, audio latents and MP4 checksums exactly. The two
reference models remain separate eight-step routes. The new factors
apply to text-to-video only, and the text-to-video latency figures
exclude these reference runs. This is a repeatability check on these
fixtures. It does not establish general reference fidelity.

## What improved on matched poses

The lowest mean selection objective was at update 16. The objective
includes latent terms. The hand loss alone is reported separately.
We weighted each of the three selection scenes equally and each crop
within its scene equally. All the values below use native50 inputs
at the last step, then the frozen native decoder. These numbers do
not describe improvement on independent prompt-to-video generation.

| Update | Selection objective ↓ | Hand loss ↓ | LPIPS ↓ | Motion MAE ↓ | PSNR ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current | 0.43007 | 0.41037 | 0.11159 | 0.01322 | 33.86 dB |
| 4 | 0.41587 | 0.39120 | 0.11040 | 0.01332 | 33.87 dB |
| 8 | 0.38365 | 0.36018 | 0.10709 | 0.01297 | 33.95 dB |
| 12 | 0.38015 | 0.35634 | 0.10735 | 0.01279 | 34.33 dB |
| 16 | **0.37113** | **0.34673** | **0.10582** | **0.01249** | **34.45 dB** |

The selected checkpoint reduced the total objective by 13.7% and
the decoded hand loss by 15.5%. Six of seven individual window losses
fell. VGG LPIPS, held outside the training objective, fell 5.2%.
The mean absolute error between corresponding RGB frame differences
fell 5.5%. Motion improved most on the marble crop. On buttons the
motion error rose from 0.00829 to 0.00848 and PSNR fell 0.20 dB
despite the lower overall loss. The clips selected the checkpoint.
Three scenes cannot support a general quality claim.

### Four failed perturbations

The selected version kept all seven windows aligned but only 52 of
56 synthetic defects increased loss. The original scored 56/56.
The [follow-up probe](results/pose-qat-defects.json) examines all four
failures on the ukulele clip. Relative to the native50 target, 3 × 3
smoothing reduced both RGB and motion errors on all three affected
windows. The trained output had stronger high-frequency diagonal
differences than native50 in those regions. On 8-3, however, LPIPS
worsened from 0.0950 to 0.1182 under smoothing. Adding a double
edge to 8-0 also reduced loss despite higher RGB and motion errors.
A score can reward an artificial trail even after pose alignment.
These findings do not justify applying a blur to the generated video.

The first export check compared Python tuples and integer keys directly
to their JSON equivalents and stopped. Comparing the serialized
representation fixed this. We reran the audit with the original
checkpoint and all weights intact.

## How the training pairs were verified

**Same seed did not give us the same pose.** We reused the existing
native50 trajectories and the corresponding unmodified eight-step
runs. There were eight curated clips out of 12 generated previously.
[Full-frame scans](pose_scan.py) found at least one hand in both
versions on only 127 of 992 frame pairs. Most detections came from
the piano scene. A detection in each video need not identify the same
hand. Detector misses in close-ups say little about anatomy.

We checked the actual hand regions instead. On the 27 curated windows,
the mean per-window similarity of signed gradients between the two
original videos never exceeded 0.319. None met the spatial and motion
criteria below. The same image coordinates often contained different
fingers, skin or background.

We used the stored native50 trajectory to obtain the joint video
and audio input at the eighth SMD noise level. The FP4 model took its
last step from there. For each pair we verified the schedule, prompt,
seed and equality of the native50 endpoint to the original teacher tensors.
The [cache](pose_cache.py) also replayed all eight ordinary student
endpoints against the physical SP7 run, with exact video and audio,
and verified all 27 unchanged student crops and 27 clean teacher crops.
A frozen differentiable decoder produced the same window in each arm.

- For each frame we spatially averaged grayscale intensity over 5 × 5 neighborhoods
  and compared signed horizontal and vertical differences four pixels
  apart using cosine similarity. The fixed location had to score at
  least 0.84 on average and 0.64 on its worst frame.
- We required cosine similarity of at least 0.65 between the signed
  frame differences over the whole window. Very little motion in
  both clips (RMS below 0.008) qualified as static.
- Twenty-five of 27 windows passed with the native50 input state.
  We inspected five or fewer frames per window side by side, including
  the first and last. We excluded ambiguous occlusions, exposed skin
  without a clear contour and weakly defined transitions. For example,
  windows 2-2 and 2-5 show mostly skin, and 4-0 has an ambiguous grip.
  The retained [labels](train_pose.py) contain 11 training windows
  from piano, tapping, playing cards and typing, plus seven selection
  windows from ukulele, marbles and buttons. The minimum retained
  mean contour similarity was 0.867 and the minimum motion cosine was
  0.860. The 117 training and 48 selection frame crops include multiple
  regions from some of the same frames.

These checks support local correspondence for visible contours. They
do not establish a correct skeleton, anatomical ground truth or pose
equivalence between the two independently generated videos. We used
no direct native50 pixel supervision on free-running student crops.

## What was optimized

The [new loss](pose_loss.py) compares signed spatial differences at
one, four and nine pixels, changes between frames and changes in the
four-pixel edge field. It combines a robust normalized difference,
a penalty for directional disagreement and a symmetric penalty on
strength in log space. It also includes a small RGB error. The
[trainer](train_pose.py) combines this decoded error with hand-region
and whole-video latent errors against native50, and a penalty for
changing the baseline audio latent on the same input.

The preflight tested two blurs, two trails, a second edge, pinching,
alternating displacement and noise against their undamaged versions.
All 288 tests on the 18 retained native and quantized windows increased
loss. Across the full pool the score preferred one artificial double
edge on an excluded tapping crop (2-5), which independently failed
the pose check. These probes establish sensitivity to the tested
corruptions. They cannot establish human preference.

We trained 47,710,208 existing rank-32 parameters in 64 linear layers.
They span QKV, attention output, SwiGLU input and MLP output in
blocks 34–49 (zero-based). This doubles the number of tuned blocks
from the earlier [motion study](MOTION_ALIGNED.md). The FP4 residuals,
scales, decoder and audio model stayed fixed. The rank factors use FP32
master weights, with BF16 conversion and packing into the deployed
W4A4 kernels for every forward call. The backward pass uses a BF16
residual reconstruction, dense attention derivatives and straight-through
packet rounding. The training layout emulates INT8 transfers locally
while partitioning blocks across eight cards. The benchmark uses
physical SP7 transfers.

Training reused the frozen computation through block 33 on step eight.
We applied four passes of four single-scene AdamW updates with zero
weight decay, scaling the learning rates (0.0003, 0.0003, 0.00015 and
0.000075) by each factor's initial RMS. Only the eighth step changes
in serving. This limits the downstream drift seen in the
[earlier joint fit](STE_ROLLOUT.md) and limits the ability to repair
geometry already set in the first seven steps. There is no extra
denoising pass. This is a larger parameter fit on a small curated
dataset, with no claim about the training method used by Nunchux.

## Reproduction

Run inside the pinned H3 environment with the original
[hand-detail study](HAND_DETAIL.md), motion-aligned caches, earlier
review artifacts and SMD8 checkpoints present. Use a fresh
`artifacts/pose-qat` directory. The optional independent detector scan
uses MediaPipe 0.10.21, OpenCV 4.10.0.84, NumPy 1.26.4 and protobuf
4.25.8 in the separate `work/h3-pose-deps` directory.

```bash
export H3_RUN_ROOT=/mnt/nvme0/h3-svdquant-20261211
cd "$H3_RUN_ROOT/nunchaku"
export PYTHONPATH="$PWD:$PWD/examples/h3:$H3_RUN_ROOT/ComfyUI"
study="$H3_RUN_ROOT/artifacts/pose-qat"
bash examples/h3/run_pose.sh scan
bash examples/h3/run_pose.sh cache
# Check inspection/ and pose-checks.json against LABELS before fitting.
bash examples/h3/run_pose.sh train
bash examples/h3/run_pose.sh benchmark
bash examples/h3/run_pose.sh review
bash examples/h3/run_pose.sh references
CUDA_VISIBLE_DEVICES="" "$H3_RUN_ROOT/.venv/bin/python" examples/h3/pose_defects.py "$H3_RUN_ROOT"
python3 examples/h3/pose_review.py "$study"
PATH="$study/lipsync/bin:$PATH" "$H3_RUN_ROOT/.venv/bin/python" \
  examples/h3/summarize_pose.py "$study"
```

All 66 software tests passed. The independent [training audit](audit_pose.py) recomputes each
selection loss, checks all 128 factor tensors, evaluates LPIPS,
motion error and PSNR, and retains the signed defect results. It
runs before the physical benchmark. The CPU media review and the
separate reference runs may overlap after timing completes. Use
`?blind=1` on the review page for random sides and click a preference
to reveal each pair. Preferences stay on the page until reload.

To apply the selected factors to a separate T2VA run, set
`H3_MOTION_EXPERIMENT=pose` and
`H3_MOTION_FACTORS=$H3_RUN_ROOT/artifacts/pose-qat/training/factors-16.pt`
in the same SMD8 and VC8 environment as
[the benchmark](run_motion_benchmark.sh). Supply ordinary T2VA
conditioning without the comparison's per-request controls. Use
a new output directory. The [loader](motion_factors.py) checks
the base manifest and all factor shapes and restores the original
weights after each request. The checkpoint SHA-256 is
`711980c3cecd7d700d3b1fcdd18a2df497d3fd0b5840ce1f04ff2d75ee90e12b`.

See the [pose checks](results/pose-qat-checks.json),
[training history and independent measurements](results/pose-qat-training.json)
and [served motion crops](results/pose-qat-crops.json). The original
checkpoints, landmark coordinates, reference images and videos stay
outside Git.
