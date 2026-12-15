# Earlier denoising corrections for moving hands

**Keep the existing FP4 model.** The early correction was almost free in
latency, but fingers still smear in motion. One watch clip gained a faint
extra finger-shaped trail. The best result in training did not carry over
to reliable improvements in the independently generated clips.
[Review the FP4, early, native50 and late renders](http://127.0.0.1:8766/early-geometry/).
The viewer is local to the review workstation.

## Matched benchmark

All 51 requests ran in one resident process on eight RTX 5090s.
Seven GPUs shared the DiT sequence and video decoding. The eighth handled
auxiliary work. The serving model was the existing SMD8 rank-32 NVFP4
export with exact AdaLN, VC attention on all eight steps, INT8 peer packets,
calibrated decoder, overlapping audio and NVENC. All eight links showed
PCIe Gen4 ×16 at 50% or higher sampled GPU utilization.

Each of four review prompts used two seeds. We interleaved three renders
per arm per seed. Drop the first call of each arm and seed, leaving 16 warm
times per arm. Three additional selection renders were excluded from timing.
Prompt encoding was fresh. Startup and component construction were excluded.

| Warm median, seconds | Current FP4 | Steps 4–7, update 12 |
| --- | ---: | ---: |
| Prompt encoding | 0.201 | 0.200 |
| Denoising | 9.755 | 9.759 |
| Video VAE | 1.316 | 1.329 |
| Audio VAE, overlapped | 0.566 | 0.555 |
| Prompt to decoded video and audio | 11.312 | 11.322 |
| Prompt to stereo MP4 | **11.437** | **11.449** |

The difference of the MP4 medians was +11.4 ms (0.10%). The median
within-seed difference was +25.8 ms. Only two of eight seed pairs were
faster. The times overlap, with no evidence of a speed improvement.
Stages overlap and cannot be summed. At decoded readiness NVENC was
already running. The [Nunchux comparison](NUNCHUX_EVIDENCE.md) uses
decoded readiness as the closest timing boundary.

All repeats matched bitwise within each arm on audio/video latents,
raw decoded data and MP4. All 24 controls matched the previous run by
the same five hashes. These checks establish repeatability. They say
nothing about equivalence to native50.

## What changed on screen

The review used paired MP4 hand crops at native resolution, slow motion
and sampled video and audio. These are small, unblinded observations on
four prompt families. Hand location, lighting and contact timing can
change. There is no pixelwise comparison between unregistered hand poses.

- **Guitar 1002.** The [left edge](results/early-geometry-edge.json)
  narrowed from 17.04 to 14.04 px at frame 95 and from 21.50 to 19.36 px
  at frame 96 using the original 50–105 luma thresholds. The previous
  step-eight experiment reached 11.96 and 17.88 px. The motion trail remains.
- **Guitar 2002.** The [finger seam](results/early-geometry-separation.json)
  darkened before the shift. At peak motion, frame 72, depth changed from
  43 to 42 luma levels and half-depth width from 18 to 22 px using flanks
  20 px away. All 20 paired rows were usable. The alternate 15 px setting
  also found a wider, shallower seam. These local measurements can change
  with pose and do not count fingers.
- **Violin 1003 and 2003.** Fast fingerboard changes still merge outlines.
  An opening appears on the first seed near frame 80, but the second seed
  still has unstable, overlapping tips.
- **Watch 1004 and 2004.** Inspect frames 58–61, especially 59, above
  the watch crown on 1004. An extra translucent shape rises and recedes
  on the candidate. On 2004 the close-up tips still look soft.
- **Faces 1001 and 2001.** Both arms reproduce the first spoken line
  on seed 1001. The second seed still garbles the requested last word
  “bag”. Unprompted Whisper transcribed “popping” and “babic”.
  SyncNet measured offsets of −1 and +1 frames for the control faces
  and 0 and 0 for the candidate at 25 fps. The watch tracks have low
  confidence and end early. Their lip sync remains inconclusive.
- **Selection scenes.** Ukulele thumb blur remains. The marble contact
  changes a little. The button nail is visible in both. The older
  motion-energy diagnostic on free decoded RGB worsened 5.6% from
  0.06324 to 0.06677. All 20 injected defects and 120 noise probes raised
  that score on the new candidate. This score has previously rewarded a
  double edge, so it cannot establish a quality gain on its own.

All 51 MP4s had 124 frames at 1344×768 and 24 fps, uniform timestamps and
finite 32 kHz stereo audio with no detected clipping. The audio waveform
changed, even though only the video velocity received a direct edit.
[Timing, individual hashes, full diagnostic tables, ASR and SyncNet](results/early-geometry-acceptance.json).

## Why the training result was misleading

Two different approximations were tested after checkpoint selection.

1. **Inputs during training.** Replay compared the same physical FP4
   predictor on the native50 states and its own cached free states, at
   the same SMD noise levels. All seven step-one predictions matched.
   On the three selection scenes, relative L2 video input differences at
   steps 4–7 were 4.8%, 8.1%, 14.1% and 27.4%. The corresponding video
   velocity differences were 58.1%, 59.3%, 60.5% and 62.7%. These numbers
   include joint audio context. They measure a [change of training inputs](results/early-geometry-input-gap.json),
   not distance from a correct anatomy label.
2. **Effect of later steps.** Re-evaluate the correction on saved free
   student states on CPU. Hold subsequent velocities fixed and sum
   the Euler corrections. Compare that prediction to the actual difference
   between trained and untrained final SP7 latents. The predicted change
   had RMS 0.0068–0.0073. The measured change had RMS 0.107–0.118,
   roughly 15–17× larger. Directional cosines were only 0.087–0.103.
   This check includes CPU/GPU arithmetic differences. The simple sum
   poorly predicts which way generation will move.

The next experiment should query the teacher at states visited by the
quantized student and evaluate the remaining steps after each change.
See [the research notes](NUNCHUX_EVIDENCE.md) for the direct H3 training
code and the limits of the public Nunchux comparisons.

## Training and scope

The earlier [motion trials](MOTION_ALIGNED.md) modified only the final
evaluation. Here a small shared network corrects the **video velocity**
on steps **4, 5, 6 and 7** of eight. The other steps and all audio
velocities have no direct correction. Subsequent joint evaluations
can still change audio. No extra diffusion evaluation, interpolation
of output frames, or sharpening pass is used.

The rank-32 NVFP4 SMD denoiser and the decoder remain frozen. The new
15,344 parameters act on the clean estimate, current velocity, horizontal
and vertical differences, local high-pass and two temporal differences.
The 168 → 64 → 48 → 24 MLP has a step-dependent bias, starts at zero
output and bounds the per-channel correction with 0.35 × tanh. The
checkpoint checks the FP4 manifest and VC8 schedule. Only an opt-in
T2VA harness loads it. Dedicated Ref2VA and VDN FL2VA use separate
models and runners.

### Choosing the steps

We captured actual FP4 video and audio states and velocities on SP7.
All seven endpoints matched existing controls, and all 56 Euler
updates reproduced the following state exactly. A frozen hand crop
decoder reconstructed the final student crop exactly at step eight.
Across ten hand windows, the mean absolute pixel difference between
each step's clean estimate and that same student's final image was
37.5, 31.6, 24.4, 16.5, 12.9, 9.5, 6.8 and 0 on a 0–255 scale.
Outlines were emerging around steps 3–4 and continued changing.
These differences measure convergence within a run. They do not
measure hand correctness or establish an optimal schedule.

### What actually received gradients

1. Reuse the [curated native50 trajectories](HAND_DETAIL.md). The teacher
   video and audio trajectories were resampled at their separate SMD
   noise levels. Verify the initial noise, final teacher tensors, prompts,
   seeds and decoded hand crops. No new teacher videos were generated.
2. Feed the actual deployed model those teacher states. Save its predicted
   velocities. Form a target for each interval from consecutive teacher
   states divided by the signed change in noise level.
3. Add the four signed interval errors to the clean teacher endpoint. Decode
   the corresponding teacher crop through the frozen VAE. This assumes later
   velocities are fixed. It gives spatial correspondence for shape supervision
   without comparing unrelated hand poses on two freely generated clips.
4. Backpropagate through the decoder to the correction network. Use 60%
   relative decoded loss, 40% relative interval velocity MSE over the hand
   region, plus half the mean squared correction. The decoded loss uses
   tracked RGB, temporal changes, signed contrasts at one, three and six
   pixels and their temporal changes. No hand joint labels were available.
5. Train on six tracks from piano, tapping, playing cards and typing.
   Select on four tracks from ukulele, marbles and buttons, giving the
   three scenes equal weight. Keep both seeds of all four review prompts
   out of training and selection.

Before fitting, all 80 synthetic defects raised the paired loss and
contour error on the registered teacher tracks. Restoring half and
then all of each crop lowered the loss, and the gradients pointed
toward restoration. The checks covered two blur levels, two strengths
of frame blending, a displaced edge, local contraction, jitter and noise.
These tests have the original clean target available. They cannot certify
anatomy on a new generated video.

### Selection

The online training objective fell from 1.000 to 0.783 over 12 epochs.
The best validation result came after two epochs. Further updates
overfit this small sample.

| Update | 0 | 12 | 24 | 36 | 48 | 60 | 72 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean validation | 1.0000 | **0.9885** | 0.9976 | 1.0105 | 1.0182 | 1.0189 | 1.0197 |

At update 12 the ukulele score was 0.9984, marbles 1.0087 and the two
button scores 0.9525 and 0.9642. The pooled 1.15% improvement mainly
reflects buttons. [Training record and objective checks](results/early-geometry-training.json).

## Reference regression check

[Reference viewer](http://127.0.0.1:8766/early-geometry-references/) ·
[Audit](results/early-geometry-references.json)

The dedicated SMD8 Ref2VA and VDN DMD8 FL2VA reference workflows both
rendered with one and two images at seed 821. They are separate from
the FP4 VC8 text-to-video benchmark and received no correction head.
Both dedicated results and two-image VDN reproduced the original video
and audio tensors and MP4 bytes. The strict check failed for one-image
VDN. Relative L2 against the original was 0.2694 for video and 0.2284
for audio. Its MP4 again matched the known alternate output in which
the glass beside the laptop disappears. All four MP4s matched the most
recent motion experiment. This repeat does not resolve the older
one-image discrepancy.

## Reproduction

This experiment uses the existing H3 host environment and the saved
hand-detail labels, gate-v5 tracks, motion-aligned and motion-energy
controls, student and BF16 runs, speech models and reference fixtures.
Start in the experiment checkout with a fresh output directory name
under the run root. Preserve existing artifacts. Only the capture script
creates the early-geometry directory. The VAE paths and compiled kernels
are host-specific. The checkpoint and media stay on the experiment host.

```bash
export H3_RUN_ROOT=/mnt/nvme0/h3-svdquant-20261211
export PYTHONPATH=".:examples/h3:$H3_RUN_ROOT/ComfyUI"
export HF_HUB_OFFLINE=1 TORCH_CUDA_ARCH_LIST=12.0
python="$H3_RUN_ROOT/.venv/bin/python"
dir="$H3_RUN_ROOT/artifacts"
study="$dir/early-geometry"
CUDA_VISIBLE_DEVICES="" "$python" -m pytest -q \
  examples/h3/test_hand_detail_loss.py examples/h3/test_motion_loss.py \
  examples/h3/test_motion_acceptance.py examples/h3/test_geometry.py
bash examples/h3/run_geometry_capture.sh
CUDA_VISIBLE_DEVICES=7 "$python" examples/h3/geometry_preview.py --root "$H3_RUN_ROOT"
CUDA_VISIBLE_DEVICES="" "$python" examples/h3/geometry_gate.py --root "$H3_RUN_ROOT"
bash examples/h3/run_geometry_pairs.sh
bash examples/h3/run_geometry_training.sh
bash examples/h3/run_geometry_benchmark.sh
H3_REFERENCE_STUDY="$study" bash examples/h3/run_hand_detail_references.sh
status=0
H3_MOTION_EXPERIMENT=geometry bash examples/h3/run_motion_audit.sh serving || status=1
H3_REFERENCE_STUDY="$study" bash examples/h3/run_motion_audit.sh references || status=1
"$python" examples/h3/estimate_h3_work.py --transformer "$H3_RUN_ROOT/models/native-diffusers/transformer" > "$study/dense-work.json"
CUDA_VISIBLE_DEVICES="" "$python" examples/h3/audit_geometry_inputs.py --root "$H3_RUN_ROOT"
CUDA_VISIBLE_DEVICES="" "$python" examples/h3/audit_geometry_response.py --root "$H3_RUN_ROOT"
python3 examples/h3/audit_motion_edge.py \
  --control "$study/serving/pipeline-7.mp4" --early "$study/serving/pipeline-6.mp4" \
  --anchored "$dir/motion-aligned/serving/pipeline-6.mp4" \
  --energy "$dir/motion-energy/serving/pipeline-6.mp4" --output "$study/edge.json"
python3 examples/h3/audit_geometry_separation.py \
  --control "$study/serving/pipeline-30.mp4" --early "$study/serving/pipeline-31.mp4" \
  --late "$dir/motion-energy/serving/pipeline-31.mp4" --output "$study/separation.json"
test "$status" -eq 0
```

The two audits retain strict failure statuses independently of viewer
generation. For review open `review/index.html` and
`reference-review/index.html` under the experiment directory.
The FFmpeg measurements in the receipts used the local review copies,
verified by SHA-256. Decoder and color-conversion versions can affect
individual luma values. The CPU regression suite passed 34 tests.
