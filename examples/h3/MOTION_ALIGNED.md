# Motion-aligned supervision for H3

**Keep the existing weights.** Two motion objectives were screened for
blur and ghosting. The first could detect worsening artifacts but failed
to reward removing them. That finding motivated the second experiment.
The second reduced detail error on the selection set and narrowed one
moving guitar edge at essentially the same latency. Fingers still blurred
and merged on the review prompts. A fresh synthetic double edge also
improved the revised score on one track. Neither export passed review.

The experiment uses the same SMD8 rank-32 NVFP4 model, eight VC evaluations,
SP7 plus the auxiliary RTX 5090, INT8 peer packets, the FP4 decoder and NVENC
with stereo audio. It reuses approved native50 labels from [the earlier
study](HAND_DETAIL.md). No new base-model inference was needed. That study
used three-way layer placement and took about 17 minutes per teacher.
Any new label batch should first measure a native BF16 TP2×SP4 implementation
with streamed blocks, including loading and decode separately. A 3–4 minute
target has not been demonstrated here.

## Design and limits of the first experiment

The [tracks](motion_tracks.json) pair short, independently located sequences of
visible hand features. Integer centers translate each frame without filtering
it. Each side can start at a different time. These are manual local
correspondences. They are approximate, with different poses, viewpoints,
contrast and visible edges. They cannot track an arbitrary new scene.
Training uses six tracks from piano, finger tapping, playing cards and
typing. The shoelace shot was too obscured. Four tracks from ukulele, marbles
and buttons select checkpoints. These scenes have no optimization gradients.
The eight original review cases are separate from both sets.

[The loss](motion_loss.py) takes detail and temporal-change magnitudes from
the native50 track while keeping the unchanged student's color and edge
locations. Four bands measure high-frequency residuals at two scales, changes
between adjacent aligned patches, and motion of the medium-scale residual.
Teacher-to-student RMS ratios are contrast-normalized and clipped to
1–1.35. A ratio of one preserves existing detail. A separate term anchors
the RGB patch. The full loss also anchors the video and audio latents.
The targets are intentionally close to the baseline. This can penalize
harmless changes, and the loss alone cannot certify better anatomy or
distinguish a missing finger from an incorrect one.

We first rejected drifting or obscured tracks after inspecting the
teacher and student. The initial fixed-denominator loss on the final ten
tracks rewarded one doubled edge in the served ukulele clip when the
appearance term was excluded. Normalizing each band by the sum of its
predicted and baseline energies corrected that failure. The test was rerun
on the same tracks. The screen is a development check and influenced the
loss design. It is not an independent quality benchmark.

[The pre-training gate](results/motion-aligned-gate.json) requires both
total loss and the detail component alone to increase by more than 1e-6
under 3×3 and 7×7 averaging, a 25% or 50% previous-frame blend, and a
25% displaced duplicate edge. All ten tracks passed all five perturbations
on both native loss-decoder tensors and separately decoded serving RGB.
The same student is the anchor, so this is an intentionally local test.
The 100 comparisons are correlated. No test perturbation was added to the
training data or review videos.

## Training and serving

We captured the input to evaluation eight from physical SP7 renders. The
first seven evaluations and the first 42 transformer blocks in evaluation
eight are frozen. Their outputs can be cached exactly. A replay of the
remaining computation matched the existing and fresh SP7 latents for all
eight curated scenes, including the unused shoelace scene. We then checked
every active scene and pixel crop against the cache before optimization.

Only the existing 32 pairs of low-rank factors in blocks 42–49 are trained.
The forward pass uses native quantized projections, fused SwiGLU, VC and
local packet rounding. Backward uses the existing surrogate and a frozen
differentiable decoder. AdamW uses an initial factor RMS multiplier and
a relative rate of 0.00045 over three passes of four scenes. No gradients
flow into earlier evaluations. This is targeted endpoint calibration,
with no claim to reproduce a proprietary training recipe.

Serving preloads the selected factors. On the candidate path the final
evaluation copies them into the resident projections and restores the
base factors before returning. The complete MP4 measurement includes the
switch and restore. Both reference routes retain separate weights and
execution paths. They never load these factors.

## First experiment on 14–15 December 2026

The [training record](results/motion-aligned-training.json) includes the
frozen prefix checks, optimizer updates and selection scores. Lower scores
are better. The four input tracks for validation cover three scenes. We
average by scene so the two button tracks get one vote together.

| Optimizer updates | Ukulele | Marbles | Buttons | Mean |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.000000 | 0.073500 | 0.060771 | **0.044757** |
| 4 | 0.387843 | 0.233076 | 0.305543 | 0.308821 |
| 8 | 0.552511 | 0.242772 | 0.299040 | 0.364774 |
| 12 | 0.337421 | 0.173144 | 0.299447 | 0.270004 |

The ukulele target has all four gains at one. Matching the initial output
exactly already gives zero loss there. The other two scenes have positive
gains and also got worse at each checkpoint relative to initialization.
Update 12 went to the benchmark only. The optimizer update number is
independent of the eight denoising evaluations per clip.

We [interpolated the exported factors](results/motion-aligned-strength.json)
and rounded them to BF16 before the native quantized forward pass.
Both endpoints reproduced the exact stored latents. At 1/256 strength
only 0.248% of factor entries changed. The objective still rose to 0.299519.
None of the five intermediate strengths beat the base. This sweep cannot
establish the effect of retraining at a different learning rate.

### Does the trained output look better?

No consistent gain was visible in the paired review. Inspect the guitar
chord change at frame 95 on seed 1002 and the pronounced blur around frames
71–73 on seed 2002. Fingers merge in both violin runs around frames 70–81
and watch fingertips stay soft during the lift around frames 48–59. Across
these six 12-frame windows the mean absolute RGB difference was 2.79–4.12
out of 255. Edge RMS changed by −0.38% to +2.65%. Edge energy can also
measure grain or doubled outlines. These are descriptive measurements.

The [serving checks](results/motion-aligned-acceptance.json) include
per-seed crop measurements, sampled qualitative review, uncompressed
output comparisons, media checks, speech results and all request timings.
The review is unblinded. It uses a small, recurring set of prompts.

The deployed candidate still penalized all 20 synthetic perturbations on
four validation tracks, both with and without the appearance term. On
unmodified FP4 decoder RGB, mean validation loss went from 0.261967 to
0.344472. These scores exclude latent anchors and use a different decoder
from the checkpoint table. The [decomposition](analyze_motion_direction.py)
splits a band's squared error into the squared difference in RMS and the
remaining error from changes in the pattern of the pixels.

| Contribution to served RGB loss | Current | Update 12 |
| --- | ---: | ---: |
| Detail strength | 0.062321 | 0.059970 |
| Spatial and temporal pattern | 0.173253 | 0.241557 |
| Appearance | 0.026393 | 0.042944 |

Detail strength moved slightly closer to target. The larger change was
in where and when edges appeared. Even a small displacement can increase
this measure. It cannot tell us whether that displacement is a real
artifact. The visual comparison is the decisive reason to retain the base.

### Complete clip latency

We alternated both checkpoints within one resident process for each of
four prompts and two seeds. Each pair used ABBAAB or BAABBA. The first
request for each seed and arm was excluded. This leaves 16 warm complete
clips per arm out of 48. Three further validation requests verified both
latent streams exactly against the selected outputs and are excluded.

| Warm median in seconds | Current | Update 12 |
| --- | ---: | ---: |
| Denoising | 9.810 | 9.805 |
| Prompt to stereo MP4 | 11.493 | 11.507 |

The median within-seed difference was +11.46 ms. Two of eight seed pairs
were faster. Neither arm reached 11.2 s on this run. Timings include text
encoding, denoising, decoding, audio and export. They exclude model load.
All eight GPUs negotiated PCIe Gen4 ×16 at every reading with at least
50% GPU utilization. The auxiliary GPU had only 11 such readings.

Each repeated arm and seed gave identical video and audio latents, raw
video and audio, and MP4 bytes. The eight unchanged samples matched prior
latent fixtures exactly. Output differs between arms, including audio.
All 51 MP4s have 124 uniformly spaced 1344×768 frames at 24 fps and finite
32 kHz stereo audio. We found no clipped samples. The decoded audio lasts
5.184 s versus 5.167 s for video.

Whisper small without an expected transcript returned identical text for
each pair, including the same incorrect final word on face seed 2001
("popping" in place of "bag"). Both face clips had a SyncNet estimate
within one 25 fps frame of zero in each arm. The short watch tracks had
low confidence and large offsets. Lip sync there remains inconclusive.

## Testing whether the objective rewards a repair

Penalizing added blur can be as simple as detecting any deviation from
the student. After the first run we tested the opposite direction. Apply
each degradation to a native50 track and use that damaged copy as the
student anchor. The original track is the known clean answer for this
synthetic test. Locations and times match exactly. We held the anchor fixed
while returning the damaged clip toward its original pixels.

The [restoration test](results/motion-aligned-restoration.json) found that
the original loss rewarded only 23/50 returns by 10%, 8/50 by 25%, 3/50 by
50%, and **0/50 complete restorations**. The detail terms alone also
penalized all 50 complete restorations. Amplifying the student's existing
edges could not represent the removed edge or trail correctly. An increase
in this loss is therefore insufficient evidence that a video is worse.

## Second experiment with motion energy

We kept the exact tracks, split, prefix, eight VC evaluations, trainable
factors, optimizer and serving layout. The [second objective](motion_energy.py)
measures the RMS of two differences between local averages, using 3×3
versus 5×5 and 3×3 versus 7×7 filters. A third statistic measures changes
in the latter band between tracked frames. The target for each statistic
is the larger of teacher and student. Squared log ratios compare strengths
without requiring a particular edge at a particular pixel. Latent video
and audio anchors still apply during optimization.

The energy term alone often rewarded noise. A penalty now measures
increases in diagonal pixel differences while the energy mismatch remains.
It also penalizes excess diagonal energy above both fixtures. Fine texture
can trigger this penalty. The metric cannot reconstruct missing fingers or
distinguish every kind of noise. The teacher was weaker in all three bands
on the ukulele and both button tracks. Those validation targets therefore
only measure preservation. Only the marble scene requests extra detail.

Before the second optimizer run, the [new checks](results/motion-aligned-energy-gate.json)
penalized all 100 blur, ghost and double-edge cases and rewarded all 50
complete restorations. They penalized all 600 added-noise cases from
five draws at each of 2, 5 and 10 levels out of 255, both independent RGB
and shared grayscale, across ten tracks and two decoder views. We used
fresh random draws after development. These correlated checks use the
same scenes that informed the design.

A subsequent rigid-motion unit test showed that a completely static
tracked patch can acquire temporal energy from the onset of a trail. The
final code takes the teacher's temporal target when it falls at the log
floor. This case never occurred in the experiment. The entire check
replayed identically after the change, including every real track's
gradient norm. The before and after hashes are recorded with the results.

The [second training record](results/motion-aligned-energy-training.json)
contains the same exact seven pre-optimization replays and 12 optimizer
updates. Use the baseline within this table. The two objectives have
different scales.

| Optimizer updates | Ukulele | Marbles | Buttons | Mean |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.000000 | 0.079850 | 0.000000 | **0.026617** |
| 4 | 0.021473 | 0.079679 | 0.009986 | 0.037046 |
| 8 | 0.035228 | 0.060221 | 0.011702 | 0.035717 |
| 12 | 0.024892 | 0.048924 | 0.015111 | 0.029642 |

On the marble scene the total loss decreased by 38.7% at update 12. The
mean loss across scenes increased by 11.4%. Without the video and audio
anchors the three scene scores at that update are 0.010981, 0.039399
and 0.004730. The image term alone improved on average but the output
latents moved further from their original values. Those changes may be
benign or undesirable. We checked the rendered clips separately.

### Second benchmark and acceptance decision

The [second serving audit](results/motion-aligned-energy-acceptance.json)
used the same ordering, prompts and seeds as the first. Both arms ran
eight VC evaluations and the same FP4 decoder. All 24 control runs matched
the first experiment's respective latent, raw media and MP4 hashes.
All timed repeats matched exactly within each arm. All three candidate
validation renders matched the selected latent tensors exactly. Every
GPU showed Gen4 ×16 under load.

| Warm median in seconds, 16 clips per arm | Current | Motion energy |
| --- | ---: | ---: |
| Denoising | 9.772 | 9.767 |
| Prompt to stereo MP4 | 11.485 | 11.474 |

The candidate was faster in five of eight paired cases. The median of
within-seed differences was −6.8 ms. The mean complete times were 11.466
and 11.470 s respectively. We treat latency as unchanged.

On uncompressed FP4 decoder output, with no latent penalty, the revised
detail loss averaged 0.063241 for current, 0.056057 for the first export
and 0.038086 for the second. This 39.8% improvement over current describes
the metric on three selection scenes. It is not a measure of perceptual
quality. In the second candidate's four tracks, all eight box blurs,
eight temporal blends, three of four double edges and 120 fresh noise
samples increased the loss. A 25% displaced duplicate on the first button
track reduced the score from 0.005372 to 0.003007. The strict post-training
screen fails. The [audit command](audit_motion_checks.py) now returns a
nonzero status on this regression, separately from the repeatability check.

In the six review windows, edge RMS rose between 3.55% and 6.61%. That
did not consistently separate the moving fingertips. They still merged
on both violins, blurred across the second guitar chord shift and looked
soft during the watch lifts. We also inspected consecutive frames of the
ukulele, marble and button validation clips. Despite the marble score
change there was no clear recovery of fingertip texture.

All 51 MP4s passed the same frame, audio and clipping checks. The speech
transcripts matched controls, including the wrong final word on seed 2001.
Face SyncNet offsets were −1 and +1 frames at 25 fps for both arms.
The watch clips had short face tracks and low confidence, so their lip
sync remains inconclusive. The decoded waveforms differ between arms.

### A local change on guitar seed 1002

In the fast chord change, the leading hand still shows a trail, but part
of the moving finger boundary is narrower. We measured the left side of
the finger at frames 95–99 after viewing the clips. For the brightness
transition from 50 to 105 out of 255, these are median widths in pixels
over the same valid scan lines in all three clips.

| Frame | Current | First experiment | Motion energy |
| ---: | ---: | ---: | ---: |
| 95 | 17.0 | 17.6 | 12.0 |
| 96 | 21.5 | 17.4 | 17.9 |
| 97 | 9.4 | 9.1 | 9.0 |
| 98 | 6.9 | 6.6 | 6.9 |
| 99 | 7.2 | 6.2 | 6.6 |

This is an exploratory measurement on a single edge. Threshold choice,
fret position, the assumed center and contrast all affect the estimate.
The [measurement](results/motion-aligned-edge.json) includes a second
threshold pair. The difference is small once the finger settles. It
does not establish recovery of the finger shape or elimination of ghosting.

## Reference routes

Fresh [one- and two-image checks](results/motion-aligned-references.json)
at seed 821 produced four complete clips. Dedicated SMD8 Ref2VA matched
the previous latent tensors and MP4 bytes for both inputs. VDN DMD8 FL2VA
matched with two references. With one image the relative L2 differences
were 0.26942 video and 0.22836 audio. Its new latents and MP4 match the
first discrepant hand-detail run exactly. The cup lift and spoken line
remain, but the glass beside the laptop disappears. The earlier independent
repeat matched the original fixture. Normalized configuration records are
identical. The cause remains open and the strict reference audit fails.
Neither reference route loads any of the text-to-video motion weights.
They are separate eight-step models and their times are outside the VC8
text-to-video benchmark.

## Reproduction

Use the existing H3 host environment, model and plugin caches, and the
earlier hand-detail, student-quality, BF16 and reference fixture artifacts.
The wrappers assume the checkout is under `$H3_RUN_ROOT/nunchaku`. The
training wrapper requires a fresh `artifacts/motion-aligned` directory
name. Preserve earlier results. Run from the repository root on the host.

```bash
export H3_RUN_ROOT=/mnt/nvme0/h3-svdquant-20261211
export PYTHONPATH=".:examples/h3:$H3_RUN_ROOT/ComfyUI"
CUDA_VISIBLE_DEVICES="" "$H3_RUN_ROOT/.venv/bin/python" -m pytest -q \
  examples/h3/test_hand_detail_loss.py examples/h3/test_motion_loss.py \
  examples/h3/test_motion_acceptance.py
bash examples/h3/run_motion_training.sh
bash examples/h3/run_motion_benchmark.sh
bash examples/h3/run_motion_audit.sh serving
H3_REFERENCE_STUDY="$H3_RUN_ROOT/artifacts/motion-aligned" \
  bash examples/h3/run_hand_detail_references.sh
bash examples/h3/run_motion_strength.sh
bash examples/h3/run_motion_energy.sh
H3_MOTION_EXPERIMENT=energy bash examples/h3/run_motion_benchmark.sh
# Run both independent audits. Keep their failure status after building the viewers.
status=0
bash examples/h3/run_motion_audit.sh references || status=1
H3_MOTION_EXPERIMENT=energy bash examples/h3/run_motion_audit.sh serving || status=1
dir="$H3_RUN_ROOT/artifacts"
python3 examples/h3/audit_motion_edge.py \
  --control "$dir/motion-energy/serving/pipeline-7.mp4" \
  --anchored "$dir/motion-aligned/serving/pipeline-6.mp4" \
  --energy "$dir/motion-energy/serving/pipeline-6.mp4" \
  --output "$dir/motion-energy/edge.json"
test "$status" -eq 0
```

The training wrapper reproduces the final objective and checks its
perturbations before any optimizer update. The earlier failed version is
summarized in the gate record. Use the generated `review/index.html` to
compare each pair against the same-seed native50 clip. Use
`reference-review/index.html` to compare each reference route with its
prior fixture. The second run creates a separate `artifacts/motion-energy`
directory with links to the initial frozen inputs. The large media, weights
and caches stay outside Git.
