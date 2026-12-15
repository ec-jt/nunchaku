# H3 optimization plan

## Pose-matched training of 47.7 million rank-factor parameters

15 December 2026, branch `codex/h3-pose-qat` on `06f33da`.
[Analysis and reproduction](POSE_QAT.md) · [Blind review](http://127.0.0.1:8766/pose-qat/?blind=1) · [Labelled review](http://127.0.0.1:8766/pose-qat/)

- [x] Compare 27 native50 hand windows with the same-seed FP4 runs.
  None passes the local pose and motion test. Reuse the native50
  input state for step eight. Now 25 pass. Retain 18 windows after
  visual review and check all 288 synthetic perturbations.
- [x] Fit the existing rank-32 factors of all four projections in the
  last 16 blocks for step eight. Update 16 reduces the matched-pose
  objective by 13.7%, LPIPS by 5.2% and motion error by 5.5%. Four
  new perturbation failures on ukulele limit the quality claim.
- [x] Benchmark 51 real requests with VC8 and stereo MP4. Warm medians
  were 11.516 s current and 11.557 s QAT. Repeats matched exactly.
  The masked review favored QAT on one violin and two face crops.
  Fast fingertips still smear. Preserve the default and keep update 16
  available in the opt-in text-to-video launcher.
- [x] Rerun dedicated Ref2VA and VDN with one and two reference images.
  All four matched the prior latents and MP4 bytes exactly.
  [Reference viewer](http://127.0.0.1:8766/pose-qat-references/)
- [ ] Validate on new action families and independent human preferences
  before promotion. Measure when the native and student grips diverge
  earlier in the schedule. A final-step fit cannot move the preceding
  seven states.

## Backpropagation through the FP4 and VC trajectory

15 December 2026, branch `codex/h3-ste-rollout` on `1c5fe16`.
[Training and decision](STE_ROLLOUT.md) · [Local video comparison](http://127.0.0.1:8766/ste-rollout/)

- [x] Verify 240 synthetic hand defects before training. Reproduce
  seven FP4 endpoints, ten crops and 16 recomputed predictions. Use
  higher-precision derivatives through the four remaining evaluations.
- [x] Test two directions, both signs and three scales on deployed FP4
  and VC. No improvement in 84 paired comparisons, even when ignoring
  drift penalties. Stop the joint fit at zero. Train two alternatives
  that change only the last video update. Neither beats the unchanged
  model on the three selection scenes.
- [x] Render 78 clips. Current, joint and final-step medians were
  11.569, 11.545 and 11.563 s. The joint edit adds a visible trail in
  watch seed 1004. The final-step edit leaves blurry fingers. Keep
  SMD8, FP4 and VC8 unchanged. Recheck saved one- and two-image outputs
  for both reference routes without modifying either runner.
- [x] Check native50 and SMD8 pose correspondence before direct edge
  supervision. Compare the trained results with randomized side labels.
  Independent human validation remains open in the current study.

## Step-five sensitivity with matched SMD8 inputs

15 December 2026, branch `codex/h3-step5-precision` on `602993e`.
[Measurements and reproduction](STEP5_PRECISION.md) · [Per-block data](results/step5-precision.json)

- [x] Run six precision configurations on the same three step-five input
  pairs with BF16 transfers. All 18 clean replays matched exactly in both
  streams. All three FP4+VC traces matched the preceding study.
- [x] Separate the linear layers from attention. Video sensitivity was
  1.125% for BF16, 6.592% with VC alone, 6.715% with FP4 alone and
  8.090% together. Switching only MLPs or only attention projections
  to BF16 with VC kept sensitivity above 7.5% on average. Keep serving
  FP4 and VC for all eight steps. Both reference routes remain unchanged.
- [x] Recheck the pinch and trail rankings and test higher-precision
  gradient directions at multiple scales and both signs. See the
  [signed trials and failed quality checks](STE_ROLLOUT.md).

## Final decoded hand loss · preserve the unmodified FP4 model

15 December 2026, branch `codex/h3-rollout-loss` on `a7dbbc8`.
[Training, measurements and commands](ROLLOUT_LOSS.md) · [Local review](http://127.0.0.1:8766/rollout-loss/)

- [x] Pass 160 synthetic motion and contour checks on the starting
  model. Verify bitwise replay of seven original endpoints in both
  streams and ten training crops. Use paired finite differences through
  the remaining live FP4 and VC steps to train six residual coefficients.
- [x] Complete 99 remaining trajectories and 21 additional scale and
  timing controls. [Update two](results/rollout-loss-training.json)
  performed best among the trained candidates. All four lost to the
  unmodified model. A 10,000-fold smaller edit still produced a mean
  10.52% change in final video latents.
- [x] [51 full requests](results/rollout-loss-acceptance.json), eight
  VC steps, 11.562 s current and 11.575 s trained to stereo MP4. Both
  versions repeated exactly. Motion still blurs on the instruments.
  The new score rewarded an injected pinch on the candidate. The older
  motion-energy score rewarded a synthetic trail. Leave both limits open.
- [x] [Both reference modes](results/rollout-loss-references.json)
  reproduced the original fixtures with one and two images. One-image
  VDN still differs across studies. No changes to either reference model.
- [x] [Trace step five](results/rollout-loss-layers.json) with matched
  INT8 and lossless BF16 peer packets. The same tiny change reaches
  every unpadded token by block two in both cases. Video velocity
  sensitivity remains 8.41% and 8.09% respectively.
- [x] [Separate linear and attention precision](STEP5_PRECISION.md)
  on the same tiny input difference. Independent defect rankings remain open.

## On-policy native supervision · keep the deployed FP4 weights

15 December 2026, branch `codex/h3-on-policy` on `be727c1`.
[Study and commands](ON_POLICY.md) · [Local review](http://127.0.0.1:8766/on-policy/)

- [x] Verify the unmodified replay on all seven scenes and query the
  frozen BF16 H3 teacher at steps 4–7 of the joint FP4 sampler. Fit two
  rank-eight updates and refresh every trajectory and target once.
- [x] Select round one. [Both fits](results/on-policy-training.json)
  were close. Across all rows the refreshed video prediction error fell
  1.75% and audio error fell 3.36% on the selection set. Visual quality
  remains mixed. The trained weights stay opt-in for T2VA only.
- [x] [51 full requests](results/on-policy-acceptance.json) using eight
  VC steps, SP7 and auxiliary GPU, with exact repeats. Current and
  trained warm MP4 medians were 11.493 s and 11.502 s. The fast guitar
  shift is softer on one seed. Violin fingers still merge. No promotion.
- [x] Rerun dedicated SMD8 and VDN DMD8 with one and two references.
  [Three of four](results/on-policy-references.json) match the original
  fixture. One-image VDN again matches the alternate clip. The strict
  reference audit fails on this case. Both routes remain available.
- [x] [Checked hand geometry after all remaining steps](ROLLOUT_LOSS.md).
  The direct edits have little alignment with the final change. Both
  reference models remain separate.

## Earlier motion correction · retain the current FP4 model

15 December 2026, branch `codex/h3-early-geometry` on `a3f6ca3`.
[Study and reproduction](EARLY_GEOMETRY.md) · [Nunchux evidence and dense compute estimates](NUNCHUX_EVIDENCE.md)

- [x] Verify seven captured student trajectories, 56 exact transitions and
  80 controlled defects before fitting. Reuse existing native50 trajectories.
- [x] Fit a 15,344-parameter video correction inside SMD steps 4–7. Keep
  eight evaluations and VC throughout. Teacher-forced validation improved
  1.15% at update 12. Further updates overfit.
- [x] Run 51 matched requests. The [warm medians](results/early-geometry-acceptance.json)
  were 11.437 s current and 11.449 s trained to a stereo MP4. The new
  checkpoint passes repeatability but fails visual acceptance. The guitar
  edge briefly improves. Violin fingers still merge. Watch 1004 has a
  possible extra trail above the crown. Leave the correction disabled.
- [x] Measure [drift](results/early-geometry-input-gap.json) and the effect
  of later steps. The predicted and measured changes in final video latents
  have cosine similarity 0.087–0.103 on selection scenes.
- [x] Check the five company posts, papers and code. The paper benchmarks
  PDD8. Production step count remains undisclosed. [Compute estimates](results/early-geometry-dense-work.json)
  exclude 50 standard dense H3 passes at the MI355X timings under the stated assumptions.
- [x] Rerun each eight-step reference route with one and two images.
  [Three of four](results/early-geometry-references.json) matched the original
  video and audio tensors. One-image VDN reproduced its known alternate clip.
  Its strict repeatability issue stays open.
- [x] The [on-policy study](ON_POLICY.md) queried a frozen teacher on
  the deployed student's own intermediate states, weighted audio and video
  separately and validated complete independent rollouts. The full native
  TP2×SP4 time target remains unverified.

## Motion-aligned hand supervision · keep the current FP4 weights

14–15 December 2026, branch `codex/h3-motion-aligned` on `d5f45d0`.
[Design, evidence and reproduction](MOTION_ALIGNED.md).

- [x] Reuse the curated native50 labels and inspect all 27 windows. Follow
  visible hand features separately in each video, with six training tracks
  from four scenes and four validation tracks from three other scenes.
  Drop the obscured shoelace action. No new native50 renders were required.
- [x] Before training, test both blur levels, two previous-frame blends and
  a displaced duplicate edge. A fixed denominator failed one detail check.
  After revising it, the total and detail losses increased in all 100
  [tests](results/motion-aligned-gate.json). The same check later passed
  on all 20 perturbed served validation patches.
- [x] Match the eight physical SP7 prefixes and train only rank-32 factors
  in the last eight blocks of the eighth evaluation. The best trained
  checkpoint was update 12. The mean validation objective rose from
  0.044757 to 0.270004. All three scenes regressed.
- [x] Compare both seed sets in a shared resident process with eight steps,
  VC throughout, INT8 peer packets and NVENC. The 16 warm measurements per
  arm gave medians of 11.493 s unchanged and 11.507 s with the update.
  Repeats matched exactly. Moving fingers still merge or trail. The two
  face clips had stable SyncNet offsets. Watch lip sync remains uncertain.
  [Timing, crops, loss breakdown and media](results/motion-aligned-acceptance.json).
- [x] Check whether a smaller intervention fixes the first run. None of
  five [partial factor updates](results/motion-aligned-strength.json)
  beat the base. The original loss penalized 50/50 [exact restorations](results/motion-aligned-restoration.json)
  of deliberately damaged native50 tracks, even without the RGB anchor.
- [x] Replace fixed edge locations with tracked detail and temporal energy.
  The [revised checks](results/motion-aligned-energy-gate.json) penalized
  100/100 degradations and 600/600 noise samples, rewarding all 50 clean
  restorations. The second calibration improved the marble scene. The
  other two regressed. Mean validation rose from 0.026617 to 0.029642.
- [x] Repeat the paired 51-request run with motion energy. Warm medians
  were 11.485 s unchanged and 11.474 s trained. The [second audit](results/motion-aligned-energy-acceptance.json)
  shows 39.8% lower energy loss on raw validation RGB, but a synthetic
  doubled nail edge still improved the score. One guitar finger edge
  [narrowed briefly](results/motion-aligned-edge.json). No consistent
  hand improvement across both seeds. Keep both experiments disabled.
- [x] Render dedicated Ref2VA and VDN FL2VA with one and two images each.
  Dedicated matched both previous samples. Two-image VDN matched. The
  one-image clip exactly reproduced the earlier alternate VDN output
  including its missing glass. [Strict reference audit failed](results/motion-aligned-references.json).

Before generating any additional native50 labels, test TP2×SP4 with
block streaming on the 5090s, and measure the complete teacher time against
the requested 3–4 minutes. That target remains unverified. For quality,
require an independent test of finger separation and duplicate contours
on real moving hands before expanding training. The energy objective
measures strength and can overlook the wrong number of edges.

## Completed hand-detail experiment · neither export promoted

Authorized 2026-12-14 after the user rejected both update-1 and update-32
clips for blurry moving fingers. Branch `codex/h3-hand-detail`, based on
`eec9d1f`. Keep eight inference steps, VC8, fixed-rank FP4 serving, both
separate reference routes and the approximately 11.2-second latency target.

- [x] Generate 12 native50 candidate clips: eight proposed training prompts
  and four validation prompts, disjoint from the existing review prompts.
  Inspect full clips and dense moving-hand windows before accepting any label;
  record accepted/rejected regions and reasons. Do not train on rejected clips.
  Frozen curation accepts training indices 0, 2, 4, 5, 6 and validation 8, 9,
  10; rejects 1, 3, 7, 11. A zero-update preflight exposed background-only
  edge windows; teacher-only detail inspection refined these to 27 actual
  native loss crops. All 27 alignment checks pass at 57.44–58.86 dB.
  [Decisions](results/hand-detail-curation.json).
- [x] Implement differentiable frozen-decoder supervision for selected hand
  regions: decoded detail and adjacent-frame differences, with explicit
  temporal alignment. Retain latent/audio anchors and actual quantized forward
  execution. Verify finite gradients and loss behavior before optimization.
  Seven focused CPU loss checks pass, including the crop-regression guard. The native decoder crop matches its full
  temporal decode exactly; combined detail/temporal/VGG LPIPS gradients are
  finite and nonzero, with frozen decoder/metric weights and 5.49 GiB peak
  Torch allocation in the standalone check. The actual training sampler now
  matches both the unchanged sampler and physical SP7 output exactly in video
  and audio. Full decoded-loss endpoint and factor gradients pass, with frozen
  loss networks and 23.27 GiB maximum allocated on any GPU. No optimizer update
  occurred during either preflight contract; the refined finger-crop probe
  passes too. Both matched training arms are complete. [Protocol](HAND_DETAIL.md).
- [x] Compare the same curated data with and without decoded losses, using
  validation independent of the original eight review cases. Record sampling,
  gradient truncation, decoder fidelity and memory limits explicitly.
  The latent-only arm has completed all 48 updates; update 32 is its best
  checkpoint (validation 3.32381 versus 3.67663 unchanged, 9.6% lower).
  Two validation scenes improved and one regressed at that checkpoint;
  audio latents also moved. The decoded-detail arm also completed 48 updates;
  its best is update 16 (3.40366, 7.4% below baseline). Later checkpoints
  regress, reaching 3.89955 at update 48. All nine physical SP7 validation
  scores and their components exactly reproduce the recorded training values.
- [x] Render both exports on the original prompts and seeds, benchmark
  complete MP4 latency and check both reference routes. The 72 requests
  gave 48 warm measurements. Primary/secondary medians were 11.306/11.322 s
  for latent-only and 11.287/11.479 s for detail plus motion. Unchanged
  primary brackets were 11.398/11.303 s. Timed repeats were exact.
  Dedicated Ref2VA passed both cases. One-image VDN differed on the first
  run and matched on independent repeat. Keep that failure open.
- [x] Review the moving fingers and audit the score. Latent-only increased
  ghosting. Decoded supervision gave no consistent improvement over unchanged.
  Mixing in 25% of the previous frame improved the decoded score on 15/16
  unchanged training crops, 11/11 unchanged validation crops and 10/11
  detail-trained validation crops. The same test worsened every aligned
  teacher crop. [Evidence and limitations](HAND_DETAIL.md#acceptance-results).

The follow-up above tested visible finger tracks, excluded ambiguous
matches and checked sensitivity to controlled blur and trails. The earlier
one-image VDN repeatability failure remains a separate investigation.

## Completed pilot: SMD serving isolation and eight-step quality recovery

Authorized 2026-12-13; branch `codex/h3-smd-qat`, based on `201e657`.
Keep native FP4 on the RTX 5090s, eight evaluations, VC throughout, both
reference routes and the existing full-clip latency comparison.

- [x] Run identical-SP7 INT8/lossless packet controls, including both review
  seed sets and opening/closing INT8 controls. Hold weights, arithmetic,
  head chunks, attention, decoders and export fixed; audit exact repeats.
  All 48 requests pass; warm MP4 medians are 11.380/11.210 s for the INT8
  brackets and 15.682/15.669 s for lossless primary/secondary. Lossless SP7
  matches prior lossless FP4 capacity video/audio latents exactly on all four
  primary scenes, isolating the additional numerical change to INT8 packets.
- [x] Distinguish SVDQuant post-training quantization from FourTune-style
  quantized training. The [experiment specification](SMD_RECOVERY.md) records
  the exact forward/backward boundary; ten native operator checks pass.
- [x] Capture native50-supervised eight-step targets on training scenes
  separate from the four review prompts; retain an independent validation
  split and the existing native BF16 SMD8 comparison clips. All six new native50 trajectories
  pass independent noise, endpoint, schedule, finiteness and data-split audits.
- [x] Train and export an eight-step recovery candidate with deployed
  quantization in its forward path, and document any surrogate gradient.
  Keep the existing quantized weights and packed execution auditable. All 32
  scene/step examples are complete. No validated export beats baseline
  (0.05814); best trained update 1 scores 0.05910 and update 32 scores 0.06038.
  Both update 1 and update 32 completed the held-out video/latency comparison.
- [x] Benchmark both exports against fresh unchanged SMD controls, retaining
  the previous PDD comparison separately. All 84 requests (56 warm) complete;
  update 32 primary/secondary medians are 11.219/11.212 s, with an adjacent
  unchanged control at 11.253 s. All repeats are exact in latents, raw AV and
  decoded encoded streams; all eight GPUs are observed at Gen4 ×16 under load.
  Both reference routes reproduce one-/two-image video/audio latents exactly.
  All 16 trained clips and six teacher endpoints have sampled visual review;
  media, ASR and SyncNet diagnostics are complete, without listening acceptance.
  Fast-hand artifacts remain, one watch-detail gain does not generalize, and
  neither trained export beats validation. No promotion or serving-default change.
- [x] Publish reproducible evidence, the updated review and
  [stacked draft PR #18](https://github.com/ec-jt/nunchaku/pull/18), based on #17.

Implementation checkpoint: native50 trajectory capture, independently aligned
video/audio SMD8 targets, native FP4/fused-MLP/VC/packet training forwards,
fixed-rank factor export and guarded runners are written. Twenty-three CPU
target, schedule, identity and arithmetic tests plus ten native
forward/gradient checks pass (one CUDA-only test is skipped in the CPU suite).
Six new prompts are declared: training 0–3,
validation 4–5, with all four existing review scenes excluded. The first
training test uses offline native50 trajectory intervals, not on-policy teacher
continuations. Full-model INT8 SP7 video/audio rollout parity and all 200
zero-update exports are exact. Training and serving/reference checks completed
2026-12-14. Two absolute-learning-rate attempts are retained after overshoot.
Initial-factor-RMS coordinates stabilized the completed 32-update run, but
none of its validated exports beats the unchanged validation objective.
The [52-clip comparison](http://127.0.0.1:8766/smd-recovery-final/) and
[six-clip teacher gallery](http://127.0.0.1:8766/smd-recovery-teachers/) are
local; all 108 and 14 HTTP assets respectively are verified. The labels were
not manually curated before this small pilot; later inspection found teacher
detail, motion and speech limitations. See [method and results](SMD_RECOVERY.md).

## Research follow-up: model/runtime co-design

The [MI355X post reread](AUTHOR_RESEARCH.md#mi355x-post-reread-after-the-completed-smd-comparison)
supports post-training and hardware-specific precision choices as leads, not
a disclosed H3 reproduction recipe. The completed pilot above tested the
transport and quantized-training leads. Further research remains conditional:

- [x] Isolate the extra serving arithmetic difference with identical-SP7
  packet controls. Lossless transfers reproduce the earlier capacity output
  exactly on all four primary scenes; further non-packet arithmetic work is
  not indicated by this comparison. Perceptual student/quantization gaps remain.
- [ ] Build a larger, curated teacher set before a further quality-recovery
  training study. Keep validation independent and do not alter this pilot's
  recorded selection after seeing its labels or review outputs.
- [ ] Since the offline pilot did not establish a quality gain, evaluate
  native50 teacher continuations from student states. Retain native BF16 SMD
  as a separate control; do not equate the old three-prompt 8-to-4 PDD pilot
  with this eight-step recovery experiment.
- [ ] Keep held-out motion/audio quality, both reference modes and measured
  single-clip latency as acceptance gates. Private Nunchux training, precision
  allocation and attention extensions remain unspecified.

## Completed study: native 50-step versus BF16 PDD8 and SMD8

Authorized 2026-12-13 on branch `codex/h3-student-quality`, from `5f39180`.
Use the same prompts, seeds, explicit initial noise, text conditioning and
decoder. Fifty steps is a quality reference; serving candidates remain eight
evaluations. Preserve both dedicated Ref2VA and FL2VA-based Ref2VA-like routes.

- [x] Pin both SMD8 releases and inspect source, tensor inventory and schedule.
  T2VA revision `dfc34974c134b442d108c408383711033232157a`; dedicated Ref2VA
  `43c63243aeac06216e1bfb2143c21b0e1679090f`. Both contain 624 LoRA tensors,
  rank/alpha 128 and no replacement tensors. Their requested base revision
  differs from our pinned base only in README; all weight/config blobs match.
- [x] Independently exercise released native modular denoising stages. All
  four primary PDD8 controls reproduce the previous native video/audio latents
  exactly. Initial video/audio noise is identical across the three arms.
- [x] Port the released SMD8 merge and schedule. All 208 main/token-refiner
  projection weights match the actual native fused export exactly; both sigma
  grids are exact. CPU PEFT rounds the delta to BF16 before the BF16 base add.
  Twenty-two schedule, precision-boundary, calibration-identity and existing
  PDD/projection guard tests pass. The FP4 skeleton also matches all 332 base
  tensors exactly. SMD's QKV calibration objective uses the same native
  normalization/rotary rounding as its control; the PDD objective is unchanged.
- [x] Render and decode both BF16 students on four held-out review prompts at
  seeds 1000+index and 2000+index (16 clips). All use the same FP16 video / FP32
  audio decoder; all pass frame-count, geometry, timestamps and stereo checks.
  Unprompted ASR and CPU SyncNet are diagnostics, not listening acceptance.
- [x] Render all three BF16 arms on the four existing failure/review prompts
  at matched seeds, then repeat with held-out seeds. Review motion, faces,
  hands, fine detail and audio. Do not rank by pixel error to the teacher alone.
  All 24 native clips are decoded; eight-case input audit passes. New secondary
  native50 first-forward tensors match both students exactly. Visual inspection
  covers all eight cases; audio has media/ASR/SyncNet diagnostics, not a claim of
  listening acceptance. Secondary native50 speech diagnostics are complete.
- [x] Select the strongest eight-step student from measured quality; apply VC
  and SVDQuant FP4 separately, with calibration for that student's weights.
  SMD is the selected calibration candidate after the primary native50 and
  two-seed student review. Its violin bow-hand contours improve in inspected
  frames and guitar/speech content stays closer to the teacher, but fast-finger
  blur remains and framing differs. Second-seed native50 review is complete:
  the base retains better guitar-hand detail; SMD is the stronger candidate
  for the violin ghosting concern, not a universal replacement for 50 steps.
  Its exact time-conditioning cache checks 816 projection groups. The four
  BF16 and four VC port controls are complete. Fresh three-prompt SMD
  calibration and both refits are complete: all 200 projections select the
  joint scale/correction candidate on calibration prompt 2. All 50 QKV
  objectives retain native BF16 normalization/rotary boundaries. Bracketed
  full-MP4 serving runs are complete: 48 requests, 32 warm measurements, exact
  repeated latents/raw AV/encoded streams. Primary/secondary SMD medians are
  11.230/11.279 s; PDD opening/closing medians are 11.033/11.083 s. Fresh text
  encoding matches all four cached contexts/tags exactly in two replays.
  Dedicated SMD Ref2VA8 and VDN Ref2VA-like DMD8 both complete their one-/two-
  image runs and all decodes. The four decoder-isolation checks measure
  43.830–50.649 dB PSNR, with exact raw audio. All 56 review clips pass media
  integrity checks; ASR/SyncNet diagnostics are complete. Listening acceptance
  and a dependable fast-path ghosting repair are not established.
  [Study method and reproduction](STUDENT_QUALITY.md). No serving default has changed.
- [x] Benchmark complete-clip latency against the current VC8/FP4 path on idle
  GPUs, including repeats and media integrity. Separate capacity-control
  timings from the optimized serving measurements. All eight GPUs are Gen4 ×16
  at 88–100% utilization in the saved under-load receipt.
- [x] Run both reference routes end to end with unchanged source identities;
  dedicated SMD8 Ref2VA and VDN DMD8 each pass one-/two-image acceptance at
  eight evaluations. The dedicated one-image repeat is exact in video/audio
  latents and encoded MP4. These remain separate capacity paths, not the
  11-second FP4 T2VA preset.
- [x] Publish matched review clips, measured results and limitations in
  [draft PR #17](https://github.com/ec-jt/nunchaku/pull/17), stacked on #16.
  The [56-clip review](http://127.0.0.1:8766/student-quality/) is local and all
  116 HTTP assets were verified. The plan and results are saved; SMD remains
  opt-in because no dependable fast-path ghosting repair is established.

## Native BF16 PDD8 motion investigation: comparison complete, repair open

User review, 2026-12-13: the native 50-step base has acceptable motion, while
the native BF16 PDD8 clip also ghosts. This is the user's visual assessment,
not a new quantitative measurement or a claim that every base-model detail is
correct. The saved native controls share prompts, initial noise and decoder.
Native PDD8 uses native attention and no FP4 denoiser, so neither FP4 nor VC is
necessary for this shared artifact. Additional FP4 degradation is a separate
question; quantization calibration is no longer the first repair priority.

- [x] Research the disclosed Nunchux recipe and related distillation work.
  [Findings](AUTHOR_RESEARCH.md#motion-quality-research-native-pdd8-is-the-first-control):
  VC evaluates preservation of PDD8 BF16, not 50-step motion recovery. Private
  H3 post-training is unspecified. FourTune supports quantized-training
  feasibility; Pi-squared Flow supplies a trajectory-drift hypothesis.
- [x] Audit the native PDD8 invocation against its pinned release example:
  adapter/base identity, application and scaling, time conditioning, video/audio
  sigma grids and noise-interval weighting of prediction heads. Existing helper-hash,
  eight-call and grid-equality checks do not replace a complete recipe audit.
  The independent native modular pipeline reproduces all four prior primary
  PDD8 video/audio latents exactly on 2026-12-13. Both implementations use the
  pinned helper, eight evaluations on nine grid points and separate 12/3 shifts.
- [x] Independently check the PDD integration/sampling path. Exact native
  modular reproduction rules out a difference between the two tested loops
  as the cause of shared ghosting. The released eight-step model remains the
  first quality limitation; this does not prove every training/sampling choice
  is optimal. Native50 remains the reference, with eight serving evaluations.
- [x] After the independent PDD control, evaluate released BF16 SMD eight-step
  T2VA on the same failing and held-out motion scenes before new training.
  Follow its sampler and replacement-tensor contract. Dedicated SMD Ref2VA
  is a separate candidate; its release does not validate FL2VA Ref2VA-like.
  Both existing reference routes remain intact. Matched SMD8 native renders
  and the two-seed native50 comparison are complete; no optimized SMD preset
  has been promoted.
- [x] Compare a stronger native BF16 eight-step candidate and reintroduce VC
  and FP4 separately. SMD improves inspected violin contours; all four
  precision ladders and both-seed fast outputs are reviewed.
- [ ] Establish a dependable fast-path ghosting repair and human quality
  acceptance. SMD FP4/VC8 still blurs hands and changes fine details; no
  universal native50 parity or default promotion is justified.

Keep both reference routes intact. Do not treat more FP4 calibration as a cure
for ghosting already present in the unquantized PDD8 reference.

## Motion ghosting: investigation complete, repair remains open

Authorized 2026-12-13; branch `codex/h3-motion-ghosting` starts at `2663d76`.
All new T2VA controls keep VC for all eight evaluations, 1344×768, 124 frames,
24 fps and stereo. Both separate reference routes retain their checkpoints and
schedules. No new serving preset is promoted.

- [x] Decode identical latents with FP16/FP4 and compare stock versus resident
  raw output. Stock/resident FP4 pixels are exact; FP16 retains the artifact.
- [x] Isolate peer precision with the same SP7 head chunks and VC overlap.
  Lossless packets retain the artifact and cost 15.487 s versus 11.011 s.
- [x] Compare matched BF16/FP4 denoisers, original calibration and exact saved
  FP4 prefixes with only the last one/two evaluations restored to BF16.
- [x] Implement scoped BF16/FP8 QKV and output-projection controls, including
  native FP8 GEMM and fused SwiGLU preparation. Test individual and combined
  families on primary and broader motion scenes.
- [x] Audit 54 primary and 24 broader requests: all repeat exactly in latents,
  raw AV and decoded MP4 streams. Opening/closing baseline matches prior path.
- [x] Preserve both reference runners and pass scope guards. Prior full
  reference clips are included; reference end-to-end renders were not rerun.
- [ ] Establish and accept a dependable ghosting repair. Changed motion,
  composition, blur and lower latent error are insufficient evidence.
- [x] Publish the review/evidence in [draft PR #16](https://github.com/ec-jt/nunchaku/pull/16), stacked on #15.

Current primary medians are 11.011/11.018 s before/after controls. FP8 output
projections cost 11.600 s; QKV alone 11.723 s; combined QKV/outputs 12.455 s.
Broader current/output/combined medians are 11.057/11.760/12.463 s. Mixed FP8
improves some sampled contours, but the combined violin still smears fingers
and the guitar changes its motion. No consistent repair is established.

BF16 both-output serving costs 13.714 s on primary clips but fails broader
runs: NVENC status 6 (invalid pointer), then true CUDA OOM on the third prompt
in two capacity retries. Quality-only layer-sharded controls recover all four
broader clips. The diagnostic single-entry IPC cache preserves completed-prefix
outputs and passes 16 distributed cases but does not fix capacity. Default
cache behavior is unchanged. Failed and partial runs are retained.

Twenty-five unique unit tests pass with one unrelated CUDA case skipped. All
eight GPUs were observed at Gen4 ×16 under load. The denoising quality problem
remains open. The native PDD8 baseline investigation above now takes priority;
trajectory-aware quantization calibration remains a later hypothesis for any
additional FP4 degradation. See [report](MOTION_GHOSTING.md),
[evidence](MOTION_GHOSTING_RESULTS.json) and the
[56-clip review](http://127.0.0.1:8766/motion-ghosting/).

## Completed ablation: residual/attention arithmetic and native 50-step control

Authorized 2026-12-13; branch `codex/h3-native-arithmetic` starts at `97487ab`.
Published in [draft PR #15](https://github.com/ec-jt/nunchaku/pull/15),
with measured evidence through `8ba20a4`, stacked on #14.
Keep eight serving evaluations and both separate reference routes. The user
also requested identical prompts through original native H3 at 50 evaluations
without PDD, to separate base-model flaws from distillation/implementation loss.

- [x] Render all four original scenes with the uncompressed native BF16 base,
  original AdaLN, native attention/scheduler, no PDD, exactly 50 forwards,
  shared text/noise and the same decoder. Compare with native eight-step PDD.
- [x] Isolate native residual product rounding, QK normalization and rotary
  rounding on matched block inputs. Keep each change independently selectable.
- [x] Implement fused arithmetic where it preserves the measured native
  boundaries; verify captured inputs and realistic shapes.
- [x] Render the full eight-step BF16 and FP4 factorial. Review faces, hands,
  detail and motion; retain speech diagnostics and their limits.
- [x] Benchmark complete-clip latency on idle GPUs, bracket controls and verify
  repeatability. All 66 main and 24 packet requests pass full latent/raw/media
  equality checks within their intended comparisons.
- [x] Preserve reference isolation. Both runners and fixtures remain unchanged;
  scope/cache guards pass. Full reference clips were not rerun in this study.
- [x] Publish the 40-clip review, measured evidence, limitations and draft PR.
  Keep broader quality acceptance open; no new preset is promoted.

Outcome: residual + QK/RoPE reduces matched-block median relative L2 from
0.481131% to 0.005704%, with fused/reference arithmetic exact in all six cases.
The 16 BF16 and 48 primary FP4 renders do not establish a dependable visible
quality repair. Native 50-step output retains malformed fine watch lettering
and an incorrect face ASR ending. FP4 motion ghosting persists across all
variants; the combined watch adds a poorly formed subsidiary dial.

Common-prompt warm MP4 medians are 11.196 s current VC8, 11.183 s residual,
11.601 s QK and 11.371 s combined; the closing current control is 10.985 s,
so small differences must be read against drift. Sol6/VC2 is 9.135 s current
and 9.343 s combined. Exact rotary/INT8 packet fusion is 11.345 s against
11.267/11.268 s before/after controls, with identical complete outputs;
its isolated kernel gain does not improve whole-clip latency.

All 40 local clip hashes, media shapes and 86 HTTP resources pass. Twenty-two
unique tests pass; one unrelated FP4 adapter-extension case remains skipped.
Browser automation was unavailable, so interactive playback remains for user
review. See the [review](http://127.0.0.1:8766/native-arithmetic/),
[report](NATIVE_ARITHMETIC.md) and [evidence](NATIVE_ARITHMETIC_RESULTS.json).
The ablation is complete; general face/hand/detail quality and optimized FP4
serving for both reference checkpoints remain open.

## Completed ablation: exact AdaLN and native PDD arithmetic

Authorized 2026-12-13 after review of the BF16 diagnostics. Branch
`codex/h3-native-parity` starts at `a0cb304`. Keep eight PDD evaluations,
1344×768, 124 frames, stereo and both existing reference routes.
Published in [draft PR #14](https://github.com/ec-jt/nunchaku/pull/14),
with implementation and measured evidence through `5236cce`, stacked on #13.

- [x] Cache original, uncompressed AdaLN projections and their PDD updates
  at the actual eight-step time labels; verify against direct native compute.
  Reject unsupported schedules and reference tasks instead of approximating.
- [x] Add an explicit BF16 adapter mode that preserves separate native PDD
  branches. Keep existing merged/quantized behavior as the default.
- [x] Compare current / exact AdaLN / separate adapters / both on identical
  prompts, seeds, starting noise and decoder. Use native BF16 as a reference.
- [x] Diagnose remaining differences on matched native intermediate inputs;
  distinguish operator error from divergent full sampling trajectories.
- [x] Measure quality and latency, including any promising exact-cache change
  on the selected FP4 serving path. Preserve reference guards and repeatability.
- [x] Publish all review clips, evidence, costs and limits. Native parity alone
  does not establish better faces, hands or fine detail; do not promote a
  replacement without supporting quality and timing evidence.

Outcome: 16 BF16 ablation renders and 42 serving requests are complete. The
232 MiB cache matches all 408 native AdaLN calls byte for byte. Exact AdaLN
plus separate PDD reduces video drift from native in all four BF16 scenes,
but audio is mixed and a dependable face/hand/detail repair is not established.
Matched-input replay reduces median block error from 1.0377% to 0.4811%;
restoring native residual and attention arithmetic reduces it to 0.0057%.
All 18 packed-versus-separate QKV checks are exact. These extra overrides
remain diagnostics, not changes to serving arithmetic.

On common violin/watch prompts, exact-cache FP4 measures 11.170 s with VC8
and 9.196 s with Sol6/VC2, against 11.175/9.153 s controls. The closing VC8
control is 11.073 s; no cache speedup is established. All 42 requests repeat
exactly in latents, raw decoded AV and decoded MP4 streams. Fresh resident
text encoding matches all four cached inputs exactly. Native-relative FP4
video drift improves on all four scenes, with mixed audio and visual outcomes.
The exact-cache watch has more coherent numerals, but lettering remains wrong;
the face speech error remains. No quality candidate is promoted.

The [28-clip review](http://127.0.0.1:8766/native-parity/) and
[complete report](NATIVE_PARITY.md) include evidence and limits. Twelve tests
pass and one unrelated GPU test is skipped. Both reference runners remain
unchanged; their full renders were not repeated, and the cache rejects their
inputs. The ablation is finished, while the broader baseline-quality objective
remains open. The subsequent residual/attention arithmetic study is recorded
above; its local fidelity gains do not establish a general visible repair.

## Completed diagnostics: BF16 baseline quality remains open

Authorized 2026-12-13. User finds correction + scale refit close enough to
BF16, but wants better faces, hands and fine detail in BF16 itself. This
supersedes the previous study's perceptual selection for the next phase;
retain its measurements and preserve the existing serving preset.
Branch `codex/h3-bf16-quality` starts at `06d9f3c`.
Code and measured evidence are published in
[draft PR #13](https://github.com/ec-jt/nunchaku/pull/13), through `3ab29ee`.

- [x] Audit sampling, PDD integration, conditioning and decode against the
  released recipes. Separate BF16 denoiser precision from text-encoder and
  checkpoint-compression choices.
- [x] Compare the existing eight-evaluation PDD BF16 clips with base-model
  50-evaluation diagnostic controls (without the PDD adapter), matching prompt, seed, size and decoder.
  More steps are a diagnostic, not a change to the eight-step serving target.
- [x] Test evidence-led quality corrections and conditioning improvements;
  inspect faces, instrument-playing hands and small object details over time.
- [x] Publish matched clips, reproducible settings, costs and limitations.
  Do not equate sample PSNR with perceptual quality or claim restored detail
  from a sharper image alone. Keep both reference routes intact.
- [x] Compare the released Diffusers video decoder on fixed face/watch latents.
  Its frames differ from the current FP16 decoder by only 0.071/0.103 of an
  8-bit level on average (57.83/53.88 dB PSNR); no geometry repair is observed.
- [x] Complete a native Diffusers denoiser control with the released, unmerged
  PDD helper, native packing/time labels/scheduler, identical cached embeddings
  and starting noise, and the same decoder. Compare all four scenes before
  attributing the remaining defects to the learned generator.

Outcome: 20 matched review clips across four scenes and two fixed-latent
decoder comparisons are complete. Neither
50-evaluation BF16 nor BF16 text conditioning establishes a dependable face,
hand or fine-geometry improvement. Structured prompts improve the "paper bag"
ASR result and provide closer views, but invent a malformed subsidiary watch
dial. No visual-quality candidate is promoted and no serving latency claim is
made for these capacity controls. Ten repeated encoder inputs match exactly;
the model file hash, 16 latent/media controls and four PDD algebra tests pass.
The existing gallery server is healthy; interactive browser automation remains
unavailable. See [BF16_QUALITY.md](BF16_QUALITY.md) and its evidence JSON.

The baseline-quality objective is **not achieved**. Native denoiser controls
expose 11–61% video-latent relative L2 differences, despite exact initial noise,
packing and sigma grids. The native face is very similar; violin composition,
finger poses and watch framing change, without establishing a general quality
repair. Native watch lettering and the speaking-face ASR error remain wrong.
Retain the native path as an independent review baseline. No serving candidate
is promoted. The original decoder matches closely on fixed face/watch latents;
raw-frame PSNR is 57.83/53.88 dB. The next decision needs perceptual review of
the native versus current denoiser, rather than assuming either is inherently
better from its dtype or latent distance. Better conditioning/reference inputs
or generator/refinement training remain possible avenues, not completed fixes.

## Completed study: denoiser quality at unchanged inference cost

Authorized 2026-12-13. User review prefers all-eight VC to Sol6/VC2 and finds
it visually close to the dense-attention control. That control still uses an
FP4 denoiser/decoder; keep the separate BF16 denoiser control explicit.
Branch `codex/h3-svdquant-quality` starts at `81173f2`. Preserve eight PDD
evaluations, 1344×768, 124 frames, stereo and both separate reference routes.

- [x] Refresh the selected 9.2 s hybrid and all-eight VC baselines: 9.220 s
  and 11.099 s complete MP4 respectively, with exact repeated trajectories.
- [x] Correct the offline activation simulator's scale-rounding mismatch.
  Native unpacking/integration checks pass. Four real-layer pilots reduce
  simulator mismatch to ~0.3%, but barely change actual output error; defer
  a costly all-layer smoothing rerun without stronger evidence of benefit.
- [x] Refit the existing rank-32 correction against native output errors.
  All 200 layers improve calibration-validation error; median reduction 13%.
  Native SwiGLU remains exact on short/full shapes in blocks 0/36.
  This is not yet a held-out full-video quality claim.
- [x] Fit a second fixed-cost candidate that jointly adjusts the output
  channel scales already applied by the native epilogue, within a 10% bound.
  Calibration validation selects the joint candidate on all 200 projections.
- [x] Use only designated calibration prompts for fitting/selection. Keep
  original quality fixtures and broader motion/speech prompts out of training.
- [x] Compare fresh whole trajectories under dense attention, hybrid and VC;
  decode with an identical decoder and report video/audio differences.
  Correction-only improves BF16 video similarity on 3/6 scenes; joint on 2/6.
  Audio is mixed and a correction-only watch face duplicates a numeral.
  Keep the original default; neither is a dependable quality upgrade.
- [x] Bracket both candidates with complete-MP4 latency controls;
  verify repeatability, native SwiGLU compatibility and reference guards.
  Hybrid medians are 9.160 / 9.286 / 9.153 s for original / correction / joint;
  full-VC medians are 11.099 / 11.063 / 11.105 s. Closing control is 9.162 s;
  all 48 accepted requests repeat exactly, with 36 raw captures checked.
  Original controls also reproduce across separate processes.
  All 13 calibration/dispatch tests and reference guards pass. A scheduling
  collision invalidated the first hybrid timing; retain it as failed evidence
  and rerun with an exclusive GPU-phase lock after all quality work finishes.
- [x] Publish review clips, failures, reproduction commands and final selection.
  Forty local clips in 12 comparison groups have verified hashes and media
  structure. Keep the original default; improved fixed-cost denoiser quality
  remains unachieved. Browser automation is unavailable; playback UI remains
  for user review, with files, links, JavaScript and HTTP checked.
  [Draft PR #12](https://github.com/ec-jt/nunchaku/pull/12) is stacked on #11;
  implementation and measured evidence are recorded through `5a0a30e`.

Outcome: neither refit is promoted. A dependable quality gain at the accepted
speed remains open. Whole-block/trajectory calibration with broader fitting
data and a fresh acceptance split is a possible next experiment, not a result
claimed by this study. See [the complete report](SVDQUANT_QUALITY.md).

Quality improvements require held-out full-clip evidence, not just lower
calibration error. All-eight VC costs about 11.1–11.3 s in prior runs and is
measured separately; it is not silently relabeled as a 9.2 s result. Dedicated
Ref2VA retains its released 50-step checkpoint; VDN retains its separate
eight-evaluation DMD model. No T2VA overlay is applied to either route.

## Completed: fusion, reference acceptance and quality review packet

Authorized deeper fusion, attention, peer-transfer and reference acceptance on
2026-12-12; full matched quality comparisons added 2026-12-13. Branch
`codex/h3-fusion-acceptance` starts at `56bb551`. Server evidence lives under
`artifacts/fusion-acceptance`. Keep eight PDD evaluations, 1344×768, 124 frames
and stereo on the optimized T2VA path. Dedicated Ref2VA and VDN retain their
own released checkpoints and schedules.

- [x] Implement and test native FC1/SwiGLU/smoothing/FP4 packing. The accepted
  v2 preserves BF16 activation and FP4 scale/reciprocal rounding. Full-size
  operator improvement is about 7%; isolated device-memory checks pass.
- [x] Fuse return padding/packing and unpack directly into final head storage.
  Uneven tokens, reference layouts, asynchronous reuse and cache eviction pass.
  Packet bytes are unchanged; this removes staging rather than wire traffic.
- [x] Bracket the candidate with matched control runs. Warm complete-clip MP4
  is 9.203 s versus 9.314 s before/after (about 1.2%). Both original prompts
  preserve full trajectories and decoded MP4 streams exactly. Four additional
  prompts also preserve raw decoded AV, latents and MP4 streams exactly.
  Select native SwiGLU + return fusion, retaining explicit rollback switches.
- [x] Implement native QKV/projection/norm/96-channel partial RoPE/packet fusion.
  Captured operators show rare rounding differences; full trajectories change.
  The fastest combined candidate repeats a dialogue word. Keep QKV experimental.
- [x] Implement and benchmark matrix-free VC correction. Cooperative v4 is
  finite/repeatable but about 2.3× slower than the materialized operator; reject
  for latency. BF16 correction storage preserves existing values exactly and
  halves the buffer, with no isolated speed claim.
- [x] Implement deterministic grouping graph replay. Original/alternate inputs
  and retained output lifetimes pass. Full-VC trajectories match, but warmed
  MP4 is 11.267 s versus 11.262 s and new-shape capture is expensive. Keep the
  existing deterministic grouping and VC build as defaults.
- [x] Complete dedicated Ref2VA and VDN Ref2VA-like with portrait-only and
  portrait-plus-café fixtures. Dedicated uses its released 50-step INT8 convrot
  model; VDN uses separate BF16 eight-evaluation DMD weights. All four finish,
  retain visible reference attributes in sampled-frame review and recover
  “The coffee is ready” in unprompted ASR. These are capacity-sharded acceptance
  paths, not fast FP4/SP7 serving. Separate reference FP4 integration stays open.
- [x] Pin and calibrate SyncNet; retain its diagnostic offsets and confidence.
  VDN needed explicit device placement/context and FP32 frame statistics after
  a TF32 Cholesky failure; no jitter, checkpoint or step change. Failures remain.
- [x] Run 22 GPU regression cases plus native device-memory checks. Record the
  separate CUDA API recompilation warning rather than claiming it disappeared.
- [x] Finish the selected-path profile: 2.069 s exposed peer work and 1.280 s
  peer/attention overlap in a 7.771 s traced denoiser window; packet bytes unchanged.
- [x] Audit the complete broader hybrid/full-VC/dense-attention batch, motion,
  speech and lip-sync diagnostics. Keep FP4 weights/decoder/transport fixed.
- [x] Run fresh BF16-versus-FP4 denoiser controls with identical dense attention,
  layer placement and FP16 decoder, plus identical-latent decoder controls.
  Denoiser-only PSNR is ~13.37 dB; decoder-only PSNR is 42.89–48.44 dB.
  Broader ASR fails the final words of “paper bag” in all attention modes;
  retain the failure and distinguish it from timing/synchronization checks.
- [x] Build the complete offline review: 15 groups and 31 clips, separate audio,
  matched frames, zoom controls and raw similarity metrics. User review follows
  completion of implementation and benchmarks, rather than interrupting them.
- [x] Publish final evidence/reproduction commands and a draft PR stacked on #10.
  [Draft PR #11](https://github.com/ec-jt/nunchaku/pull/11), implementation and
  evidence commit `ea24580`. All 31 original review clips match their server
  hashes; local links and HTTP serving pass. Browser automation was unavailable,
  so interactive playback is left for the supplied user review.

Detailed outcomes and caveats: [fusion acceptance](FUSION_ACCEPTANCE.md).

Remaining work is explicitly separate: user perceptual/audio review of the
completed packet; optimized FP4 serving for both reference checkpoints; and
isolated INT8 transport-quality controls. Native eight-step versus undistilled
50-evaluation T2VA controls are now complete in `NATIVE_ARITHMETIC.md`.
No Nunchux kernel/performance parity is established.

## Completed follow-up: stream decoder frames into NVENC and overlap audio

Branch `codex/h3-streaming-av`, based on `7227090`; artifacts under
`artifacts/streaming-av`. Keep eight evaluations, model weights, both
reference routes and the 1344x768/124-frame stereo workload unchanged.

- [x] Refresh the matched control: 9.765 s MP4 / 8.969 s decoded AV.
- [x] Reuse stock temporal blending and submit only finalized frames to an
  independent NVENC worker. Bound queues and protect GPU buffer lifetimes.
  Stock serial pixels and every finalized batch match exactly on both latents.
- [x] Decode audio on the auxiliary GPU and encode AAC concurrently with
  video decoding/encoding; preserve audio normalization and timestamps.
  Four GPU tests pass, including asynchronous input and failure cleanup.
- [x] Compare serial, streaming-video-only and streaming-video-plus-audio
  full requests; validate exact latents, pixels, decoded video and audio.
  MP4 medians: 9.765 / 9.538 / 9.318 s. All 18 complete requests pass exact
  latent, raw-pixel/audio, decoded-video/AAC and timestamp checks.
- [x] Trace post-denoising overlap, test chunk boundaries/repeated requests,
  and select only a measured whole-clip improvement.
  Select concurrent video/audio: 4.6% less MP4 latency and 24.3% less work
  after denoising. Decoded AV readiness is 0.202 s later; preserve the serial
  option for that timing boundary. Keep eight evaluations and both routes.
  CUDA tracing observes audio/video overlap; NVENC hardware occupancy is
  unavailable on these cards and profiler event-coverage warnings are retained.
- [x] Publish code, evidence, reproduction/rollback commands and updated plan.
  [Draft PR #10](https://github.com/ec-jt/nunchaku/pull/10) is stacked on #9;
  implementation and evidence commit `5229309`.
  [Report](STREAMING_AV.md), [evidence](STREAMING_AV_RESULTS.json).
  Reference guards pass again. Full-model acceptance for both reference modes
  remains separately open. Default NVENC uses `H3_POSTPROCESS=av`; `off`
  restores serial export and `video` isolates video streaming.

## Completed follow-up: overlap peer transfers with attention and GPU video export

User authorization: implement and benchmark against the 11.2 s path, keep
eight evaluations and preserve both separate reference requirements.
Branch `codex/h3-overlap-nvenc`, based on `7396adf`; new artifacts under
`artifacts/overlap-nvenc`.

- [x] Refresh the matched SP7+auxiliary control on both held-out prompts:
  11.143 s decoded AV, 9.540 s denoising, 16.632 s through MP4.
- [x] Split independent attention heads into chunks; transfer QKV and return
  output on a communication stream while attention runs on the compute stream.
  Preserve token order, padding removal and all reference/text/audio rows.
- [x] Test sequential chunking separately from actual overlap, including
  real-size attention, exact transfer/trajectory parity, asynchronous reuse,
  and reference-layout invariants. Keep unsupported routes on their existing
  implementation; do not replace VDN's window/linear attention with dense VC.
  Both per-chunk and grouped publication pass exact real-size operator,
  asynchronous reuse and cache-eviction checks. Initial four-head overlap
  takes 9.306 s decoded AV / 7.712 s denoising; serial chunking takes 13.788 s.
  All 24 initial full-request video/audio trajectory comparisons are exact.
- [x] Benchmark complete requests, inspect an overlap trace, and select only
  a measured improvement without reducing steps or changing weights.
  Grouped four-head overlap takes 9.186 s decoded AV / 7.621 s denoising.
  The trace observes 1.279 s of copy/attention overlap. All 42 full-request
  video/audio trajectory comparisons, including final export runs, are exact.
- [x] Keep decoder pixels on GPU and feed NVENC through a device-memory
  interface. Measure generation and MP4 export separately; check colour,
  frame count, timestamps, stereo audio, compression error and file playback.
  nvJPEG is an image codec, not the MP4 video export path.
  The final preset takes 8.988 s decoded AV and 9.764 s through MP4; export
  is 0.782 s. Raw pixels and decoded AAC match the old path. Both current
  clips pass frame/timestamp/colour checks, with 42.14/43.59 dB codec PSNR.
  NVENC files are larger. Software tracing confirms GPU surface copies and
  no raw-pixel D2H copies. Seventeen GPU regression tests pass.
- [x] Publish code, evidence, reproduction commands and an updated plan.
  [Draft PR #9](https://github.com/ec-jt/nunchaku/pull/9) is stacked on #8;
  implementation/evidence commit `51e5fe6`. The selected preset enables
  grouped four-head overlap and GPU NVENC export, with explicit rollback.
  Details: [report](OVERLAP_NVENC.md) and [evidence](OVERLAP_NVENC_RESULTS.json).
  Dedicated Ref2VA and VDN Ref2VA-like full-model validation remain open;
  preserving their routes/geometry is not a new end-to-end support claim.

## Completed follow-up: output review, smaller layouts and consumer-stream peer copies

Branch `codex/h3-peer-layouts`, based on `a3dda24`; new artifacts under
`artifacts/peer-layouts`. Keep 1344x768, 124 frames, eight PDD evaluations,
the calibrated FP4 weights and both reference requirements unchanged.

- [x] Present both selected Sol/VC clips for user review. Prior sparse-frame
  and offline ASR checks are evidence, not full perceptual/audio acceptance.
- [x] Measure current SP1, SP2, SP4 and SP7 with the same prompts and timing
  boundaries. State auxiliary cards explicitly: resident SP2/SP4 use 3/5 total
  GPUs; true single-GPU mode stages the encoder/VAEs. Keep failed attempts visible.
- [x] Fix the SP2 packet kernel's grid.y overflow and add a large-grid
  regression case. The first attempt failed at launch, not from memory use;
  the repaired layout completes both prompts. All 27 GPU tests pass.
- [x] Test native copy-engine pulls on each consumer's stream, using explicit
  CUDA IPC mappings and existing ready/done events. Do not change packet math.
  The generic mapped-pointer route is byte-correct but 5x slower on large
  transfers and is rejected. Explicit peer-device copies take 14.489 s before
  explicit peer-access setup and 11.148 s after it, versus 11.205 s for the
  paired control. Keep the established preset: the 57 ms difference has
  overlapping ranges and does not establish a material end-to-end gain.
- [x] Verify bytes, asynchronous reuse, cache eviction and complete trajectories;
  adopt only a measured full-request improvement and refresh its profile.
  All 36 trajectory checks pass; SP2/SP4 also match SP7 exactly. The fresh
  9.783 s traced denoise includes 3.489 s peer copies, 2.312 s attention and
  1.968 s FP4/low-rank work. Full-request medians are 55.208 s SP1,
  26.270 s SP2+aux, 16.121 s SP4+aux and 11.205 s retained SP7+aux.
  Details: [PEER_LAYOUTS.md](PEER_LAYOUTS.md) and
  [machine-readable evidence](PEER_LAYOUTS_RESULTS.json).
- [x] Update the report, plan and review branch with all outcomes. Published
  [draft PR #8](https://github.com/ec-jt/nunchaku/pull/8), stacked on #7;
  implementation/evidence commit `05be716`. The fastest established preset
  remains selected. Both full reference-mode validation gates remain open.

## Completed follow-up: peer transfers and repeatable fused VC

User authorization: benchmark against the 11.901 s path, retain eight PDD
steps and preserve dedicated Ref2VA and VDN Ref2VA-like as distinct routes.
Branch `codex/h3-peer-vc-fusion`, starting at `bbfb030`; outputs isolated under
`artifacts/peer-vc-fusion`. The new selected preset uses Sol for six
evaluations and fused VC for the last two, with local barriers and IPC hidden-state gathers. Matched warm
latency is **11.111 s**, versus 11.901 s previously and 11.962 s on the fresh
control. Transfer-only Sol/INT8 is 11.338 s and retains exact control latents.
Details are in [PEER_VC_FUSION.md](PEER_VC_FUSION.md).

- [x] Test native peer reads, direct pushes and concurrent copy streams. All
  preserve bytes but are slower; keep copy-engine pulls. A local process-shared
  barrier improves the SP7 packet exchange from 8.927 to 6.991 ms. Stress
  tests cover asynchronous reuse and cache eviction.
- [x] Implement exact-byte hidden-state IPC all-gather: 405.9 MB takes 22.095 ms
  versus NCCL 92.306 ms; asynchronous reuse checks pass. Full-request adoption
  passes matched latency and exact video/audio latent equality on both prompts.
- [x] Isolate VC variation to grouping: repeated permutations differ at about
  36,000 positions, while attention on a fixed permutation repeats exactly.
  Native fixed-order centroid reductions remove operator variation.
- [x] Verify complete VC and Sol+VC video/audio trajectories repeat exactly,
  with three requests per held-out prompt. Full VC with the same fast transport
  takes 13.597 s; select the 11.111 s hybrid instead.
- [x] Complete three-pass post-RoPE FP4 preparation with combined K/V gather,
  quantization and score correction. Six new tests pass. Real 124/243-frame,
  seven/full-56-head operator cases pass with matched sampled attention error.
  Late-step 124-frame VC is 8.684 ms versus 8.797 ms for the prior fused-Q/K path.
- [x] Check reference-token invariants for one and multiple mixed-aspect images
  against installed Comfy and pinned VDN layouts. Preserve both checkpoint
  routes and supported schedules. These are geometry guards; complete reference
  inference/fidelity/latency remain open below.
- [x] Run matched complete requests and 26 passing GPU tests. Promote the
  measured hybrid; keep the byte-preserving transfer-only option available.
- [x] Finish selected-path profile/audio audit: 30 exact video/audio equality
  checks pass; offline ASR recovers both dialogue clips. The final preset
  confirmation is 11.173 s. Its 9.924 s traced denoise contains 3.462 s IPC,
  2.328 s attention and 1.968 s FP4/low-rank, with negligible NCCL.
- [x] Package the preset, rollback commands, benchmark report and
  [machine-readable evidence](PEER_VC_FUSION_RESULTS.json).
- [x] Publish [draft PR #7](https://github.com/ec-jt/nunchaku/pull/7), stacked
  on #6. Implementation/evidence commit: `03808d4`; local and GPU source hashes
  match the benchmark audit. Both complete reference-mode gates remain open.

## Current priority: reproduce the disclosed Nunchux stack

User steering, 2026-12-12: focus on achieving Nunchux's setup. Keep the reference
requirements below, but defer VDN integration and further FourTune/DeltaQuant
expansion while resolving the measured reproduction gaps. These related methods
are not confirmed ingredients of the advertised Nunchux H3 runs.

Rechecked targets must stay separate:

| Target                                                                                           | Disclosed setting                                                                                                                 | What is still unknown                                                               |
| ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| [Laptop demo](https://www.nunchux.ai/blog/real-time-video-generation-on-a-single-laptop-locally) | Embedded table specifies H3 at **832x480, 1.05x real time**, text/image-to-video with stereo audio; RTX 5090 Laptop, 24 GB, 175 W | Exact weights, steps, precision allocation, residency and timing boundaries         |
| [VC paper, Appendix A/B](https://arxiv.org/html/2609.15810v2)                                    | H3 at 1344x768, 243 frames, **eight-step Alibaba PAI PDD**, Euler and no CFG; separate kernel and denoiser timing                 | Private kernel source; exact parity with our independent port                       |
| [MI355X cloud run](https://www.nunchux.ai/blog/video-generation-on-amd-mi355x)                   | 1344x768, 124 frames, 1.33 s on eight MI355X; includes text and both VAE decodes, excludes MP4; custom MXFP6                      | Optimized step count, full precision map, parallel layout and component-level times |

Corrections: laptop resolution is now verified from the page's iframe table,
not inferred from a hosted tier. Fitting a 40 GB BF16 transformer into 24 GB
does not uniquely establish FP4 or a particular SVDQuant recipe. The public
attention paper already uses the PDD family we have; it does not require a new
four-step model. Its setup does not prove the cloud/laptop runs use eight steps.
The [attention blog](https://www.nunchux.ai/blog/attention-is-the-video-bottleneck)
distinguishes public VC (1.59x on B200) from proprietary Nunchux Attention
(1.91x); both are relative to BF16 FlashAttention-4, not our Sol/INT8 stack.

Workstreams for reproducing the disclosed stack (completed measurements below):

1. Establish faithful matched baselines: keep 1344x768/124-frame cloud work,
   add an explicitly separate 832x480 laptop comparison, and use the paper's
   243-frame setting for attention parity. Record kernel-only, preprocessing,
   denoising and decoded-AV timing separately. Keep our eight PDD evaluations
   explicit wherever the private benchmark's count is unknown.
1. Close the VC implementation gap. Our native V preparation and ExpCast port
   still materialize Q/K intermediates and a correction matrix, and grouping
   uses eager operations. Reproduce the paper's fused preparation and tune the
   complete attention kernel for SM120. Test SP1 with all heads as well as
   SP8's seven-head partition. A passing arithmetic test is not speed parity.
1. Refresh the full calibrated eight-step trace and address communication.
   The earlier hybrid trace measured 22.776 s NCCL residence/peer waiting and
   2.610 s transport packing, versus 2.174 s attention, with 800 all-to-alls.
   Measure complete requests when changing the GPU layout, collective format
   or overlap. Gen4 x16 endpoints do not reproduce the MI355X peer fabric.
1. Optimize auxiliary placement and decoder scheduling. Latest baseline stage
   medians are 5.689 s text/load, 6.130 s offload and 6.212 s video decode;
   isolated resident text compute was about 0.23 s in the earlier profile.
   Test resident auxiliary models and parallel independent decoder tiles,
   including their effect on the denoiser's available GPUs and memory. CUDA
   graphs alone cannot remove the measured transfer budget.
1. Resolve same-seed trajectory variation and broaden quality/reference checks
   before promoting a replacement. Keep the correctly calibrated FP4 weights;
   another precision change must beat the whole request, not only a GEMM.

The proprietary optimizer's exact H3 weights/precision map and Nunchux Attention
remain unavailable to this implementation. Custom MXFP6 on MI355X does not
specify a complete W6A6 H3 recipe for RTX 5090. The public posts also do not
establish VDN, DeltaQuant, FourTune, DWD or a particular caching algorithm in
their H3 deployment. Use those only as explicitly separate hypotheses.

### Previous implementation checkpoint

Branch `codex/h3-nunchux-runtime`, based on `313772c`. Outputs are isolated in
`artifacts/nunchux-runtime` on server37; implementation and acceptance remain
separate. The runtime implementation has achieved 49.159 to 11.901 seconds
to decoded AV, with failed diagnostics retained. The selected configuration,
final profile and validation are in [NUNCHUX_RUNTIME.md](NUNCHUX_RUNTIME.md)
and [the machine-readable evidence](NUNCHUX_RUNTIME_RESULTS.json).

- [x] Run 832x480/SP1 full-request baseline, eight PDD evaluations, prompts 3/4.
- [x] Refresh calibrated 768p/SP8 trace: 29.85 s invocation, 22.68 s NCCL,
  2.61 s transport preparation, 2.17 s attention and 1.60 s FP4 projections.
- [x] Implement native strided INT8 transport packing/unpacking; six exact
  packet/output tests pass for two/seven/eight destinations and FP16/BF16.
- [x] Implement parallel stock temporal decoder dispatch and a resident
  auxiliary-GPU pipeline. Fixed-order reduction resolves the initial parity
  failure: both held-out clips now match serial decoding pixel-for-pixel.
  GPU byte-pixel conversion also matches exactly, reducing decode to 1.3 s.
- [x] Isolate layer variation to atomic low-rank reduction; implement an
  opt-in fixed-order reduction. All six probed calibrated layers are now
  bitwise repeatable. Both full video/audio trajectories are repeatable too.
- [x] Finish SP7+auxiliary pipeline: 33.5 s decoded AV with native INT8/NCCL,
  15.680 s with direct CUDA IPC pulls, 13.529 s with byte pixels, and
  **11.901 s with event-ordered IPC** (4.13x faster than the calibrated baseline).
- [x] Benchmark exact-byte IPC transport end to end; NCCL and IPC produce
  identical video/audio latents on the paired comparison. SP4+auxiliary takes
  17.806 s and is slower. Event mode is selected: four warm requests range
  from 11.878 to 11.972 s; its video/audio latents match synchronized IPC exactly.
- [x] Validate fused Q/K preparation (20 combined runtime tests pass) and
  capture real 243-frame, 56-head inputs. Native descriptor overflow exposed
  at this size is fixed with 64-bit layout and preprocessing offsets.
- [x] Finish full-head VC benchmark: late-step VC 286.885 ms versus previous
  port 303.113 ms and INT8 328.106 ms. Early grouping adds 212.730 ms; the
  correction matrix and grouping remain substantial implementation costs.
- [x] Test 480p single-GPU residency, including expandable allocator retry:
  both fail during denoising at over 31 GiB. Keep staged 22.534 s control separate.
- [x] Compare complete requests: Sol+VC 11.888 s is within timing spread of
  Sol/INT8 11.901 s; all-step VC takes 14.022 s and fails bitwise repeatability.
  Keep Sol/INT8 as the default. Final preset confirmation takes 11.735 s.
- [x] Finish runtime validation: 20 tests pass; IPC stress and cache eviction
  pass without teardown warnings; the final preset retains exact latents.
  Offline ASR recovers the requested dialogue without expected-text input.
- [x] Finish trace: 10.724 s invocation, with 3.239 s IPC copies, 2.438 s
  attention, 1.967 s FP4/low-rank, 0.768 s NCCL and 1.407 s uncovered
  host/event/peer gaps. Per-device and all-context interval unions are retained.
- [x] Package the validated preset, benchmark report and raw summary.

The peer/VC follow-up above completes three-pass post-RoPE preparation and
full-trajectory repeatability, and reduces peer-transfer cost. Remaining work
is not claimed complete: full reference-route validation, broader video/audio
quality, fusion across RoPE/collectives, removal of the correction matrix and
further peer scheduling. The private Nunchux kernel/precision map and MI355X
interconnect are not reproduced. The 1.33 s target remains unmet.

The laptop HTML
and extracted table are saved in local `work/research-evidence/` with the
`nunchux-laptop-20261212` and `nunchux-laptop-table-20261212` prefixes.

## Hard requirement: retain both reference modes

User clarified on 2026-12-12 that **dedicated MiniMax Ref2VA and VDN's
FL2VA-based Ref2VA-like mode must both remain available**. Evaluate VDN at
the existing eight-evaluation budget. Do not substitute the FourTune four-step
pilot for this work, conflate the two reference modes, or apply FL2VA adapters
to the dedicated Ref2VA checkpoint without validation.

Both full-model routes now pass the one-/two-reference functional fixtures
in the fusion acceptance report. The fast Nunchaku timing fixtures remain
T2VA-only; optimized reference integration is still separate. Pinned research,
assembly constraints and the validation matrix are in
[the VDN/reference plan](VDN_REFERENCE_PLAN.md).

- [x] Inspect the released architecture, SM120 paths, reference conditioning,
  adapter merge order, memory requirements and Ulysses communication.
- [x] Locate the existing dedicated Ref2VA checkpoint; preserve it and its route.
- [x] Validate both reference modes independently on one/two mixed-aspect
  references, retaining each model's supported schedule. Separate optimized
  FP4 reference serving is not established by these capacity-sharded results.
- [ ] Benchmark VDN at eight evaluations on the same workload, then calibrate
  the correct merged VDN model for FP4 and compare suitable layouts.

## Completed follow-up: DeltaQuant, FourTune and VC

Authorized 2026-12-12 after the completed calibration comparison. Development
branch: `codex/h3-delta-fourtune-vc`, based on `afe89e5`, published as
[draft PR #5](https://github.com/ec-jt/nunchaku/pull/5), stacked on PR #4.
The calibrated eight-step baseline and its model artifacts remain available.

- [x] Recheck public sources: DeltaQuant code link remains a placeholder;
  FourTune has no verified released H3 implementation; public FlashInfer VC
  supports SM100/SM103, not SM120.
- [x] Implement DeltaQuant video-cube decomposition and native GPU reduction,
  quantization, residual packing, low-rank packing and output restoration.
  Native FP4, FP6 and FP8 core options are benchmarked on real H3 captures.
  Global sequence-shard cube sharing is unsupported; do not enable shard-local
  cubes as a substitute. The paper's fused core-accumulation GEMM is not reproduced.
- [x] Implement SM120 VC ExpCast-FP4, quantized probability normalization,
  V-mean restoration, video-only grouping and first-quarter smoothing.
  Native V gather/mean/FP4 transpose packing matches Sage3's packed bytes.
  Hardware paired FP4 conversion is verified in the compiled instructions.
- [x] Implement FourTune-style frozen transposable 16x16-scaled residuals,
  frozen stabilizers, trainable LoRA and native FP4 forward/input-gradient GEMMs.
  Two H3 QKV layers each completed 128 optimizer steps with lower held-out error.
- [x] Finish the full-resolution 8-to-4 progressive-distillation pilot,
  held-out endpoint evaluation and all-200-layer export validation. This is
  separate from the paper's FLUX pi-Flow experiment; three training prompts do
  not establish production video/audio quality.
- [x] Compare the student on SP1/SP2/SP8 with the eight-step baseline and a
  matched four-step control without trained LoRA. Keep the final two evaluations
  dense in every Sol arm. Measure full pipeline on the fastest layout, SP8.
- [x] Decode all eight held-out clips, review representative frames and the
  student dialogue sequence, measure signal/ASR diagnostics and repeat variation.
  Perceptual audio and lip-sync acceptance remain open; no listening was done.
- [x] Save final operator, training, export, timing, quality and source-identity
  evidence; update the adoption recommendation and reference-mode requirements.
- [x] Publish final evidence and refreshed recommendation in PR #5.

### Completed results: 2026-12-12

Implementation scope, measurements and reproduction commands:
[DeltaQuant/FourTune/VC report](DELTA_FOURTUNE_VC.md),
[machine-readable evidence](DELTA_FOURTUNE_VC_RESULTS.json).
Artifacts: `/mnt/nvme0/h3-svdquant-20261211/artifacts/delta-fourtune-vc`.

- **Tests:** 14 quantization building-block tests, six final-v4 VC tests and
  one differentiable H3 block equivalence/backward test pass on SM120.
- **DeltaQuant:** eight full-resolution H3 QKV captures. Median case times:
  baseline FP4 13.290 ms, native FP4 core 17.263 ms, native FP6 core 18.268 ms,
  native FP8 core 24.474 ms. Mean relative errors: 6.07%, 6.08%, 5.26%, 5.20%.
  No latency win over existing FP4. FP6 requires additional W6 core weights;
  the full-token residual stays FP4. The early incorrect low-rank packing run
  is retained as invalid evidence and excluded from all results.
- **VC:** v4 native preparation/ExpCast takes 10.497 ms versus dense INT8
  10.328 ms and Sage3 8.485 ms. Native grouped VC takes 11.788 ms plus about
  7 ms whenever grouping is rebuilt. No measured latency win; keep opt-in.
  v1/v2/v3/v4 builds and their results remain separately identified.
- **Training/export:** all 32 full-model updates and 35,200 native FP4 backward
  calls finished with finite gradients. Mean held-out endpoint loss fell
  1.87%, with the last interval slightly worse. All 200 exported layers and
  400 adapter tensors pass the audit; fused versus separate adapter error is
  below 0.08% on four held-out inputs. Student and control live in
  `models/h3-fourtune-pilot-4step` and `models/h3-fourtune-untrained-4step`.
  `distillation/adapters-latest.pt` is a factor snapshot, not optimizer-resume.
- **Layouts:** cached-conditioning warm medians are 29.740 s for eight-step
  FP4/SP8, 15.246 s for the four-step student/SP8, 22.230 s for student/SP2,
  23.308 s for student/SP1, and 15.129 s for the untrained four-step control/SP8.
  SP1 fits (18.53 GB peak), but SP8 is fastest. The control confirms that
  reducing evaluations provides the speedup; training is for quality recovery.
- **Full pipeline:** eight-step baseline versus four-step student, both SP8:
  49.159 versus 29.682 s through decoded AV, 54.768 versus 35.364 s through MP4.
  Denoising is 29.651 versus 15.234 s. Encoder/offload staging also differs,
  so do not attribute the whole pipeline decrease to training or step count.
  Four warm timings per arm, after excluding the first request of each prompt.
- **Quality:** four-step clips retain broad actions but look softer and show
  hand/object smearing. No established perceptual improvement over the control.
  Student-to-BF16 PSNR is 13.411/12.457 dB across the two held-out clips, which
  is similarity rather than a quality score. Large same-seed trajectory
  variation persists. All eight audio arrays are finite without clipping;
  unprompted Whisper recovered the dialogue in all four versions. This is
  not listening or synchronization approval.
- **Recommendation:** retain the eight-step calibrated path as the comparison
  baseline. Leave all three research candidates opt-in. The four-step pilot
  does not satisfy the eight-step VDN/dual-reference requirement; no current
  T2VA result validates either reference mode.

`run-followup.sh`, `run-final-validation.sh` and the final audit completed.
No training or timing job is left running. Their outputs must not be overwritten.
The prior trace puts roughly 23 of 30 denoising seconds in communication;
DeltaQuant/VC arithmetic changes cannot remove that budget. VDN needs a measured
communication-aware integration, not a speedup extrapolated from datacenter GPUs.

Last synchronized: **2026-12-12, after native kernels, full pilot, timings and
quality review**. This is the canonical execution plan. Keep research,
implementation and measured acceptance distinct.

## Prior completed calibration experiment

[Results and recommendation](FULL_SVDQUANT_RESULTS.md),
[machine-readable evidence](FULL_SVDQUANT_RESULTS.json),
[draft PR #4](https://github.com/ec-jt/nunchaku/pull/4), stacked on profiling PR #3.
The prior matched eight-step full-pipeline result was calibrated FP4/SP8 at
**49.709 s decoded AV**; the new follow-up retime is **49.159 s**.
Both remain experimental because repeatability and perceptual audio acceptance
are open. The decoder-only change has the clearest isolated evidence.
The following sections preserve the calibration experiment's scope and evidence.

## Objective and accepted scope

Implement the published SVDQuant calibration procedure for the **eight-step
PDD H3 model and video decoder**, compare it against the existing FP4/FP6
path on identical workloads, and select the best measured single-clip path
with reviewable video/audio quality. Continue the work through benchmarking
and delivery in the user's `ec-jt/nunchaku` fork.

The user relaxed the earlier byte-identical/near-lossless restriction. Lossy
experiments are authorized; numerical similarity still needs reporting and
video/audio review. The old pi-H3 handoff is background, not the active plan.
Do not silently substitute a different model, resolution or step count.

## Fixed comparison

- Host: `ubuntu@10.101.8.137` (server37), eight RTX 5090s, unchanged 400 W limits.
- Fresh benchmark evidence confirms **all eight GPUs at Gen4 x16 and 100%
  utilization**: `artifacts/full-svdquant/pcie-under-benchmark.json`.
  Idle Gen1 is power management. Endpoint width does not imply unshared
  upstream bandwidth.
- Workload: 1344x768, 124 frames, eight PDD evaluations, CFG 1, held-out
  conditioning indices 3/4 and seeds 1003/1004.
- Current winning layout: SP8, resident denoiser, Sol attention for six steps
  and dense INT8 for the last two, packed INT8 transport.
- `NCCL_P2P_LEVEL=SYS`, peer reads enabled, one NCCL channel. Previous SP1,
  SP2 and TP2xSP4 results remain documented; no layout change without a fresh
  matched comparison after the model changes.
- Time fresh text encoding, denoising and both decoders. Report MP4 export
  separately. Report checkpoint construction separately; request transfers
  stay inside request timing. Never benchmark latency alongside calibration.
- Three full requests per held-out prompt after denoiser warmup. Exclude the
  first full request per prompt from warm medians. Report the small sample
  count and same-seed variation.

## Completed work

- [x] Existing native FP4 and FP6 paths, PDD integration and layout comparison.
- [x] Full pipeline profile: [PIPELINE_PROFILE.md](PIPELINE_PROFILE.md).
- [x] Upstream FLUX recipe, branches and open PR audit:
  [FLUX_SVDQUANT_RESEARCH.md](FLUX_SVDQUANT_RESEARCH.md).
- [x] Related-author research and public VC implementation audit:
  [AUTHOR_RESEARCH.md](AUTHOR_RESEARCH.md).
- [x] Implement pinned DeepCompressor smoothing search, iterative low-rank
  refinement, attention-output scoring for QKV, native packing and manifests:
  [FULL_SVDQUANT.md](FULL_SVDQUANT.md).
- [x] Merge fixed PDD weights before quantization, preserving the remaining
  PDD components and avoiding double application at runtime.
- [x] Capture fresh BF16 PDD activations from calibration indices 0–2 at the
  target resolution, frames and eight-step schedule: all 200 projections.
- [x] Capture decoder inputs from those teacher latents: all 144 projections.
- [x] Validate FP64 Gram eigendecomposition against leading full-SVD
  reconstructions, FP16/BF16 packing and checkpoint reload, and decoder
  dispatcher execution: five targeted tests passed.
- [x] Run one calibrated decoder QKV layer through the actual full-resolution
  ComfyUI decoder: finite 124-frame output, 56 quantized calls, FP8 scales intact.
- [x] Complete all 144 decoder projections and assemble the decoder manifest.
  Full integration executes all 144 layers (56 calls each) and produces finite
  124-frame video. The first held-out fixed-latent comparison achieves
  **45.409 dB PSNR** against FP16 decoding. This concurrent correctness run
  supplies no latency claim; the clean serial decoder benchmark below is complete.
- [x] Prepare paired pipeline, isolated decoder and summary scripts.

## Completed comparison and delivery

- [x] Complete 200 denoiser projections: **200/200 saved**.
  All calibration workers have stopped. Maximum saved native-packing relative error is
  0.00718. This is implementation agreement, not whole-video quality.
- [x] Complete 144 decoder projections: **144/144 saved**.
  Workers 0/3/4/5 hit FP16 intermediate overflow and completed after a fix.
  The global weight scale must run on the FP32 accumulator before conversion,
  not in the later channel-scale stage. The isolated failed layer's error fell
  from about 3,200 to 0.00128 against the native reference. The five targeted
  tests passed again with amplified-input coverage. New checkpoints persist
  the scalar in layer metadata; loading early checkpoints folds their uniform
  channel scale into the accumulator scale. Both modern and early checkpoint
  reload regression cases pass. Full decoder execution now passes too.
  The corrected path completed the paired benchmark and quality checks.
- [x] Assemble both manifests after complete validated coverage.
- [x] Confirm all calibration processes have ended and GPUs are otherwise idle.
- [x] Run the baseline full-pipeline arm: six requests complete, four retained
  for warm medians. **30.215 s denoising, 54.687 s decoded AV, 60.167 s MP4**.
- [x] Run the calibrated full-pipeline arm serially after baseline: six requests,
  four retained for warm medians. **29.778 s denoising, 49.709 s decoded AV,
  55.215 s MP4**. Decoded-AV latency falls 9.10%; denoising falls only 1.45%.
- [x] Run the decoder-only comparison on identical held-out latents, with
  hooks proving all 144 quantized modules execute 56 times per warmup.
  Per-prompt medians: FP16 **13.266 / 13.306 s**; FP4 **6.063 / 6.077 s**.
  Peak allocated memory: **5.943 / 2.605 GB**. Three timed calls per case.
- [x] Compare both arms to matched BF16 PDD references, and isolate decoder
  error by comparing identical latents through FP16 vs FP4 decoding.
  Decoder-only isolation is complete: **42.892 / 48.296 dB PSNR**,
  **0.99080 / 0.99455 mean SSIM**, across all 124 frames of each held-out clip.
  Whole-pipeline PSNR is **13.493 / 12.473 dB baseline**, **12.523 / 13.071 dB
  calibrated**. Neither path is near-lossless; two variable samples cannot
  establish a causal quality ranking.
- [x] Review representative video frames and objective raw-audio measurements, including
  clipping. Both arms' representative frames have been inspected; subjects and
  actions remain coherent in these samples. Audio listening is unavailable
  in this model session; supply reviewable clips and leave perceptual audio and
  audiovisual synchronization acceptance explicitly open. PSNR/SSIM/latent
  error alone cannot establish acceptability.
  All four audio arrays are finite with no clipping. Unprompted cached Whisper
  Small recovered “Look what I found” from both dialogue clips. This is a
  word-retention check, not subjective listening or synchronization approval.
- [x] Measure same-seed repeat variation. Adjacent-repeat video latent relative
  RMSE is **0.561–0.625 baseline / 0.398–0.605 calibrated**; audio is
  **0.172–0.257 / 0.210–0.487**. These are substantial differences, not noise
  to omit. Full calibration does not resolve repeatability.
- [x] Retain both paths and state the quality limits. The full FP4 candidate
  is fastest in this matched pair, but not promoted as deterministic or
  near-lossless. Existing hybrid DiT plus new decoder is a possible ablation,
  not a measured third arm. Broader quality/sensitive-layer work remains a
  follow-up rather than a silently substituted result.
- [x] Save timings, quality measurements, source/checkpoint hashes and media;
  update this plan and the final results report.
- [x] Commit/push the final results (`0a48676`) and open
  [draft PR #4](https://github.com/ec-jt/nunchaku/pull/4).

## Open limits and next decision

- Isolate substantial same-seed FP4 variation before service promotion.
- Complete human listening and audiovisual synchronization review on the
  saved clips; expand calibration and held-out coverage before broad claims.
- For further latency work, measure communication/residency alternatives on
  the complete request, retaining identical workload and explicit timing bounds.
- Keep the research candidates below separate from completed implementation.
  DWD/pi-H3 and VDN remain separate model changes. The completed independent
  DeltaQuant, FourTune and SM120 VC follow-up is recorded above; it does not
  retroactively change the calibration results below.

## Why the remaining gap is not just GEMM precision

The previous profile measured about 30.3 s denoising, 55.25 s to decoded AV
and 61.07 s through MP4. Approximately 22.78 s of traced denoising was NCCL,
2.61 s transport packing, 2.17 s attention, 1.52 s FP4/low-rank computation
and 0.64 s FP6 computation. Video decoding was about 14 s, including 10.57 s
of FP16 GEMMs. Encoder execution/loading and cleanup cost about 10.48 s.

These are prior measurements, not results from the new calibration. Faster
local GEMMs cannot eliminate the communication budget. Decoder quantization
has a larger direct opportunity; component staging remains a separate cost.

## Research-driven next candidates, conditional on the current result

Before promotion, isolate the FP4 repeat variation; upstream deterministic
low-rank reduction PR #820 is a diagnostic lead, not a proven fix. For latency,
prioritize measured communication and component staging. DeltaQuant remains
the strongest video-specific *quantization-quality* lead; its paper does not
show that another GEMM optimization will remove our communication budget.

| Research track | Candidate and evidence                                                                                                             | What must be demonstrated before adoption                                                                                                                                                                                                                  |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Quality        | DeltaQuant: eight shared VC authors; FP8 local means plus FP4 activation residuals; custom Nunchaku W4A8/core accumulation kernels | H3 token geometry and joint audio/text handling; actual accuracy gain and native SM120 speed. Independent operator implementation is now measured above; no latency win and no global SP cubes. No official implementation found in the inspected sources. |
| Systems        | Communication and decoder scheduling, informed by StreamDiffusionV2                                                                | Reduce actual single-clip critical-path transfers or overlap work. Streaming FPS and multiple in-flight clips cannot be substituted for one-clip latency.                                                                                                  |
| Attention      | Public VC-Attention in FlashInfer/TRT-LLM                                                                                          | Independent SM120 port is now benchmarked above without a speed win. Public support is SM100/SM103. Preserve joint-sequence token handling; private NVFP4 H3 code is unavailable.                                                                          |
| Training       | FourTune: quantized training/distillation with a frozen numerical stabilizer and trainable LoRA                                    | Native FP4 pilot, export and clip comparisons are complete above. Broader data and quality recovery are still required; the published paper speedup is training throughput.                                                                                |
| Kernels        | QKV/RMS/RoPE and SwiGLU fusions; deterministic low-rank reduction PR                                                               | Fit H3's layouts and prove numerical behavior and speed. These are independent from the completed calibration algorithm.                                                                                                                                   |
| New model      | DC-VideoGen, Radial Attention, DWD or a new few-step student                                                                       | New model adaptation/quality experiment. No claim of drop-in decoder replacement or identical model semantics.                                                                                                                                             |

Concrete DeltaQuant details: 16-token cubes (4x1x4) during the initial
25–30% of steps, 64-token cubes (4x2x8) later, rank 128 for Wan and 64 for
LTX, FP8 core-token groups of 64, and 6-bit cross-attention K/V projections.
Its combined Wan benchmark is on an RTX 5090; it is not an H3 benchmark.

Correction preserved: VC-Attention now has public merged implementations
(FlashInfer #6296/#6306/#6721, TensorRT-LLM #20068). The earlier blanket
statement that no public code exists is outdated. The inspected Nunchaku
branches still did not reveal the private H3 engine.

Nunchux confirms custom MXFP6 and joint post-training/runtime optimization,
but its H3 step count, full precision allocation and multi-GPU recipe remain
undisclosed. Author overlap makes techniques plausible, not confirmed.
Their MI355X timing includes VAE decoding. **DWD removes a decoder; DMD
reduces diffusion steps. They are separate techniques.**

## Reproducibility and recovery

- Local checkout: `/Users/jamestrappett/Documents/Codex/2026-12-11/can/work/nunchaku`.
- Remote root: `/mnt/nvme0/h3-svdquant-20261211`; checkout `nunchaku`, Python
  `.venv/bin/python`, ComfyUI `ComfyUI`, source dependency `deepcompressor`.
- Branch: `codex/h3-full-svdquant-calibration`, based on
  `6e9ebb3513d60b2def270ffbfae523ff621202fb`. Implementation and research were
  committed and pushed as `44b51136910982450dc8f16af2912c78375d1715`.
  The GPU checkout was verified against the same committed tree.
- DeepCompressor: `69f3473f5e1c1504bae35cc50c7858ef900a9b17`.
- ComfyUI: `9e5ee761936faf42fea4fe90de5021e26c26caba`.
- Torch 2.11/CUDA 13.3; calibration uses `TORCH_CUDA_ARCH_LIST=12.0` and
  `omniconfig==0.1.10`. Research-only PDF dependencies live separately under
  `artifacts/full-svdquant/research/lib`.
- Captures/manifests: `artifacts/full-svdquant/calibration/{dit,decoder}` and
  `dit-manifest.json` / `decoder-manifest.json` in that parent directory.
- New weights: `models/h3-pdd-full-svdq-r32` and
  `models/h3-decoder-full-svdq-r32`.
- Worker logs: `artifacts/full-svdquant/calibrate-{dit,decoder}-{0..7}.log`.
- Denoiser worker PIDs in GPU order: 3108570, 3099779, 3099780, 3099781,
  3099782, 3099783, 3099784, 3099785 are historical. Finished layers were retained
  and unfinished work redistributed; final PIDs were 3198068–3198075, with
  `calibrate-dit-balanced-N.log` logs. Exact assignments are recorded in
  `artifacts/full-svdquant/balanced-workers.json`.
- Decoder worker PIDs in GPU order: 3153048–3153055; worker 4/PID 3153052
  and workers 0/3/5 failed on the old scaling path. Resumed workers 0/3/4/5
  are PIDs 3188986/3188987/3188988/3188989, with `-resume1.log` suffixes.
  PIDs are historical identifiers; check process identity before
  sending any signal.
- Baseline weights: `models/h3-svdq-fp4-r32` plus native FP6
  `models/h3-w6a6-pdd-r0` for blocks 1 and 31–37.
- BF16 PDD references: `artifacts/pdd-v2-benchmark/bf16-reference/sample-{3,4}.pt`;
  decoded references: `artifacts/pdd-v2-benchmark/bf16-{3,4}-preview/decoded.pt`.
- Full comparison: `examples/h3/run_svdquant_comparison.sh`;
  decoder isolation: `benchmark_svdquant_decoder.py`;
  quality metrics: `compare_outputs.py`; aggregation: `summarize_svdquant.py`.
- Completed serial runner: `artifacts/full-svdquant/finalize.py`, progress in
  `finalize.log` and `runner-stage.json`. It waits for complete calibration and
  idle GPUs, assembles manifests, runs baseline/candidate serially, then decoder
  isolation and held-out decode/quality checks. It completed normally; no
  calibration or benchmark jobs remain. Its output directories must not be
  overwritten. Frame review and separate audio sanity/ASR checks followed.
- Full decoder integration evidence: `decoder-integration.json` and
  `decoder-integration-pixels.pt` under `artifacts/full-svdquant`.
- Final calibration coverage/statistics: `calibration-summary.json` in that
  directory. All layers used 39 smoothing candidates; refinement stopped within
  43 iterations for the denoiser and 41 for the decoder. Maximum recorded
  native-packing error was 0.00718 / 0.00321, respectively.

Calibration uses three designated prompts and 256 sampled rows per call,
covering all eight steps; decoder capture uses eight tile invocations per
prompt. This is the full published search/refinement algorithm adapted to H3,
not identical coverage to the original FLUX calibration dataset or proof of
generalized perceptual quality. Checkpoint manifests record the actual data.

## Completion criteria

The work is complete only when both full calibrations have validated outputs,
paired timing and quality results are recorded, the recommended runtime is
identified with explicit limitations, and the code/results are reviewable in
the fork. A failed experiment is still reportable evidence, but is not a
successful speed/quality claim. Keep incomplete or conditional items visible.
