# SMD8 serving isolation and native50-supervised recovery

Experiment completed 2026-12-14. Transport isolation, six native50 targets,
forward/export parity, the 32-update recovery pilot and serving/reference
checks are complete. The pilot preserves approximately 11.2-second serving
latency but establishes no general quality improvement. No checkpoint has
been promoted. This does not claim to reproduce Nunchux's undisclosed H3 training.

## Research boundary

[SVDQuant](https://hanlab.mit.edu/projects/svdquant) is post-training
quantization: smoothing and a high-precision low-rank branch make W4A4
inference viable; Nunchaku fuses that branch with the quantized computation.
The RTX 5090 already runs our native FP4 kernels. Hardware support is not
the missing component.

[FourTune](https://arxiv.org/html/2607.05711) is a separate training method:
a frozen numerical stabilizer, trainable adapters, and quantized backward
computation. The older H3 8-to-4 pilot changed the residual quantization to
square blocks and used dense BF16 attention. It is not an adequate test of
quality recovery for the selected eight-step FP4/VC serving path.

The [Nunchux MI355X post](https://www.nunchux.ai/blog/video-generation-on-amd-mi355x)
explicitly combines post-training, model optimization and hardware-specific
inference engineering, and discloses a custom MXFP6 kernel. It does not specify
the optimized H3 step count, training objective or precision allocation. Our
working hypothesis is to train the eight-step student under its deployed
quantization and retain the fused serving layout; this is an experiment
motivated by those disclosures, not an identification of their private recipe.
Their 1.33-second figure excludes final MP4 encoding. Our reported transport
latencies include MP4 completion; decoded-AV timings are also saved in the
machine-readable results for a closer timing-boundary comparison.

## Matched transport control

`run_smd_transport_phase.sh` holds the SMD checkpoint, exact AdaLN, native
residual/QK arithmetic, all-eight-step VC, head chunks, SP7 placement, fused
MLP, FP4 decoder, NVENC and audio pipeline fixed. Only QKV and return packet
precision changes. Primary INT8 opening/closing controls bracket lossless
primary and secondary seeds; the previous exact secondary INT8 control is
also retained. `audit_smd_transport.py` checks all non-packet configuration,
repeatable latents, raw media, encoded streams and previous INT8 outputs.

Completed controls: 48 requests, 32 warm requests, exact within-arm latent,
raw-media and encoded-stream repeats. Both fresh INT8 controls exactly match
the previous SMD serving latents. All non-packet configuration fields match.

| Arm | Warm complete MP4 | Denoising |
| --- | ---: | ---: |
| INT8 opening, primary seeds | 11.380 s | 9.731 s |
| Lossless, primary seeds | 15.682 s | 14.027 s |
| Lossless, secondary seeds | 15.669 s | 14.051 s |
| INT8 closing, primary seeds | 11.210 s | 9.586 s |

Crucially, lossless SP7 reproduces the previous lossless FP4 capacity control's
video **and audio latents exactly for all four primary scenes**. For those
cases, packet quantization accounts for the additional numerical change from
capacity execution to serving. This does not prove every packet-induced
change is perceptually worse or that lossless FP4 reaches native50 quality.
The inspected lossless violin clip still has moving-hand blur; pose/timing also
change, so a single aligned frame cannot establish a general quality ranking.

## Recovery implementation

- Six new prompts: four training scenes (piano, pottery, reading/speech,
  drums), two validation scenes (chopping, waving/speech). The existing face,
  guitar, violin and watch review prompts are excluded from training.
- The native modular BF16 base performs 50 evaluations with seed 5100+index.
  Capture every pre-step latent and the final state. Verify that unpacked
  initial video/audio states equal the explicitly generated input noise.
- Independently interpolate the native Euler trajectory on the **exact**
  released SMD8 video/audio sigma grids. Supervise each eight-step interval's
  average velocity. This is offline trajectory matching, not on-policy
  teacher continuations, DMD, or full-rollout differentiation.
  The loss uses video/audio latents, with equal modality weighting. It does
  not include a decoded-video perceptual loss, hand/face-specific loss, or
  audio-sync loss. The endpoint MP4s are inspection artifacts, not training
  inputs; the saved teacher trajectories are the supervision.
- Keep packed FP4 residual weights, microscaling, channel scaling and
  smoothing fixed. Fine-tune the existing rank-32 factors. FP32 optimizer
  parameters round to the same BF16 packed factors used in inference. No
  extra inference branch, increased rank or increased evaluation count.
  This updates the existing SVD factors; FourTune instead preserves a frozen
  stabilizer and adds a trainable branch. Our choice preserves the current
  serving rank/cost and is a separate adaptation experiment. A negative result
  would not invalidate FourTune's architecture or a larger training study.
- Training forwards use native calibrated W4A4 GEMMs, native fused SwiGLU,
  native QK/RoPE rounding, VC and actual packet pack/unpack. Capacity placement
  emulates seven token shards and four-head chunks. Physical PCIe transfers
  are replaced by local packet round trips; compare the full eight-step
  zero-update rollout with SP7 before permitting training.
- Backward is explicitly a surrogate: BF16 reconstructed residual weights,
  FP32 factor gradients, dense BF16 attention gradients, and identity packet
  STE. This is **not** FourTune W4A4G4. Recompute early-step grouping from the
  corresponding step-zero forward, rather than reusing another prompt's cache.
- Two absolute-rate pilots were interrupted and retained: 2e-4 produced a
  sharp loss jump, and 1e-5 increased independent validation from 0.05814 to
  0.37905 after one update. The scale diagnostic explains why raw-coordinate
  AdamW was unsuitable: one MLP down factor has RMS 0.000416 while its up
  factor has RMS 13.32. A 1e-5 update changed that down factor by 2.4%.
- The corrected 32-update pilot uses **initial-factor-RMS coordinates**.
  Multiply each factor gradient by its initial RMS, clip in those coordinates,
  and use AdamW with effective parameter LR `2e-4 * initial_rms`. This is the
  normalized-coordinate update mapped back to the original factors; the native
  forward, fixed rank, and packed export remain unchanged. Record every group's
  scale and effective rate. Video/audio normalized velocity losses remain
  equally weighted. The four clips provide 32 interval examples: all eight
  steps per clip, visited once in shuffled order. Validation at 0/1/4/8/16/32
  evaluates steps 0, 2, 4, 6 and 7 on each of the two validation scenes; export
  each validated checkpoint. Final served review clips execute all eight steps.
- Repack factors only when parameter versions change. Updated-weight native
  checks and the full eight-step parity/export gate pass after this optimization.
  Backward CUDA reductions are not forced to be bitwise deterministic;
  inference repeatability is audited separately for each exported checkpoint.


## Completed training outcome

| Update | Validation velocity objective |
| --- | ---: |
| 0 (unchanged) | 0.05814 |
| 1 | 0.05910 |
| 4 | 0.06227 |
| 8 | 0.06503 |
| 16 | 0.06554 |
| 32 | 0.06038 |

All 32 distinct scene/step examples completed with finite gradients. None of
these checkpoints beats the unchanged validation control. Update 1 is the
best trained export by this objective. Both update 1 and the final update 32
are rendered and benchmarked, because trajectory loss does not establish a
perceptual quality ranking. The original checkpoint remains unchanged.
Update 1 has seen only the drums scene's interval 2; update 32 has seen all
32 scene/interval pairs. Eight steps refers to the deployed sampling schedule,
not the number of optimizer updates. This is a feasibility pilot, not a
large-data distillation run.

All sixteen trained review clips have been visually sampled at 1 fps, with
adjacent full-resolution violin frames near 2 seconds and full-resolution
watch frames at 4–5 seconds. Neither checkpoint establishes a general repair
of the fast-hand artifacts. Both retain diffuse or trailing violin/guitar
fingers. Faces remain spatially stable at the sampled times, while expression,
camera framing and motion phase change. Update 32 makes the primary watch
dial more legible, although some glyphs and hands remain misshapen; the
secondary seed still has malformed dial markings. This is a mixed result,
not an overall quality win. Sampling is not exhaustive or blinded scoring,
and no listening acceptance is claimed.

The serving comparison completed 84 requests (56 warm requests), with the
first request for each prompt excluded from the warm median. Checkpoint
loading and initial warmup are excluded; text encoding through final MP4
completion is included. Every GPU was observed at Gen4 ×16 under load in
both benchmark phases.

| Arm | Warm complete MP4 | Denoising |
| --- | ---: | ---: |
| Unchanged opening control | 11.478 s | 9.693 s |
| Update 1, primary seeds | 11.379 s | 9.748 s |
| Update 1, secondary seeds | 11.329 s | 9.673 s |
| Unchanged intermediate control | 11.268 s | 9.647 s |
| Update 32, primary seeds | 11.219 s | 9.581 s |
| Update 32, secondary seeds | 11.212 s | 9.574 s |
| Unchanged final control | 11.253 s | 9.621 s |

These measurements support preserved inference cost, not a training-derived
kernel speedup. The early-to-late control variation is larger than the final
checkpoint's difference from its adjacent control.

All 26 new media files (16 trained reviews, four reference checks and six
teacher endpoints) have 124 uniform-timestamp frames at 1344×768/24 fps and
finite stereo audio. The 20 trained/reference outputs have zero flagged
full-scale samples. Two teacher MP4s have decoded peaks above full scale:
drums 1.0532 and waving 1.1660; these are sample-level diagnostics, not a
claim of audible clipping.

Whisper-small, without the expected text supplied, transcribes all four
trained watch clips as “Look what I found.” The primary face control's
“blue paper bag” becomes “blue paper rabbit” at update 1 and “blue paper
prabic” at update 32. The secondary face control already had an incorrect
final word; its trained outputs transcribe as “having” and “public.” The
reading teacher transcribes as requested, while the waving teacher's
transcription contains an unexpected phrase before “I will see you tomorrow.” These ASR
flags strengthen the no-promotion decision but are not listening judgments.

SyncNet completed ten speech-clip measurements. The four trained face clips
have estimated offsets from -40 to +40 ms and confidence scores 4.58–6.23.
Watch tracks are shorter and have lower confidence (0.21–1.71), with estimates
from -600 to 0 ms; those estimates are not reliable evidence of a sync failure
or success. The reading teacher is also low confidence (1.70). There is no
universal acceptance threshold, and these diagnostics do not replace listening.

## Acceptance

Ten native operator checks pass: four projection families, fused SwiGLU,
INT8/lossless packets, native QK/RoPE and smoothed/unsmoothed VC. All tested
forwards match the runtime exactly; factor updates match packed execution and
the declared surrogate gradients are finite/nonzero. Twenty-three CPU trajectory,
schedule, identity and arithmetic checks pass; one CUDA-only test is skipped
in that CPU suite. The full eight-step zero-update rollout (violin, seed 1003) matches actual INT8 SP7 video and
audio latents bit-for-bit. Export preserves every packed tensor and the
scales/rank across all 200 projections exactly.

Native-kernel forward/export, finite-gradient and full zero-update rollout
checks passed before the completed pilot. All seven serving arms repeat
exactly in latents, raw video/audio and decoded encoded streams. Fresh
unchanged controls reproduce the prior INT8 latents exactly. Both trained
exports preserve the frozen packed residual tensors, scales and rank across
all 200 projections.

Validation loss alone cannot establish motion improvement. Both exports are
compared on the original four review prompts at both seed sets against
native50, native BF16 SMD8 and unchanged FP4 SMD8, including the lossless
packet control. Fresh unchanged SMD benchmarks bracket the trained exports;
the earlier PDD study remains available separately. Neither trained export
is promoted.

Review the full motion at normal and reduced playback speed, then inspect
adjacent frames at the moving hands: duplicate contours, limb/object
continuity, face stability, instrument/watch geometry and prompt adherence.
Different trajectories can change camera framing and motion phase, so compare
matched actions as well as matched timestamps. Record speech diagnostics and
their confidence separately from visual observations. Any conclusion from
sampled frames is limited to those frames; automated speech/lip-sync metrics
are not a claim of listening acceptance.

Both reference routes remain separate: dedicated native Ref2VA SMD8 and the
FL2VA-derived VDN DMD8 Ref2VA-like route. All four fresh one-/two-image checks
reproduce their previous video/audio latents exactly and complete decoding.
The T2VA recovery path retains its reference-payload rejection. Retaining
these separate capacity routes is not a claim that the T2VA FP4 weights or
their approximately 11-second latency support references.

The acceptance phase also decoded all six native50 endpoints into a separate
teacher-data gallery, with training/validation labels, prompts and seeds.
Inspect these pseudolabels as well as the held-out outputs; teacher generation
is not a guarantee that every hand, detail or spoken word is correct.
The six endpoint videos were inspected after the pilot, not manually curated
before training. The reading teacher lowers the camera and loses much of the
face at 3–5 seconds despite the prompt; drumstick/hand motion still blurs.
The validation-only chopping clip has repeated, overlapping slice patterns
around the knife that make physical continuity ambiguous. These label-quality
limits further weaken any interpretation of the tiny validation set as a
perceptual quality metric. The recorded selection is retained without
post-hoc relabeling or choosing a different validation subset.

## Review and decision

The local [52-clip comparison](http://127.0.0.1:8766/smd-recovery-final/)
contains eight matched cases with six variants each, plus four reference
checks. The separate [six-clip teacher gallery](http://127.0.0.1:8766/smd-recovery-teachers/)
shows the generated labels with prompts, seeds and training/validation split.
All 108 comparison assets and 14 teacher-gallery assets return HTTP 200;
comparison asset bytes and all video manifest hashes match the saved files.
Browser interaction was not tested. The older transport-only gallery remains
at its original URL to avoid reusing cached media filenames.

The study is complete; the broader Nunchux quality gap remains unresolved.
The unchanged checkpoint wins the declared validation objective, sampled
motion quality has no general improvement, and speech diagnostics flag
possible regressions. Keep the existing serving presets. A further training
study needs a larger, curated teacher set and should test whether teacher
continuations from student-generated states address rollout drift. Neither
more data nor that objective is established here as a guaranteed repair.

Artifacts: `/mnt/nvme0/h3-svdquant-20261211/artifacts/smd-qat`.
