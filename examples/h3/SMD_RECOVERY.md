# SMD8 serving isolation and native50-supervised recovery

Experiment started 2026-12-13. Transport isolation, six native50 targets,
forward/export parity and the 32-update recovery pilot are complete.
Video/latency and reference acceptance are running. No checkpoint has been
promoted. This does not claim to reproduce Nunchux's undisclosed H3 training.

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

## Acceptance

Ten native operator checks pass: four projection families, fused SwiGLU,
INT8/lossless packets, native QK/RoPE and smoothed/unsmoothed VC. All tested
forwards match the runtime exactly; factor updates match packed execution and
the declared surrogate gradients are finite/nonzero. Twenty-three CPU trajectory,
schedule, identity and arithmetic checks pass; one CUDA-only test is skipped
in that CPU suite. The full eight-step zero-update rollout (violin, seed 1003) matches actual INT8 SP7 video and
audio latents bit-for-bit. Export preserves every packed tensor and the
scales/rank across all 200 projections exactly.

Native-kernel forward/export and finite-gradient checks precede training.
The full zero-update rollout must match SP7 within a recorded strict numeric
tolerance; otherwise fix or explicitly isolate the mismatch before training.

Validation loss alone cannot establish motion improvement. Render the original
four review prompts at both seed sets; compare native50, native BF16 SMD8,
unchanged FP4 SMD8 and the recovery candidate. Benchmark full-clip latency
with the same SP7 preset and opening/closing controls. A regression or null
result remains reportable; do not promote it.

Review the full motion at normal and reduced playback speed, then inspect
adjacent frames at the moving hands: duplicate contours, limb/object
continuity, face stability, instrument/watch geometry and prompt adherence.
Different trajectories can change camera framing and motion phase, so compare
matched actions as well as matched timestamps. Record speech diagnostics and
their confidence separately from visual observations. Any conclusion from
sampled frames is limited to those frames; automated speech/lip-sync metrics
are not a claim of listening acceptance.

Both reference routes remain separate: dedicated native Ref2VA SMD8 and the
FL2VA-derived VDN DMD8 Ref2VA-like route. A T2VA recovery export must continue
rejecting reference payloads. Retaining those routes is not a claim that the
T2VA FP4 weights or its approximately 11-second latency support references.

The acceptance phase also decodes all six native50 endpoints into a separate
teacher-data gallery, with training/validation labels, prompts and seeds.
Inspect these pseudolabels as well as the held-out outputs; teacher generation
is not a guarantee that every hand, detail or spoken word is correct.

Artifacts: `/mnt/nvme0/h3-svdquant-20261211/artifacts/smd-qat`.
