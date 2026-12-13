# H3 denoiser quality at fixed FP4 inference cost

Work in progress on `codex/h3-svdquant-quality`, based on `81173f2`.
Artifacts: `/mnt/nvme0/h3-svdquant-20261211/artifacts/svdquant-quality`.
No new quality claim or replacement checkpoint has been accepted yet.

The user prefers all-eight VC to Sol6/VC2 in the previous review. The
dense-BF16-attention review clip still has an FP4 denoiser and decoder. The
separate full-BF16-denoiser control is needed to isolate weight/activation
quantization; all T2VA controls retain the same eight-step PDD model.

## Experiments

1. Refresh both the selected hybrid and all-eight VC baseline. The prior
   complete-MP4 boundary is approximately 9.2 s and 11.1–11.3 s respectively,
   at 1344×768, 124 frames and stereo on SP7 plus one auxiliary 5090.
1. Use the native inference activation quantizer inside the pinned offline
   DeepCompressor smoothing/low-rank search. The previous simulator rounds
   the FP8 scale before assigning FP4 codes; inference assigns codes using
   the unrounded scale. The new adapter quantizes with the actual native
   kernel and unpacks its values for calibration. It adds no inference work.
1. Refit the existing rank-32 up factors to the native output residual.
   Residual FP4 codes/scales, smoothing and down factors stay fixed. Two
   calibration prompts fit a regularized linear correction; the third selects
   the ridge/blend or retains the original. Selection requires at least 0.5%
   lower mean normalized layer error and no calibration-validation call more
   than 10% worse. These are pilot safeguards, not a perceptual-quality gate.
1. Evaluate full held-out trajectories, video and audio. Neither original
   held-out prompt nor the four broader review prompts enters fitting or
   selection. Compare denoisers with dense attention and identical decoders,
   then measure practical hybrid/VC quality and whole-clip latency separately.
1. Bracket a promising candidate with matched latency controls, check repeats,
   preserve reference guards, and publish review clips and all failed arms.

Native SwiGLU, return fusion, peer packet format, export pipeline, decoder,
rank and step count remain fixed during practical latency comparisons. Any
new calibration must work with the native SwiGLU runtime row permutation.
`H3_SVDQ_DIT` selects an explicit overlay; the current default remains the
previous accepted checkpoint until held-out quality and latency justify a change.

Dedicated Ref2VA retains its released 50-step INT8 convrot checkpoint. VDN
retains its separate BF16 eight-evaluation DMD model. A PDD T2VA overlay must
not be applied to either. Their optimized FP4 serving remains separate work;
preserving these routes does not relabel them as the fast T2VA benchmark.

## Results so far

Fresh control medians are 9.220 s through MP4 for Sol6/VC2 and 11.099 s for
all-eight VC. Both have exact repeated video/audio trajectories. Six requests
per arm cover the original two prompts, with four warm requests after dropping
the first request per prompt.

Seven native-arithmetic/refit tests pass. An initial Triton FP8 masked-load
literal type error was fixed; the failed log is retained. A later additional
joint channel-scale refit test also passes. Native SwiGLU matches unfused
activation, low-rank state, quantization scales and projected output exactly
with the refitted weights on 73/5393 rows in blocks 0/36.

Four native-activation smoothing pilots cover block 0 QKV/FC2, block 36 FC1
and block 49 attention output. Simulator/runtime disagreement falls to roughly
0.3%, but actual projection errors are nearly unchanged (and the final output
projection is mixed). Matching the simulator is useful numerical plumbing;
it did not establish a quality gain. A full 200-layer smoothing rerun is
therefore deferred in favor of directly fitting native output errors.

The up-factor refit completes all 200 projections. Calibration-validation
normalized error ratios range from 0.588 to 0.989, with median 0.870. All
layers select a correction. Prompt 2 is validation for this new fit, but was
part of the original checkpoint's calibration set; it is not held-out video
evidence. Full video evaluation uses the separate review prompts.

A second candidate jointly fits each existing FP4 output-channel multiplier
and the rank-32 up-factor update. The weighted least-squares system eliminates
the shared rank features analytically, then evaluates rounded packed candidates
through the native kernel. Multipliers are limited to ±9% before BF16 rounding
to remain within a 10% stored-scale change. No bias, rank or inference stage is
added. FP4 codes/microscales, smoothing and down factors remain fixed.

The calibration selector chooses the joint candidate on all 200 layers. Its
`native-best` directory name means best on that calibration objective only;
the review UI calls it "Correction + scale refit". It is not an accepted
perceptual-quality winner.

The joint candidate's calibration-validation NMSE ratio has median 0.863,
range 0.545–0.987. Its largest stored channel-scale change is 8.984375%.

## Six-scene result and checkpoint decision

The broader controls do not support replacing the original checkpoint. The
up-only correction improves video PSNR to BF16 on three of six cases; the
joint correction/scale fit improves two. Neither consistently improves video
and audio similarity together. Keep `h3-pdd-full-svdq-r32` as the default;
both refits remain explicit review/experimental overlays.

| Held-out case         | Original FP4 PSNR | Correction refit | Correction + scale |
| --------------------- | ----------------: | ---------------: | -----------------: |
| Violin                |            13.381 |           13.750 |             14.476 |
| Pocket-watch dialogue |            13.370 |           13.605 |             12.941 |
| Fast footwork         |            14.635 |           14.894 |             14.214 |
| Explicit speech       |            17.583 |           15.745 |             19.370 |
| Guitar                |            15.223 |           12.872 |             13.299 |
| Ball impacts          |            16.954 |           16.582 |             15.089 |

These are six fixed prompt/seed pairs, not a population-quality estimate.
Framing, wardrobe and motion changes contribute to the pixel distances. For
example, sampled guitar frames show a changed camera/instrument angle in the
correction refit. Lower PSNR does not by itself prove worse perceptual quality.
It does prevent claiming dependable BF16 reconstruction from these results.

A concrete detail regression appears at 5.0 s in the correction-only
pocket-watch clip: the dial shows two adjacent sixes where the matched BF16
and original-FP4 controls show five and six. Its whole-clip PSNR nevertheless
improves. This is one inspected frame, not a statistical defect rate, but it
illustrates why the numeric gain is insufficient for promotion. The joint
candidate's dial differs again; no candidate receives a blanket detail-quality
pass. The gallery includes the originals and a matched-frame/zoom control.

Unprompted Whisper recovers the expected pocket-watch line in BF16 and both
refits. On the broader speech prompt, **all four denoiser versions, including
BF16, fail to recover the final word of "Please bring me the blue paper bag"**;
the transcript ends in "prabic" or "paperprabic". This failure is not specific
to FP4. None of these checks substitutes for listening. Joint-refit dialogue
SyncNet reports minus one frame with confidence 3.08, also too limited to claim
general lip-sync quality.

The broader speech estimates are minus one frame for all four controls, with
confidence 6.41 / 5.57 / 5.27 / 5.92 for BF16 / original FP4 / correction /
joint respectively. These diagnostic scores are not perceptual rankings.

This experiment fits individual native projection errors on teacher inputs.
It does not optimize the full eight-step trajectory or attention/SwiGLU block
outputs. Those nonlinear interactions and student-input drift are plausible
reasons why lower local error did not transfer consistently; they are not
measured causal attributions. A future calibration experiment should test
whole-block/trajectory reconstruction on broader calibration prompts before
using a fresh, untouched acceptance set. Increasing rank or adding BF16 layers
would require a separate latency tradeoff and is not selected here.

## Initial held-out results

Matched dense attention, full-precision transfers and the FP16 decoder isolate
the denoiser. Both cases use the original eight-step PDD grid and seeds.

| Case     | Denoiser         | Video PSNR |  SSIM | Video latent relative RMSE | Audio relative RMSE |
| -------- | ---------------- | ---------: | ----: | -------------------------: | ------------------: |
| Violin   | Original FP4     |     13.381 | 0.523 |                      0.748 |               0.920 |
| Violin   | Correction refit |     13.750 | 0.529 |                      0.734 |               0.852 |
| Dialogue | Original FP4     |     13.370 | 0.555 |                      0.657 |               0.799 |
| Dialogue | Correction refit |     13.605 | 0.587 |                      0.651 |               1.056 |

These measure similarity to the BF16 denoiser, not subjective quality. The
up-factor refit modestly improves video distance in both cases, while dialogue
waveform distance increases. Unprompted ASR recovers "Look what I found" from
both original and refitted dialogue. SyncNet estimates the same minus-one-frame
offset (40 ms at 25 fps); its low confidence limits interpretation. Sampled
frames retain coherent actions but composition/appearance still differ from
BF16. Both refits also receive four separate motion/speech controls.

The clean up-factor full-VC run takes 11.063 s through MP4 versus 11.099 s for
the matched original checkpoint. This small difference is not a speed claim.

## Retained failed scheduling attempt

Pausing a queue parent did not stop an already-launched hybrid benchmark child.
The first parallel quality attempt then collided with it and exhausted GPU
memory before producing review latents. Those failed quality directories and
the completed-but-contended hybrid timing are retained with `-failed-overlap`
suffixes. No results from that timing arm are accepted. Completed earlier
up-only quality controls were unaffected. The all-VC run started after the
failed actors exited and completed alone. Replacement quality work uses an
exclusive GPU-phase lock; the timing controller is released only after both
candidates finish their broader checks.

## Reproduction and review

Use the existing server environment and pinned dependencies from
[full SVDQuant calibration](FULL_SVDQUANT.md). The new calibration backend is
optional: `calibrate_svdquant.py --activation-backend native`. The four pilots
remain separate from complete inference checkpoints.

For each complete refit, run `refit_svdquant.py` with the original calibrated
source directory, BF16 checkpoint, PDD adapter and `calibration/dit` captures.
Assign one visible GPU per worker with matching `--worker`/`--workers` values.
The up-only recipe omits `--channel-gain`; the joint recipe includes it.
After all workers finish, repeat the same command with `--assemble`. Every
layer records source/capture hashes and validation choices. Never use the
held-out review captures for this fit.

`select_svdquant_refit.py --candidates <up-refit> <joint-refit> --output <new>`
performs only calibration-prompt-2 selection and verifies identities and
packed weight hashes. It does not read review images or held-out scores.

The default serving preset remains unchanged. To explicitly review a refit:

```bash
root=/mnt/nvme0/h3-svdquant-20261211
cd "$root/nunchaku"
H3_SVDQ_DIT="$root/models/h3-pdd-native-refit-r32" H3_ATTENTION=vc \
  bash examples/h3/run_nunchux_fast.sh "$root/artifacts/new-refit-review"
```

Use `h3-pdd-native-best-r32` for the joint calibration-selected candidate,
and `H3_ATTENTION=sol-vc` for the original hybrid attention schedule.
`run_quality_ablation.sh` supports explicit devices, prompt indices,
conditioning, precision and decoder lists for untimed matched controls.

The final `audit_svdquant_quality.py` checks all model hashes, ranks, workload
settings and repeated latent/raw/encoded media. `build_svdquant_review.py`
assembles the original clips, reference inputs, matched moments and numeric
results. Dedicated Ref2VA and VDN clips are the prior acceptance renders,
clearly labeled as such. Their source files are unchanged; fresh route/geometry
guards match the previous dedicated checkpoint header and VDN route hashes.
