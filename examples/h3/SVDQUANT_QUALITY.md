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
