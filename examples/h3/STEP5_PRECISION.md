# Why a tiny change grows at SMD8 step five

**FP4 and VC each amplify the same small edit.** With lossless peer
transfers, mean video velocity sensitivity was 1.125% in BF16, 6.592%
with VC alone, 6.715% with FP4 alone and 8.090% together. Both effects
occurred on every scene. The combined response was 7.19 times the
BF16 response. Neither precision switch by itself recovered BF16
sensitivity.

Keep the existing eight-step FP4+VC preset and both reference modes.
These measurements explain a problem with training on tiny differences.
They do not establish how much each component contributes to blurry
fingers, ghosting or audible changes.

## One matched input pair per scene

All cells below are relative changes in percent. The first three
numeric columns refer to predicted video velocity. The final column
measures the response of the audio prediction to a video-only edit.

| QKV and output | MLP | Attention | Ukulele 6108 | Marbles 6109 | Button 6110 | Mean video | Mean audio |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | BF16 | BF16 | 1.181 | 1.141 | 1.053 | **1.125** | 1.103 |
| BF16 | BF16 | VC | 7.574 | 6.424 | 5.776 | **6.592** | 9.740 |
| FP4 | FP4 | BF16 | 7.473 | 6.513 | 6.159 | **6.715** | 7.839 |
| FP4 | FP4 | VC | 9.044 | 7.836 | 7.389 | **8.090** | 10.281 |
| FP4 | BF16 | VC | 8.668 | 8.019 | 6.873 | 7.853 | 12.880 |
| BF16 | FP4 | VC | 8.351 | 7.623 | 6.746 | 7.573 | 9.910 |

Relative to BF16, FP4 added 5.590 percentage points with BF16 attention
and 1.498 points with VC. VC added 5.467 points with BF16 projections
and 1.375 with FP4. The effects overlap. Assigning independent shares
of the observed response to the two components would be misleading.

## Where the responses separate

The original step-five video input changed by 3.06–5.63 × 10⁻⁹ in
relative L2. By the first block input all six configurations had
the same mean difference of 0.000353%. By block two every configuration
had at least one altered channel in **all 37,770 real tokens** for each
scene. The size of the change distinguishes these runs.

| Mean hidden relative L2, % | BF16 | VC only | FP4 only | FP4 and VC |
| --- | ---: | ---: | ---: | ---: |
| Block 1 after attention residual | 0.013 | 0.018 | 0.022 | 0.034 |
| Block 1 exit | 0.053 | 0.052 | 0.165 | 0.259 |
| Block 2 attention before output projection | 0.232 | 1.602 | 0.317 | 2.541 |
| Block 2 exit | 0.168 | 0.309 | 1.328 | 1.948 |
| Block 30 exit | 1.499 | 12.133 | 18.219 | 23.937 |
| Block 40 exit | 8.966 | 59.963 | 63.987 | 73.964 |
| Block 50 exit | 3.674 | 24.345 | 23.751 | 30.665 |

With FP4 attention projections and VC held fixed, using BF16 for all
MLPs reduced block-one sensitivity from 0.259% to 0.038%. By the
video prediction the reduction was only 0.236 percentage points,
and the marble seed got worse. With BF16 linear layers, VC separated
strongly from BF16 attention by the second attention output. At that
point the inputs to the second attention already differ, so the
second block alone cannot be assigned the full difference.

## Training decision

All 18 clean replays matched exactly in both streams. The three
FP4+VC pairs also reproduced the [prior lossless transport trace](results/rollout-loss-layers.json)
at all 51 shared boundaries. The response is reproducible for the
same inputs. It is large relative to the size of this intervention.

Avoid fitting this correction with tiny finite differences on the
quantized rollout. A practical follow-up is to estimate a direction
using differentiable higher-precision arithmetic, then test both
signs at several sizes on the deployed FP4+VC path. Require consistent
improvement over zero on unseen motion examples and recheck the known
pinch and trail failures before spending time on another fit.
This experiment used one direction and scale per scene. It does not
measure gradients in general, or show that a surrogate will transfer.

## How to read the measurements

The three scenes were used for checkpoint selection in the
[rollout experiment](ROLLOUT_LOSS.md). These are paired sensitivity
tests on those examples. Each percentage is the L2 norm of the change
divided by the norm of the unedited tensor **for the same configuration**.
The average gives equal weight to each seed. The output is a velocity
prediction for one denoising evaluation. The hidden states inside a
block are different tensors, so their percentages do not add up to the
change in velocity.

- Start from the unmodified FP4+VC8 trajectory at 1344×768, 124 frames.
  Reproduce the saved step-four transition exactly. Add 0.0001 times
  update two's correction to the step-four video velocity and redo
  that transition once. Hold the resulting pair of step-five inputs
  fixed across all configurations, including the BF16 controls. Audio,
  refined text, tags, the SMD noise schedule and time conditioning
  are fixed. The probe applies no further correction.
- Use the same seven RTX 5090s, token shards, four-head chunks,
  event ordering and lossless BF16 transfers in both directions.
  The IPC schedule is named `int8_ipc_events`. The packet precision
  overrides select the BF16 copy kernels. The eighth card normally
  handles auxiliary work and is idle here.
- Change the QKV and attention output projections together, and the
  two SwiGLU projections together. BF16 loads the four original
  matrices per block from the released fused SMD export, streaming
  them from CPU memory. FP4 uses the calibrated rank-32 path, including
  its fused MLP. This test includes weight, activation and kernel
  differences within each family. It cannot separate them.
- In attention, switch between the deployed VC kernel and PyTorch
  FlashAttention forced to BF16. Both see the same head grouping.
  Step five does not use VC's early-step permutation. All arms use
  the same exact AdaLN, residual arithmetic and QK normalization.
- Record the unpadded input, every block exit and five internal points
  in each of the first two blocks. Sum squared norms over all ranks.
  Count a token if any channel changes. For every pair, run the clean
  input again with the trace hooks removed and require identical video
  and audio predictions.

## Reproduce

[Raw measurements](results/step5-precision.json) include hashes of the
inputs, outputs, original trace files and checkpoint. The audit runs
on a CPU with the Python standard library from the repository root.

```bash
python3 examples/h3/audit_step5_precision.py
```

The GPU probe needs the previous rollout selection, prefix tensors,
conditioning and layer measurements, plus the original SMD export and
the calibrated weights. The script refuses to replace a completed
measurement. Use a fresh experiment root with those inputs linked
for a rerun. The extra full calls are for warm-up and restoration
checks. Their timing is excluded.

```bash
export H3_RUN_ROOT=/mnt/nvme0/h3-svdquant-20261211
cd "$H3_RUN_ROOT/nunchaku"
bash examples/h3/run_step5_precision.sh
python3 examples/h3/audit_step5_precision.py "$H3_RUN_ROOT/artifacts/step5-precision/precision.json" \
  --prior "$H3_RUN_ROOT/artifacts/rollout-loss/layers.json"
```

No new checkpoint, decoder change, clip timing or reference benchmark
is part of this diagnostic. The [prior reference audit](results/rollout-loss-references.json)
covers the two unchanged reference routes.

The [follow-up training experiment](STE_ROLLOUT.md) tested surrogate
gradients on the deployed FP4 and VC path and measured both corrections
through MP4 export.
