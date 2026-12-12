# DeltaQuant, FourTune and VC on RTX 5090

Independent research implementations for the calibrated eight-step H3 PDD model.
These are not released H3 implementations from the paper authors. The completed
comparison retains the calibrated eight-step FP4 path: DeltaQuant and VC did not
improve its measured latency, and the faster four-step student has visible
quality limitations. All clip measurements here are T2VA. The separate
[VDN/reference plan](VDN_REFERENCE_PLAN.md) requires both reference modes and an
eight-evaluation VDN comparison. See [the execution plan](PLAN.md) for live status
and [machine-readable results](DELTA_FOURTUNE_VC_RESULTS.json) for raw measurements.

## What is implemented

### DeltaQuant

`nunchaku/quantization/deltaquant.py` decomposes **video tokens only** into local
cube means and residuals. Cubes are 4x1x4 for the first quarter of evaluations,
then 4x2x8. Text and audio tokens retain their positions and original inputs.
The SVDQuant low-rank contribution is evaluated on original X and the bias is
added once. Partial cubes exclude padding from their means.

`deltaquant_kernels.py` supplies native GPU kernels for cube reduction, FP8
core quantization, subtraction/smoothing/FP4 packing, deterministic low-rank
activation packing, and output restoration. It does not allocate a full-sized
float delta or smoothed-input buffer. FP4 conversion uses SM120 PTX. Packed
activation bytes on live rows match the existing native Nunchaku quantizer in
the regression fixtures. Zero-scale padding deliberately stores zero codes;
upstream stores saturated codes with a zero scale, representing the same zero.

| Core option | Weight storage / arithmetic                               | Important distinction                                                                              |
| ----------- | --------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `bf16`      | Existing packed W4, A8; BF16 MMA after register expansion | Reference implementation; no dense weight tensor in the timed path                                 |
| `fp8`       | Existing packed W4, A8; FP8 MMA                           | W4 values/scales expand to E4M3 in registers with additional measured weight rounding              |
| `fp6`       | Separately packed W6A6 core GEMM                          | Native SM120 E2M3/group-32/E8M0; additional six-bit core weight storage and offline requantization |
| `fp4`       | Existing packed W4A4 core GEMM                            | Native quantization and MMA; shared core is also four-bit                                          |

The full-token residual GEMM stays FP4 in every option. BF16 activation
boundaries and the high-precision low-rank branch are intentional. The native
path is selected explicitly:

```python
candidate = DeltaQuantLinear(base, core_arithmetic="fp6", native_prepare=True)
y = candidate(
    x, video_start=video_start, geometry=(latent_t, patch_h, patch_w), step=step
)
```

The unfused reference remains available with `native_prepare=False`. The paper's
private fused core-accumulation GEMM is not reproduced: our core contribution
uses a separate GEMM and restoration kernel. Global cubes across sequence
shards are not implemented. Passing a local shard with the full geometry fails;
do not reinterpret shard-local means as equivalent global video cubes.

In the completed uncontended operator comparison (eight actual H3 QKV captures),
median times across cases were 13.29 ms for the calibrated FP4 baseline,
17.26 ms for native FP4 cores, 18.27 ms for native FP6 cores, and 24.47 ms for
native FP8 cores. Mean relative error against merged BF16 weights was respectively
6.07%, 6.08%, 5.26%, and 5.20%. These are operator diagnostics, not clip-quality
scores or denoising speedups. Native FP6 is the more efficient accuracy option
in this comparison; none outperforms the existing FP4 layer on latency.

### FourTune

`nunchaku/models/fourtune.py` provides frozen block-quantized residual weights,
frozen SVDQuant stabilizers and trainable LoRA. A shared scale per 16x16 weight
block allows the backward weights to be **exactly transposed**, without runtime
weight dequantization or requantization. Forward and input-gradient GEMMs use
the native FP4 engine. Incoming gradients use a device-side power-of-two scale.
LoRA parameter gradients and stabilizer gradients use higher precision.

Original merged BF16 weights can be supplied during conversion, avoiding a
second quantization of an already rounded FP4 residual. Scalar weight scales
are serialized alongside the parameters. This implementation is not the
paper's fully fused training runtime.

Two real H3 QKV layers completed 128 layerwise optimization steps each, with
improved error on a separate held-out prompt. That validates useful training;
it does not create a faster sampling schedule.

`train_fourtune.py` adds an actual full-resolution 8-to-4 **progressive
endpoint-distillation pilot**. It is deliberately labeled separately from the
FourTune paper's FLUX pi-Flow experiment. BF16 PDD supplies two-step endpoints
at all four coarse intervals. Prompts 0–2 train; prompt 3 is held out. All 200
projections receive adapters. Differentiable H3 blocks use dense Flash SDPA,
checkpointing and model parallelism across eight GPUs. Inference exports merge
the adapters into Nunchaku's fused low-rank branch.

All 32 optimizer updates finished with finite gradients and 35,200 native FP4
input-gradient calls. Mean held-out endpoint loss fell from 0.0658351 to
0.0646027 (1.87%); the final interval worsened slightly. This single evaluation
and three training prompts do not establish production video/audio quality.
The saved adapter factors are an inference/export snapshot, not an optimizer
resume state. A declared four-step checkpoint is required
before the runtime accepts that schedule. `derive_fourtune_control.py` removes
only trained adapters for an otherwise identical four-step control.
`validate_fourtune_export.py` checks all 200 exported layers against the saved
adapters and control, then compares fused and separate adapters on actual held-out
H3 inputs. The audit passed all 200 layers and 400 adapter tensors. Four fused
versus separate adapter comparisons had relative RMSE 0.000619–0.000731. This
catches export errors independently of training loss.

### VC attention

`build_vc_sm120.py` builds an isolated port using pinned SageAttention3 and
CUTLASS sources. It leaves the installed Sage3 extension unchanged. The port
implements ExpCast-FP4, integer-octave online rescaling, normalization by actual
quantized probability mass, and matching V-block-mean restoration.

The Python integration performs deterministic video-only grouping and preserves
text/audio positions. Smoothing runs in the first quarter of steps, with a
four-step permutation refresh interval. The `vc` backend uses the schedule;
`sol-vc` retains Sol's initial sparse steps and changes the final dense steps.
Preprocessing and grouping costs are included in measurements. Grouping and
some attention preprocessing are still eager; they must not be described as
the paper's fused preprocessing implementation.

The initial scalar conversion implementation took about 90 ms per captured
attention call. Successive implementations reduced that to about 20 ms, 13 ms
and finally 10.50 ms with native preprocessing. The final v4 build uses
`cvt.rn.satfinite.e2m1x2.f16x2` and exact register expansion for quantized
probability mass. Disassembly confirms E2M1 hardware conversion instructions;
all six attention tests pass.

Final uncontended operator results, eight H3 captures with seven heads (the
SP8 head partition), all keys/values and 257 accuracy-query rows:

| Path                           | Median of case medians (ms) | Mean relative RMSE against BF16 |
| ------------------------------ | --------------------------: | ------------------------------: |
| Dense INT8                     |                      10.328 |                         0.00663 |
| SageAttention3                 |                       8.485 |                         0.05804 |
| VC ExpCast, native preparation |                      10.497 |                         0.05451 |
| VC grouped, native preparation |                      11.788 |                         0.05022 |
| Existing Sol sparse attention  |                       4.225 |                         0.10717 |

Grouped timings include applying a cached permutation. Rebuilding the grouping
costs another approximately 7 ms on refresh and is reported separately in the
raw results. No VC speedup over dense INT8 is established on this workload.
Sol's higher operator error also means its timing is not a like-for-like dense
attention replacement. These errors do not measure final video quality.

## Completed clip comparison

Host `10.101.8.137`, eight RTX 5090s at unchanged 400 W limits; 1344x768,
124 frames, CFG 1, held-out prompts 3/4 and seeds 1003/1004. All runs were serial,
after training stopped. Each arm uses three requests per prompt after full
denoiser warmup; the first request per prompt is excluded from warm medians,
leaving four retained timings. The final two evaluations use dense INT8 and
earlier evaluations use Sol. Transport is packed INT8 with
`NCCL_P2P_LEVEL=SYS`, peer reads and one NCCL channel.

| Arm                                           | Evaluations | Layout | Warm denoising (s) | Peak allocated memory per rank (GB, decimal) |
| --------------------------------------------- | ----------: | ------ | -----------------: | -------------------------------------------: |
| Calibrated FP4 baseline                       |           8 | SP8    |             29.740 |                                        16.48 |
| FourTune pilot                                |           4 | SP8    |             15.246 |                                        17.09 |
| FourTune pilot                                |           4 | SP2    |             22.230 |                                        23.82 |
| FourTune pilot                                |           4 | SP1    |             23.308 |                                        18.53 |
| Same frozen weights, trained adapters removed |           4 | SP8    |             15.129 |                                        16.48 |

SP8 is the fastest measured student layout. SP1 fits on one GPU, but is slower.
The untrained control shows that reducing evaluations supplies the speedup;
training is intended to recover quality, not to make a four-step pass faster.
The baseline and pilot also differ in residual scaling and low-rank rank, so
the matched four-step control is necessary to isolate adapter training.

Fresh text encoding, transfers, video/audio decoding and MP4 export were then
measured on SP8. Both arms use the same calibrated FP4 video decoder:

| Full request                    | Eight-step baseline | Four-step pilot |
| ------------------------------- | ------------------: | --------------: |
| Denoising                       |            29.651 s |        15.234 s |
| Through decoded video and audio |            49.159 s |        29.682 s |
| Through MP4 export              |            54.768 s |        35.364 s |
| Peak allocated memory on rank 0 |            30.20 GB |        30.61 GB |

These are observed warm medians, excluding checkpoint construction. Loading
components onto the GPU stays inside request timing. The full-request decrease
is not all caused by denoising: median text encoding/loading was 5.689 versus
2.487 s and encoder/prior-VAE offload was 6.130 versus 4.781 s. The cause of
that staging variation was not isolated. Video decoding was 6.212 versus
5.942 s, audio decoding 0.186 versus 0.187 s and MP4 export 5.541 versus
5.710 s. Medians of separate stages need not sum to the total median.

## Quality and adoption decision

All four arms (BF16 PDD, eight-step FP4, untrained four-step control and trained
four-step pilot) were decoded with the same calibrated decoder for prompts 3/4.
Representative frames from all eight clips and the pilot dialogue sequence
were inspected. The four-step clips preserve the broad actions, but are softer
and show conspicuous hand/object smearing in the box/watch sequence. The
trained and untrained four-step clips look broadly similar; this pilot does
not establish a perceptual gain from training. Eight-step samples have finer
texture and clearer object detail in these examples. Identities/compositions
also differ across arms; these are text-only fixtures, not reference tests.

| Student compared with       | Video PSNR, prompts 3 / 4 | Mean SSIM, prompts 3 / 4 |
| --------------------------- | ------------------------- | ------------------------ |
| Eight-step FP4 baseline     | 12.936 / 13.866 dB        | 0.538 / 0.553            |
| Untrained four-step control | 18.875 / 21.963 dB        | 0.741 / 0.829            |
| Eight-step BF16 PDD         | 13.411 / 12.457 dB        | 0.526 / 0.561            |

These measure sample similarity, not perceptual quality. Same-seed repeats
remain substantially different: cached-conditioning video latent relative RMSE
against repeat 0 is 0.435–0.512 for the baseline and 0.345–0.394 for the SP8
student. This prevents attributing an individual sample difference solely to
training or quantization. Pipeline repeats have the same unresolved issue.

All eight audio arrays are finite with no samples beyond full scale. Offline
Whisper Small, without supplied expected words, recovered “Look what I found”
from all four dialogue clips after mono resampling and volume normalization.
The student's dialogue RMS is 0.00526 versus 0.00749 for the FP4 baseline.
This is a word-retention and signal check, not listening or lip-sync approval;
the active review model could not hear the audio.

**Keep the eight-step calibrated path as the retained comparison baseline.**
Keep DeltaQuant, VC and the four-step pilot opt-in. The pilot supplies a real
latency result, but its limited training and visible quality issues do not
justify promotion. It also does not satisfy the user's eight-step VDN or dual
reference-mode requirement. Those integration and quality gates remain open.

Raw artifacts live under
`/mnt/nvme0/h3-svdquant-20261211/artifacts/delta-fourtune-vc`:
`completed-report.json`, `pipeline-comparison.json`, `export-validation.json`,
`attention-operators.jsonl` (v4), `linear-operators.jsonl`,
`distillation/training.jsonl`, `native-vc-instructions.txt` and
`{bf16,baseline,control,student}-{3,4}-preview/`.
All earlier VC builds remain separately identified. The invalid low-rank
layout run is excluded from every reported comparison.

## Reproduce and inspect

Run from the repository on the benchmark host, with its pinned environment:

```bash
export H3_ROOT=/mnt/nvme0/h3-svdquant-20261211
export PATH="$H3_ROOT/.venv/bin:$PATH"
export PYTHONPATH=.
export H3_COMFY="$H3_ROOT/ComfyUI"
export H3_FP6_CUTLASS="$H3_ROOT/work/SageAttention/sageattention3_blackwell/csrc/cutlass"
export H3_VC_BUILD="$H3_ROOT/work/h3-vc-sm120-v4"
python -m pytest -q tests/test_h3_research_quant.py tests/test_h3_training.py tests/test_h3_vc.py
python examples/h3/benchmark_research.py --root "$H3_ROOT" --kind linear
python examples/h3/benchmark_research.py --root "$H3_ROOT" --kind attention
```

Do not time inference while capture, calibration or training runs. Operator
results append to JSONL; preserve or rename the previous run before repeating.
Full-clip layout comparisons use `run_fourtune_comparison.sh`, with arguments
`arm output layout attention mode`. Its four-step arms keep the final two
evaluations dense and label the changed step count. The optional `pipeline`
mode includes fresh text encoding, transfers, both decoders and MP4 export;
the default `denoise` mode uses cached conditioning.
This pilot does not silently replace the eight-step baseline.

## Primary references

- [DeltaQuant project and paper](https://hanlab.mit.edu/projects/deltaquant)
- [FourTune paper](https://arxiv.org/html/2607.05711)
- [VC-Attention paper](https://arxiv.org/html/2609.15810)
- [Public VC implementation scope](https://github.com/flashinfer-ai/flashinfer/tree/main/flashinfer/attention/prims_ts/variants/vc_attention)
- [Related-author research audit](AUTHOR_RESEARCH.md)

Pinned SageAttention revision: `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5`.
Pinned CUTLASS revision: `4c307811cae344367ea98073ae871383bc20cc75`.
Each VC build records its generated-source hashes in `manifest.json`.
