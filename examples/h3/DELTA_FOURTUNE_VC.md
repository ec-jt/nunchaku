# DeltaQuant, FourTune and VC on RTX 5090

Independent research implementations for the calibrated eight-step H3 PDD model.
These are not released H3 implementations from the paper authors. The retained
calibrated FP4 path remains the baseline until full-clip measurements justify a
change. See [the execution plan](PLAN.md) for live status.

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

Three training prompts are a feasibility pilot, not sufficient evidence of
production video/audio quality. A declared four-step checkpoint is required
before the runtime accepts that schedule. `derive_fourtune_control.py` removes
only trained adapters for an otherwise identical four-step control.
`validate_fourtune_export.py` checks all 200 exported layers against the saved
adapters and control, then compares fused and separate adapters on actual held-out
H3 inputs. This catches export errors independently of training loss.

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
attention call. Replacing it with direct bit arithmetic reduced that to about
20 ms, but the comparable dense INT8 path took about 10.24 ms and Sage3 about
8.45 ms. A fourth build uses paired hardware FP4 conversion and register-only expansion
for the quantized probability mass; it passes all six attention tests. Its
uncontended timing is pending. No VC speedup has been established on H3/SM120.

## Reproduce and inspect

Run from the repository on the benchmark host, with its pinned environment:

```bash
export H3_ROOT=/mnt/nvme0/h3-svdquant-20261211
export PATH="$H3_ROOT/.venv/bin:$PATH"
export PYTHONPATH=.
export H3_COMFY="$H3_ROOT/ComfyUI"
export H3_FP6_CUTLASS="$H3_ROOT/work/SageAttention/sageattention3_blackwell/csrc/cutlass"
export H3_VC_BUILD="$H3_ROOT/work/h3-vc-sm120-v3"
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
