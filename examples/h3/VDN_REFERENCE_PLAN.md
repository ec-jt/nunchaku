# VDN with both reference modes preserved

User requirement, 2026-12-12: retain **both dedicated MiniMax Ref2VA and VDN's
FL2VA-based Ref2VA-like mode**. Evaluate architectural acceleration at the
existing eight evaluations; the separate FourTune four-step pilot is not the
solution to this requirement.

## Full-model acceptance follow-up

The fusion/acceptance branch now renders both routes end to end with one
portrait reference and two mixed-aspect portrait/café references. Fresh Qwen
conditioning and FP16 VAE reference encodings are shared; each model retains
its own checkpoint and schedule. See [the report](FUSION_ACCEPTANCE.md).

- Dedicated Ref2VA: the existing INT8 convrot model, 50 steps and CFG 1;
  neither FL2VA PDD nor VDN adapters are applied. Both complete clips retain
  the visible reference attributes and requested speech in the tested fixtures.
- VDN Ref2VA-like: published BF16 DMD model, eight evaluations and CFG 1.
  Both complete clips are finite, 1344×768/124 frames, stereo, and transcribe
  “The coffee is ready.” without supplying expected text to ASR.
- The runner assembles on CPU, then places consecutive layers on GPUs 0–6
  with stock decoding on GPU 7. This proves a functional capacity-sharded
  route, not integration into the fast FP4/SP7 serving preset.
- The upstream TF32-statistics run failed Cholesky on the real reference
  input. The passing run uses FP32 frame statistics and explicit CUDA device
  contexts, without diagonal jitter or changes to weights/steps. Those two
  corrections were not separately ablated to establish a unique cause.
- SyncNet offsets are diagnostic estimates, not blanket quality acceptance.
  Broader reference subjects, longer clips, listening and human preference
  remain outside these two fixtures. VDN-specific FP4 calibration and speed
  optimization remain separate work.

## Verified findings

The upstream checkout is pinned to
`OpenVDN/vdn-minimax-h3@e262cb5770b3dc992d4f44f251cd17bbfe0c4d8b`.
The published base config has the expected 50 blocks, hidden width 5376,
56 attention heads of dimension 128 and MLP width 14336. Matching dimensions
alone does not prove checkpoint or adapter equivalence.

VDN combines windowed softmax with a trained bidirectional frame-wise linear
branch. The branch weights, adaptation LoRA and eight-step turbo LoRA are
published. This can reduce work per evaluation without reducing our existing
eight-evaluation budget. Its eight-step release uses its own DMD adaptation;
it is not our current PDD checkpoint with an interchangeable attention kernel.

Reference images have explicit conditioning rows before the generated video.
Those rows remain global in the window-softmax branch and stay outside the
linear video scan. Image ordering, per-reference geometry and rotary positions
must survive packing, quantization and parallel dispatch. Text and audio also
retain global softmax interactions.

The released reference mode is explicitly **Ref2VA-like**: it uses FL2VA weights,
not MiniMax's separate Ref2VA transformer. VDN's trained adapters must not be
silently applied to the dedicated transformer, nor may an FL2VA PDD adapter be
assumed valid for that transformer's sampling schedule.

The server already contains the dedicated model:
`/mnt/nvme2/comfyui/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`.
The existing ComfyUI H3 backbone implements reference rows in its packed layout.
The fast Nunchaku benchmark runner exercises T2VA; its timings and FourTune
clips do not establish optimized reference-mode compatibility. The separate
full-model runner above now supplies functional reference evidence.

## Preservation checks from the peer/VC follow-up

The 2026-12-12 follow-up validates installed Comfy packing and this pinned VDN
layout/anchor logic with one image and two mixed-aspect images. Reference rows
remain unchanged by video grouping, global in the VDN softmax layout and
outside its linear video span. Dedicated checkpoint header identity and pinned
VDN source hashes are recorded in `artifacts/peer-vc-fusion/reference-guards.json`.
These structural checks alone did not complete either full-model acceptance gate below.
No FL2VA/PDD adapter is applied to the dedicated checkpoint, and no global VC
replacement is applied to VDN. At that follow-up VDN was unassembled; it is
now assembled in the separate acceptance runner described above, while fast
FP4 benchmark integration remains open.

## Integration constraints

- Keep separately identified modes and checkpoint identities for dedicated
  Ref2VA and VDN Ref2VA-like. Preserve the dedicated checkpoint and its existing
  loading route. Keep each checkpoint's supported schedule explicit.
- The stock VDN implementation initializes a full BF16 model on each GPU before
  FP8 conversion. Its documented memory targets exceed a 32 GB 5090. Assemble
  on CPU or distribute initialization, then apply a separately calibrated FP4
  overlay after merging the correct VDN adapters. Do not reuse the current
  PDD-premerged FP4 artifacts as though they were VDN weights.
- Use a separate environment: upstream targets Python 3.12, Torch 2.13 and a
  patched Diffusers; the measured Nunchaku environment is Python 3.10/Torch 2.11.
- SM120 uses Triton FlexAttention or PyTorch varlen attention, not the
  data-center-only FA4 path. Keep recurrent state, solves and gates at suitable
  higher precision initially; calibrate wide projections on both text-only and
  reference-conditioned trajectories before lowering their precision.
- Stock Ulysses still exchanges full-sequence QKV. Our existing profile is
  communication-heavy, so a compute reduction does not imply the same overall
  speedup on PCIe 5090s. Compare SP1/SP2/SP8 and branch splits, including
  communication and reference-token costs.
- VC's global token permutation cannot be applied across VDN window boundaries.
  Any later VC integration must preserve each query's allowed key set. DeltaQuant
  cubes likewise apply only to generated video rows, not reference rows.

## Execution and acceptance gates

1. Establish dedicated Ref2VA and VDN Ref2VA-like baselines with the same reference
   inputs, explicit image ordering, prompt, canvas, frames and seed. Preserve each
   model's supported schedule; use eight evaluations for the VDN comparison.
1. Test one reference, multiple references, mixed aspect ratios and explicit
   picture-to-subject assignments. Verify conditioning rows, modality tags,
   rotary positions and pinned conditioning timesteps before visual evaluation.
1. Benchmark a faithful VDN reference path, then the separately calibrated FP4
   candidate. Include initialization/streaming scope, peak memory, communication,
   denoising, video decode, audio decode and total latency.
1. Review subject/object identity, multiple-reference attribution, action,
   temporal consistency and audio. Reference similarity metrics alone do not
   establish these capabilities. Keep the dedicated mode available even if the
   VDN-like candidate is faster.
1. Record failures and successful workloads separately. The capacity-sharded
   reference results above do not establish VDN's optimized single-clip speed.

## Sources

- [Repository and reference-mode distinction](https://github.com/OpenVDN/vdn-minimax-h3#supporting-ref2va-like-task)
- [Inference, conditioning, memory and parallel layout](https://github.com/OpenVDN/vdn-minimax-h3/blob/e262cb5770b3dc992d4f44f251cd17bbfe0c4d8b/docs/inference.md)
- [Diffusers and SM120 backend support](https://github.com/OpenVDN/vdn-minimax-h3/blob/e262cb5770b3dc992d4f44f251cd17bbfe0c4d8b/docs/diffusers.md)
- [Model assembly and adapter merge order](https://github.com/OpenVDN/vdn-minimax-h3/blob/e262cb5770b3dc992d4f44f251cd17bbfe0c4d8b/src/inference/utils/assemble.py)
- [Video DeltaNet paper](https://arxiv.org/html/2609.20744v3)
