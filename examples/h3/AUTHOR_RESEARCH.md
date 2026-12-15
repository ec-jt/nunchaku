# Related research from the VC-Attention authors

See the [15 December 2026 evidence update](NUNCHUX_EVIDENCE.md) for the
published timing boundaries, dense work estimates and the connection
between FourTune, π-Flow and on-policy SMD training.

Updated 2026-12-13. This is an evidence map, not a reconstruction of Nunchux's
undisclosed H3 production recipe. It supplements `FLUX_SVDQUANT_RESEARCH.md`.

## MI355X post reread after the completed SMD comparison

Rechecked 2026-12-13. The [AMD announcement](https://www.nunchux.ai/blog/video-generation-on-amd-mi355x)
explicitly credits post-training and joint model/runtime development. Its
custom MXFP6 claim is relative to a ROCm MXFP6 baseline; it does not disclose
a layerwise H3 precision allocation or training objective.

The linked [baseline source](https://github.com/ROCm/rocm-libraries/blob/rocm-7.2.0/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/rocroller/rocroller_host.cpp)
was inspected at blob `ba379dfca8a218bc61d39515d62a3e1094c0b272`.
It is hipBLASLt's rocRoller dispatch/generation code, with E2M3/E3M2 type
mapping and block-scale configuration. It supplies neither Nunchux's kernel
nor the shapes and measurement protocol needed to reproduce its ratio.

[AMD's specifications](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html)
give the same 10.1 PFLOPS peak for MXFP6 and MXFP4, plus 288 GB HBM3E and
Infinity Fabric links. Inference: a six-bit compute choice can preserve more
precision without sacrificing the advertised arithmetic peak on that GPU.
This does not establish actual H3 throughput, a W6A6-everywhere recipe, or the
same tradeoff on SM120. No evidence requires their peer packets to use our
INT8 representation.

The [attention post](https://www.nunchux.ai/blog/attention-is-the-video-bottleneck)
separates public VC from proprietary Nunchux Attention. The B200 kernel
ratios are 1.59x and 1.91x respectively. Our SM120 implementation uses
ExpCast-FP4; it is not the B200 8-bit execution recipe. The
[VC appendix](https://arxiv.org/html/2609.15810v2#A1) still specifies eight-step
Alibaba PAI distillation and compares attention against that student's BF16
output. It does not demonstrate recovery of native50 motion.

The completed [SMD study](STUDENT_QUALITY.md) now separates two problems:
native student quality and additional port/VC/FP4/serving loss. Layerwise
SVDQuant calibration and correction/scale refits do not train the complete
eight-step trajectory. Our earlier [FourTune pilot](DELTA_FOURTUNE_VC.md)
also did not test that objective: it used BF16 PDD as teacher, reduced eight
steps to four, trained on three prompts for 32 updates, and used dense
Flash SDPA during training. Its limited result does not settle eight-step
quality recovery with native50 supervision and deployed quantization.
[FourTune's paper](https://arxiv.org/html/2607.05711) demonstrates low-bit
post-training feasibility, not a released H3 repair or evidence of its use
in this product.

Recommended order, not newly executed experiments: first isolate the SMD
lossless-versus-INT8 peer packets in the same SP7 layout, then other arithmetic
boundaries without changing weights or steps. Preserve the cleaner native
SMD result before testing more training. Next evaluate eight-step trajectory
repair with native50 teacher continuations and an explicit deployed-precision
training arm. Keep native BF16 SMD as the quantization-recovery control,
held-out motion/audio cases, both separate reference routes and the latency
gate. A privately adapted student is plausible; the post does not prove one
solves our failure scenes. No GPU job or runtime change was started by this reread.

## Motion-quality research: native PDD8 is the first control

The user reports acceptable motion in the saved native 50-step base and
ghosting in native BF16 PDD8. Both use the same prompt, initial noise and
decoder. This observation places the shared artifact before FP4/VC in the
diagnosis; it does not yet distinguish a PDD integration error from a learned
student limitation. The existing native control is a denoiser control, not
an independent full-pipeline reproduction.

The [VC paper, Appendix A](https://arxiv.org/html/2609.15810v2#A1)
explicitly uses Alibaba's eight-step PDD LoRA, Euler and no CFG. Its H3
quality reference uses the same distilled model with BF16 attention. Its
243-frame, 1344×768 experiment therefore tests preservation of PDD8 quality,
not recovery of the native 50-step model's motion. The disclosed research
recipe does not establish a separate PDD ghosting repair.

The [MI355X product announcement](https://www.nunchux.ai/blog/video-generation-on-amd-mi355x)
does mention post-training and a jointly developed optimizer/runtime, but
does not identify its student, training objective or optimized step count.
Its paired examples share prompts; no matched-seed study of our failure
scenes is disclosed. A better privately trained student is plausible, not
confirmed. The [attention blog](https://www.nunchux.ai/blog/attention-is-the-video-bottleneck)
also distinguishes public VC from proprietary Nunchux Attention. A faster
attention kernel is not evidence that the underlying distilled model was
repaired.

### Concrete training leads

- [FourTune](https://arxiv.org/html/2607.05711), from overlapping authors,
  demonstrates FLUX.1-dev distillation with pi-Flow while the frozen backbone
  runs W4A4 and gradients run G4. A numerical stabilizer and trainable LoRA
  make this feasible. It supports the hypothesis of training the low-bit
  student to account for its execution errors. It does not establish an H3
  checkpoint or a repair to our BF16 PDD8 baseline. Its speed numbers describe
  training, not inference.
- [PDD](https://arxiv.org/html/2607.26004) learns multiple interval velocities
  per evaluation and combines them into a coarse transition. It already uses
  teacher supervision at student-generated intermediate states. Merely
  proposing “on-policy training” is therefore not a missing ingredient by
  itself. The quality of the learned trajectory and the training setup matter.
- [Pi-squared Flow](https://arxiv.org/html/2612.15428), released 9 December
  by a different author group, analyzes unreliable teacher supervision after
  a student drifts far from the teacher trajectory. It uses a short-to-long
  jump curriculum, displacement-weighted supervision and progressive
  distillation; its video experiments use PDD-style discrete velocities on
  Wan. This is a testable explanation for persistent few-step artifacts,
  not a diagnosis of H3 or evidence of use by Nunchux. Teacher continuation
  from saved PDD states is a useful diagnostic suggested by this work.

### A released eight-step alternative to test first

[SMD](https://arxiv.org/abs/2610.18472) is another group's regression-based
distillation method. A training-only residual proxy represents local teacher
variation while the deployed student predicts the interval mean. This offers
a concrete alternative without committing to DMD or new training first.

The author's [model inventory](https://github.com/zjwfufu/SMD/blob/main/MODEL_CARD.md)
(blob `5b8e94ea267195d31652675a8999def00bc55cd9`, inspected 2026-12-13)
links released [T2VA eight-step](https://huggingface.co/zjwfufu/SMD-MiniMax-H3-T2VA-8step)
and [dedicated Ref2VA eight-step](https://huggingface.co/zjwfufu/SMD-MiniMax-H3-Ref2VA-8step)
adapters, inference code and example receipts at our 1344×768, 124-frame
workload. The cards specify separate video/audio shifts of 12/3, scale 1.0,
raw final-segment scale 0.5 before time shifting, and mandatory replacement
tensors alongside LoRA weights. They are not ordinary “load LoRA and set
eight steps” recipes. The published Python runner was tested on two 80 GB
A100s; this is not a demonstrated drop-in 5090 runner.

The earlier research pass had not downloaded or benchmarked SMD; the subsequent
[matched native and optimized study](STUDENT_QUALITY.md) is now complete. Actual
release inventories have 624 LoRA tensors and no replacement tensors, and the
mapped weights match native fused exports. Its
dedicated Ref2VA release does not establish support for our FL2VA-based
Ref2VA-like route. Keep both existing reference implementations intact until
each replacement is independently validated. No evidence links SMD to
Nunchux's product.

### Static PDD audit and next experiment

Read the pinned helper and example on the GPU host, plus
`native_bf16_control.py`. Both invoke `apply_pdd_lora`, use eight evaluations
with nine scheduler grid points, and use the separate 12/3 shifts. The helper
cycles through 32 heads in blocks of four, weights each by its noise-time
interval, then resets after eight calls. Our native control already uses
this helper. No missing-head or obvious step-count defect was identified by
this limited comparison. It is not a complete runtime audit; the upstream
GitHub example links returned 404 through the connector during this pass.

Prioritize a fully independent released PDD run, then compare native BF16
PDD8 versus native BF16 SMD8 on the failing scenes and held-out motion seeds.
Use the 50-step base as a quality reference, not a required pixel match.
Only after choosing an acceptable eight-step student should VC and FP4 be
reintroduced independently, with recalibration for the selected weights.
If released students fail, test trajectory-training changes with the original
model as teacher; a FourTune-style quantized-training arm comes after the
BF16 student establishes the motion repair. No serving changes or new latency
measurements were made by this research pass.

The sections below retain the earlier 2026-12-12 evidence and measurements;
their outstanding work and performance figures are historical. See `PLAN.md`
for current completion status.

The [VC-Attention paper](https://arxiv.org/abs/2609.15810) lists Xingyang Li,
Dongyun Zou, Shining Zhang, Jiacheng Chen, Haocheng Xi, Lvmin Zhang, Jun-Yan Zhu,
Song Han, Zhekai Zhang, Yujun Lin and Muyang Li. The following papers share
authors with it; author overlap alone does not establish use in Nunchux H3.

| Work                                                     | Shared authors                                                                                   | Relevant mechanism                                                                                                                | Consequence for this project                                                                                         |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| [SVDQuant](https://hanlab.mit.edu/projects/svdquant)     | Muyang Li, Yujun Lin, Zhekai Zhang, Jun-Yan Zhu, Song Han                                        | Smooth channels, absorb difficult weight directions into a higher-precision low-rank branch, fuse its execution with W4A4 kernels | Basis of the current full-calibration experiment                                                                     |
| [DeltaQuant](https://hanlab.mit.edu/projects/deltaquant) | Xingyang Li, Zhekai Zhang, Haocheng Xi, Lvmin Zhang, Jun-Yan Zhu, Song Han, Yujun Lin, Muyang Li | Local spatiotemporal cubes; FP8 mean/core tokens plus FP4 activation differences; SVDQuant-style weight decomposition             | Strongest video-specific quantization lead beyond the FLUX recipe                                                    |
| [FourTune](https://arxiv.org/abs/2607.05711)             | Same eight as DeltaQuant                                                                         | Frozen FP4 backbone and numerical stabilizer, trainable LoRA, native W4A4G4 forward/backward                                      | Makes training/distillation in the actual quantized model practical; not a post-training inference toggle            |
| [Radial Attention](https://arxiv.org/abs/2506.19852)     | Xingyang Li, Muyang Li, Haocheng Xi, Yujun Lin, Lvmin Zhang, Song Han                            | Structured sparse attention whose spatial window shrinks with temporal distance                                                   | Changes the work performed by attention; needs a separate H3 quality evaluation                                      |
| [StreamDiffusionV2](https://arxiv.org/abs/2511.07399)    | Haocheng Xi, Muyang Li, Lvmin Zhang, Song Han                                                    | Pipeline orchestration, block balancing, streamed VAE and communication overlap                                                   | Systems ideas relevant to our communication and decoder bottlenecks; streaming throughput is not single-clip latency |
| [DC-VideoGen](https://arxiv.org/abs/2509.25182)          | Dongyun Zou, Yujun Lin, Zhekai Zhang, Muyang Li, Haocheng Xi, Song Han                           | Deeply compressed video latents and adaptation of the denoiser to that latent space                                               | Potentially reduces token count, but requires model adaptation; cannot replace H3's decoder independently            |
| [Quant VideoGen](https://arxiv.org/abs/2602.02958)       | Haocheng Xi, Muyang Li, Xingyang Li, Yujun Lin, Song Han                                         | Semantic smoothing and progressive residual quantization of autoregressive KV caches                                              | Mainly a long-history memory technique; our bidirectional full-clip H3 path has no equivalent persistent KV cache    |

## The strongest new lead: DeltaQuant

The authors explicitly identify a weakness in applying SVDQuant to video:
activation outliers move between channels and denoising timesteps. Their
solution uses similarity between neighboring video tokens, not just channel
scaling. Subtracting each cube's mean makes the remaining activation easier
to represent in FP4; the mean remains FP8. Weight quantization still uses
SVDQuant's low-rank branch.

The project reports results on Wan 2.2 and LTX-Video, including 2.9x model
compression and 2.3x lower memory on Wan 2.2. Its 111.8x total acceleration
combines attention and few-step methods; DeltaQuant adds 3.0x on that stack.
The full paper measures that combined Wan stack on an RTX 5090, not H3. The project still says code
and models will be released. Its Code link is a placeholder, and a GitHub
repository-name search did not identify an official implementation.

Inference: a video-specific residual activation scheme is a plausible part of
Nunchux's optimizer, but neither this paper nor the H3 announcement confirms
it. Our current calibration implementation does **not** implement DeltaQuant.

The [full paper, section 5.1](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_DeltaQuant_4-bit_Video_Diffusion_Models_with_Spatiotemporal_Delta_Smoothing_CVPR_2026_paper.pdf)
provides more concrete leads: cube size 16 (4x1x4) for the first 25–30% of
denoising steps, then 64 (4x2x8); rank 128 for Wan 2.2 and rank 64 for LTX.
Cross-attention K/V projections use 6-bit weights instead of FP4. Its custom
Nunchaku kernels fuse core-token construction into quantization, compute the
core contribution with W4A8 GEMM, and accumulate that contribution inside the
FP4 residual GEMM. This is more than a different offline calibration setting.

## Quantized training is a separate lever

FourTune demonstrates FLUX.1-dev distillation into a four-evaluation student
using the pi-Flow objective with 4-bit weights, activations and gradients.
It is evidence that this research group can train a few-step model in its
low-bit execution regime, rather than only quantizing a BF16-trained student.
Its reported 2.27x speedup is **training throughput**, not inference speed.

The [public FourTune package](https://pypi.org/project/fourtune/0.0.1/) explicitly
contains no implementation yet. No released H3 FourTune checkpoint was found
in the inspected sources. Merging PDD before calibration is useful, but is
not equivalent to quantized distillation or retraining.

## Public VC-Attention code now exists

An earlier broad statement that VC-Attention had no public implementation is
outdated. The first author's [homepage](https://xingyangli.com/) links to
merged FlashInfer and TensorRT-LLM implementations:

- [FlashInfer #6296](https://github.com/flashinfer-ai/flashinfer/pull/6296):
  BF16 Q/K and FP8 P/V, ExpCast and value-mean restoration.
- [FlashInfer #6306](https://github.com/flashinfer-ai/flashinfer/pull/6306):
  FP8 Q/K with centering, Hadamard rotation and block scales. This differs from
  the paper's INT8 Q/K recipe.
- [FlashInfer #6721](https://github.com/flashinfer-ai/flashinfer/pull/6721):
  fused preparation, reducing PyTorch glue and kernel launches.
- [TensorRT-LLM #20068](https://github.com/NVIDIA/TensorRT-LLM/pull/20068):
  VisualGen integration, timestep-dependent value smoothing and graph keys.

The inspected integration targets SM100/SM103, uses 128-dimensional heads,
equal Q and KV head counts, and dense attention. Our RTX 5090 is SM120, so this
is reference code requiring a port, not a demonstrated drop-in backend. The
current PrimTS README also lists SM107 for some entry points, not SM120.
These public recipes are not the paper's native NVFP4 5090 kernel.

The [current VC README](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/attention/prims_ts/variants/vc_attention/README.md)
has advanced beyond those original PRs: QK8 now uses INT8 on SM100/B200 and
FP8 on SM103/B300. Its support table explicitly rejects VC on SM107 and does
not support SM120. It also documents grouping only video tokens in a joint
text/video/audio sequence, an important H3 correctness detail.

The implementations also cite [Open-VC Attention](https://github.com/MachGen/open-vc-attention),
an independent group's variant. Its [technical post](https://www.machgen.ai/blog/open-vc-attn)
details probability casting, fused preparation, packed V layout and optional
repair of high-error value rows. Its reported H3 experiments are on B200;
they are not evidence of an equivalent RTX 5090 implementation.

## Decoder and communication implications

StreamDiffusionV2 uses short-chunk VAE decoding with cached intermediate
features, balances DiT blocks around VAE costs, and overlaps transfer with
computation. Its pipeline keeps multiple streams/noise levels in flight.
This explains how a related system can show strong FPS while communicating
far less than layerwise sequence parallelism. A single bidirectional H3 clip
cannot acquire those benefits merely by changing the parallelism flag.

DC-VideoGen requires adapting the denoiser as well as its autoencoder. The
[official repository](https://github.com/dc-ai-projects/DC-VideoGen) currently
contains a README, license and assets, with code/weights awaiting release.
H3 already has substantial spatial compression, so Wan's headline improvement
cannot be transferred numerically to H3.

[Decoding Without a Decoder](https://arxiv.org/abs/2611.22287) is a different
author group, although adjacent to this collaboration network. It trains a
pixel head and refines final transformer blocks. DWD and diffusion step
distillation are separate ideas. The Nunchux MI355X announcement explicitly
includes video/audio VAE decoding, so it is not evidence that their measured
1.33-second run removes the decoder.

## What this evidence changes

The [MI355X announcement](https://www.nunchux.ai/blog/video-generation-on-amd-mi355x)
confirms custom MXFP6, post-training and joint model/runtime optimization. It
does not disclose the optimized step count, full quantization allocation or
parallel layout. Related papers suggest a stack of video-specific activation
quantization, quantized few-step training, low-bit attention, and careful
scheduling. Their use in H3 remains an inference.

For our measured system, roughly 23 of 30 denoising seconds were in
communication; low-bit GEMMs alone cannot remove that. The completed
[benchmark](FULL_SVDQUANT_RESULTS.md) reduces decoded-AV latency from 54.69 to
49.71 seconds, chiefly through a 2.19x isolated decoder speedup; denoising
improves only 1.45%. DeltaQuant, quantized distillation, and a public VC port
remain distinct follow-up experiments, not features silently credited to it.
