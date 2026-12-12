# Related research from the VC-Attention authors

Reviewed 2026-12-12. This is an evidence map, not a reconstruction of Nunchux's
undisclosed H3 production recipe. It supplements `FLUX_SVDQUANT_RESEARCH.md`.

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
