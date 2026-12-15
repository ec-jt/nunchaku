# What can explain Nunchux H3 performance?

15 December 2026. Reviewed the five [Nunchux posts](https://www.nunchux.ai/blog),
the published kernel and training work, the public branches and our
[matched FP4 experiment](EARLY_GEOMETRY.md).

**Most likely explanation** — fewer expensive transformer evaluations
combined with low-bit projections, specialized attention and a
hardware-specific execution schedule. Some combination of shorter
sampling, reduced token or layer work, or sparsity is needed to reconcile
the published times with the dense model. The evidence does not identify
the production student. There is no published demonstration that the
fast path preserves native 50-step finger motion on identical seeds.

## Three measurements with different meanings

| Evidence | What it establishes | What remains open |
| --- | --- | --- |
| [VC-Attention v2, Table 2 and Appendices A–B](https://arxiv.org/html/2609.15810v2) | MiniMax-H3 at 1344×768, 243 frames, joint audio, Alibaba PAI PDD LoRA, eight Euler evaluations, no CFG. Fidelity is measured against the BF16 attention version of that student. | The BF16 student can already blur fingers. These tests cannot show restoration to the original model. |
| [MI355X post](https://www.nunchux.ai/blog/video-generation-on-amd-mi355x) | 1344×768, 124 frames, 7.30 s on one MI355X and 1.33 s on eight through both decoders. Final MP4 omitted. The BF16 SGLang FL2VA baseline runs 50 Euler steps in 28.93 s on eight. Nunchux mentions post-training and a custom MXFP6 kernel. | Optimized step count, exact checkpoint, masks, precision by layer, GPU layout and training objective are undisclosed. The comparison shows matched prompts. A matched seed and a hand-motion study are not stated. The 13× figure compares two MXFP6 kernels. |
| [Laptop post, embedded on-device table](https://www.nunchux.ai/blog/real-time-video-generation-on-a-single-laptop-locally) | 832×480 H3 with stereo sound at 1.05× playback on a 24 GB, 175 W RTX 5090 Laptop. | No exact frame count, model variant, step count, cache, stage boundaries or precision map. The memory claim alone cannot distinguish FP4, FP6, FP8 or offload. |

The [attention blog](https://www.nunchux.ai/blog/attention-is-the-video-bottleneck)
separates the published 8-bit B200 result (1.59× kernel, 20.2 dB on H3)
from the private Nunchux Attention extension (1.91× kernel on B200).
The paper's **RTX 5090** result uses a different 4-bit implementation.
The 5.24× is for an isolated attention launch and 2.14× for the warmed
DiT loop, including preprocessing. Neither includes text or VAE. The
published RTX PRO 6000 H3 4-bit row gives 16.8 dB. Transferring the
20.2 dB B200 number to the RTX 5090 has no basis in that table.

The [November provider post](https://www.nunchux.ai/blog/nunchux-top-artificial-analysis)
separates hosted delivery from inference. Its H3 chart shows 5.9 s API
latency and its table gives 3.05 s and 12.07 s inference for the two tiers.
Those are separate from the laptop and MI355X benchmarks. The
[endpoint documentation](https://docs.nunchux.ai/nunchux-optimized/minimax-h3-fast)
lists distinct FL2VA and Ref2VA IDs, 480 or 768 short-edge pixels, and
4–15 s duration. The API supplies no step-control evidence for a specific sampler.

## How much dense computation fits?

[Reproducible estimates](results/early-geometry-dense-work.json) use
[the estimator](estimate_h3_work.py) checked against the pinned transformer
configuration. Each of 50 blocks has four attention projections between
widths 5,376 and 7,168, two 5,376 × 14,336 input projections and one return
projection. The model has 56 heads of width 128. Counting a multiply-add
as two operations, with N video tokens and D = 7,168, we count

- 2 × N × 50 × (4 × 5,376 × D + 3 × 5,376 × 14,336) linear operations per evaluation
- 4 × N² × D × 50 operations for bidirectional QK and PV

This deliberately omits text and audio tokens, the low-rank branch, all
other layers, softmax, data movement, synchronization and decoding. It is
an optimistic arithmetic estimate for the standard dense algorithm.
It does not bound different architectures, cached or skipped updates, or
a sparse algorithm. Advertised peak figures are a modeling assumption.

| 768p frames | Video tokens | Eight passes, 10¹⁵ ops | 50 passes at 8× MI355X peak | Nunchux time | Peak fraction needed by eight dense passes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 124 | 37,296 | 27.45 | 2.12 s | 1.33 s | 25.5% |
| 243 | 72,576 | 82.78 | 6.40 s | 3.01 s | 34.0% |
| 362 | 107,856 | 166.67 | 12.89 s | 5.39 s | 38.3% |

[AMD lists 10.1 PFLOP/s](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html)
for both MXFP6 and MXFP4, with about half that peak for FP8. At the
faster peak, 50 standard dense passes already exceed every measured
time. Eight are plausible in this calculation. Four are also possible.
It is impossible to identify the sampler from those timings.

For **the laptop**, assume the normal 24 fps grid and 124 frames. Going
from 768p to 480p leaves 38.7% of the video tokens and 15.0% of their
dense attention interactions. Eight passes still require 6.84 × 10¹⁵
operations. At 1.05× real time this would require **1.39 PFLOP/s sustained**
just on these video matrices. Using a shorter 107-frame grid still
requires 1.33 PFLOP/s. Neither frame count is confirmed for the demo.

For scale, [NVIDIA lists 1,824 AI TOPS for the laptop](https://www.nvidia.com/en-gb/geforce/laptops/compare/)
and [3,352 for the desktop](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/).
For the sensitivity analysis we take half as the dense FP4 ceiling, following
[NVIDIA's sparse FP4 TOPS convention](https://www.nvidia.com/en-us/products/workstations/professional-laptops/compare/)
and [Blackwell's dense/sparse pairs](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf#page=46).
These are scenarios, not measured clocks. At 912 dense TOPS, 124 frames
would need at least 7.50 s for eight evaluations. Even the linear layers
alone consume about 4.88 s of the implied 4.92 s budget. A shorter student,
lower internal token count or skipped computation is a stronger lead than
a faster dense softmax alone.

For **our seven DiT GPUs**, 27.45 × 10¹⁵ operations at 1,676 dense TOPS per
GPU imply 2.34 s before all other costs. Even using all eight gives 2.05 s.
The MI355X target of 1.33 s is outside that nominal dense eight-step
budget. At our measured 11.44 s, the denoiser accounts for about 9.75 s.
To reach 5.17 s playback while holding the remaining time constant would
require roughly 3.48 s denoising, a 2.8× change. The difference between
decoded AV readiness and finished MP4 is only about 0.13 s. Export overlaps
decode, so this difference is not a benchmark of running with export disabled.

## Repository and training leads

The public organization search found Nunchaku, DeepCompressor,
ComfyUI-nunchaku and desktop. Branch inventories and default-branch code
searches for MiniMax, VC-Attention and FourTune did not surface a production
H3 implementation. This is a search result, not evidence about private code.
The [ComfyUI request for H3](https://github.com/nunchux-ai/ComfyUI-nunchaku/issues/827)
closed through inactivity.

- [SVDQuant](https://arxiv.org/abs/2411.05007), the [MIT blog](https://hanlab.mit.edu/blog/svdquant),
  [DeepCompressor script](https://github.com/nunchux-ai/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/examples/diffusion/scripts/svdquant.sh)
  and [Nunchaku linear kernels](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/Linear.cpp)
  point to post-training quantization with high-precision outlier compensation
  and fused execution. [Nunchaku's Lightning example](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/examples/v1/qwen-image-lightning.py)
  selects a checkpoint matching the requested number of steps. The two
  problems of weight compression and step reduction are separable.
  [NVIDIA's H3 NVFP4 card](https://huggingface.co/nvidia/MiniMax-H3-NVFP4)
  specifies a T2VA-only transformer calibrated at eight locations on 50-step
  trajectories, with the other components unchanged. Eight calibration
  points do not establish an eight-step student or identify Nunchux's base.
- [FlashInfer's public VC implementation](https://github.com/flashinfer-ai/flashinfer/blob/2b6a14c203fa0d7c684905c1730648ee5d45000c/flashinfer/attention/prims_ts/variants/vc_attention/README.md)
  and [TensorRT-LLM's backend guide](https://github.com/NVIDIA/TensorRT-LLM/blob/9167941e03d4692588cf389863d86a8dc748dd9e/docs/source/features/visualgen-quantized-attention.md)
  document data-center variants. They are useful references for grouping
  and error correction. We found no drop-in Nunchux SM120 FP4 H3 engine.
  Our implementation already runs VC at all eight steps, with video
  grouping confined to the first two. Turning off grouping and replacing
  VC with a different attention implementation are different changes.
- The [company introduction](https://www.nunchux.ai/blog/building-the-frontier-of-multimodal-inference)
  points to [Sparse VideoGen](https://arxiv.org/abs/2502.01776),
  [Radial Attention](https://hanlab.mit.edu/projects/radial-attention)
  and [DeltaQuant](https://hanlab.mit.edu/projects/deltaquant).
  Sparsity is a plausible way to reduce work, but no post confirms its use
  in these runs. DeltaQuant improves activation quantization. Our [H3 tests](DELTA_FOURTUNE_VC.md)
  saw no win from the additional core path. We should keep dense VC8 as
  the quality control for any proposed token reduction.
- **The training lead** is [FourTune, section 4.1](https://arxiv.org/html/2607.05711v1).
  Several authors overlap with VC. Their FLUX.1-dev distillation experiment
  used four evaluations and [π-Flow](https://arxiv.org/abs/2510.14974),
  which queries teacher velocities along student trajectories. The
  low-bit training recipe keeps outlier stabilization separate from the
  trainable adapter. Our prior 8-to-4 endpoint pilot was a different test.
  Neither paper establishes a Nunchux H3 training recipe.

## Recommended next controlled experiment

The [SMD H3 implementation](https://github.com/zjwfufu/SMD/blob/685a4f1d595271cb4f9d3b8d2ebf71768b02b7ad/smd/methods/simplified_distill/minimax_h3.py#L103-L220)
provides a concrete path compatible with **our** student. It shares the
raw query time, warps it separately onto the video and audio schedules,
constructs the corresponding student state, and queries a frozen teacher
there. It scales video and audio errors separately. The [Pivot branch](https://github.com/zjwfufu/SMD/blob/685a4f1d595271cb4f9d3b8d2ebf71768b02b7ad/smd/methods/simplified_distill/pivot/backends/minimax_h3.py)
can model within-interval velocity variation during training. [SMD](https://arxiv.org/abs/2610.18472)
keeps the deployed architecture unchanged. SMD is independent of Nunchux.

Use the captured free student prefixes to test a few fresh native teacher
queries **at those inputs**. Check both modalities and refresh the prefixes
after updates. Measure a local target first, then replay the entire remaining
sampler and verify the prediction survives. Use a separate trainable low-rank
branch with the deployed FP4 simulation or kernels. Repack and verify latency
before accepting it. This needs native forward passes but does not need a
complete 50-step decoded movie for every query. Keep the four held-out
prompts isolated. The [observed input drift](results/early-geometry-input-gap.json)
is the reason to test this before collecting more offline clips.

The [on-policy study](ON_POLICY.md) tests that hypothesis with a
frozen native teacher, refreshed FP4 states and merged output projections.
The experiment uses our own training choices. It provides no additional
information about Nunchux's undisclosed recipe.
