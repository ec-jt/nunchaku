# Full SVDQuant calibration for H3 PDD and its video decoder

This integration runs the published DeepCompressor smoothing search and
iterative low-rank calibration on the eight-step PDD denoiser and the original
36-block video decoder. Inference uses Nunchaku's existing native NVFP4 kernels.
The audio decoder, attention precision, sampler and output dimensions are
unchanged by this integration.

The completed [paired benchmark and quality report](FULL_SVDQUANT_RESULTS.md)
records the measured benefit and the unresolved FP4 repeatability limitation.

## Recipe and scope

- DeepCompressor revision: `69f3473f5e1c1504bae35cc50c7858ef900a9b17`.
- E2M1 FP4 residual weights and dynamic activations, group-16 E4M3 scales.
- Rank-32 higher-precision correction; the fixed PDD adapter is merged before
  calibration, rather than appended to the correction branch at inference.
- Published 20-grid smoothing configuration (`alpha=0.5`, `beta=-2`), producing
  39 candidate exponent pairs including no smoothing. The low-rank branch is
  included when scoring smoothing candidates.
- Layer-output error objective, squared error, up to 100 alternating
  low-rank/residual-quantization iterations with early stopping.
- QKV candidates are evaluated through Q/K normalization, their captured RoPE,
  dense attention and the output projection. Other projections use their
  linear outputs. H3 and VAE QKV packing conventions are handled separately.
- The default recipe's manual weight range ratio is 1.0; no GPTQ or additional
  clipping search is silently enabled.
- Every denoiser block's four main projections is covered: 200 layers. Every
  decoder block's four main projections is covered: 144 layers. Boundary
  projections, normalization, modulation, embeddings and decoder convolutions
  retain their original precision.

The algorithm is the published calibration procedure adapted to H3, not the
private Nunchux optimizer. This does not claim identical FLUX dataset coverage:
the engineering calibration uses three designated training prompts, all eight
PDD steps, and 256 sampled rows per invocation at 1344×768/124 frames. Some MLP
modules run more than once per step; manifests record the actual invocation
counts. Activation maxima are collected over all rows. Decoder captures cover
eight tile invocations per prompt, using one sequence from each batched tile
group. Held-out prompts 3 and 4 never enter calibration.

## Numerical implementation details

DeepCompressor's full FP64 SVD is slow on consumer GPUs. The default adapter
obtains the leading singular factors from the smaller FP64 Gram matrix's full
symmetric eigendecomposition. It uses all weight entries and no randomized
projection. Tests compare the reconstructed leading subspace with full FP64
SVD for tall and wide matrices. The original economy-SVD route remains
available through `calibrate_linear(..., decomposition="svd")`. Normal
equations are used only for the leading subspace, not tiny singular values.

H3's large post-SwiGLU activations also need an equivalent power-of-two input
scaling to keep dynamic E4M3 scales in range. This is applied before calibration
and folded into the stored smoothing and correction factors. The scaler and
all selected parameters are recorded per layer.

The upstream simulator and Nunchaku runtime round activation scales in
different orders. The published simulator is retained for calibration. Each
converted layer separately records its simulator disagreement, its error
against the original linear, and its agreement with an independent reference
for the native kernel's arithmetic. Conversion rejects non-finite outputs or
more than 3% disagreement with the native reference. This threshold verifies
packing/runtime agreement; it is not a perceptual-quality acceptance threshold.

The global weight scale is stored explicitly in each layer's JSON metadata and
restored as the kernel's accumulator `alpha`. It must run before the FP16
conversion: storing it only in the later channel-scale stage can overflow.
The loader folds uniform channel scales from early calibration checkpoints
into this accumulator scale. Runtime manifests enforce complete projection coverage and matching PDD
adapter identity. The overlay is applied after the remaining PDD components
are constructed, preventing the main projections' adapter from being applied
twice.

The decoder uses `DecoderLinear.comfy_force_forward` to route ComfyUI's fused
input-activation dispatcher into the quantized module. Its `weight` property
exposes packed storage only for dispatcher type checks. Decoder benchmarking
counts forward calls and rejects a run unless every calibrated module executes.

## Reproduction on server37

Use the existing CUDA 13.3 / Torch 2.11 environment and pinned ComfyUI checkout.
The offline calibrator additionally requires the pinned DeepCompressor source
on `PYTHONPATH` and `omniconfig==0.1.10`. Put the environment's `bin` directory
on `PATH` for its existing Ninja installation. The adapter handles the pinned
source's Python 3.10 `typing.Self` compatibility issue. No Torch replacement is
needed. Set `TORCH_CUDA_ARCH_LIST=12.0` consistently for the calibration extension.

1. Run `capture_svdquant.py --stage dit` with the BF16 checkpoint, PDD adapter,
   original time embedder and calibration conditioning. It uses two GPUs for
   resident layer placement and saves full-resolution teacher latents.
1. Run the same command with `--stage decoder` and the original FP16 video VAE.
   Wait for both stage manifests before starting final calibration.
1. Run `calibrate_svdquant.py --stage dit` with the denoiser checkpoint,
   `--pdd-adapter`, `--calibration .../calibration/dit` and a new output directory.
   Independent workers use `--worker N --workers 8` and one visible GPU each.
1. Repeat for `--stage decoder`, using the video VAE checkpoint and decoder
   captures. The decoder does not take a PDD adapter argument.
1. Run each conversion command with `--assemble` after all workers finish.
   Assembly requires every expected projection. Resume checks capture hashes
   and rank to prevent mixing calibration data.
1. With all calibration jobs stopped, run
   `bash examples/h3/run_svdquant_comparison.sh baseline OUTPUT_BASELINE`, then
   the same script with `calibrated OUTPUT_CALIBRATED`. These perform fresh
   text encoding, SP8 denoising, both decoders and MP4 export. Each prompt has
   three requests after an eight-step DiT warmup; omit its first full request
   when calculating warm medians.
1. Run `benchmark_svdquant_decoder.py` on identical held-out latent files for
   an isolated decoder comparison. Decode fresh pipeline samples with
   `decode.py`, optionally adding `--svdq-decoder`, for paired quality review.

The comparison keeps 1344×768, 124 frames, eight PDD evaluations, CFG 1,
Sol-first-six/dense-INT8-last-two attention, packed INT8 transport, SYS peer
reads and one NCCL channel. Loading is reported separately from warm requests;
transfers within each request remain timed. GPU clock and power limits are
not changed. End-to-end results and remaining quality limits must be reported
alongside the code; lower calibration error alone is not proof of better video.
