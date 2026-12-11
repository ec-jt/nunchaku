# Experimental H3 SVDQuant-style NVFP4

This directory converts the four large linear modules in each MiniMax-H3
FL2VA denoiser block to NVFP4 with a BF16 low-rank branch. It reuses Nunchaku's
fused activation/low-rank and GEMM kernels. It is an experimental calibration
recipe, not an official DeepCompressor H3 integration or a reproduction of a
proprietary real-time demo. See the [measured results and limitations](RESULTS.md).

The implementation uses channel smoothing, rank-32 randomized SVD, E2M1
residual weights, group-16 E4M3 scales and BF16 per-output outer scales.
Calibration also sets a global activation range factor: H3's post-SwiGLU
activations can exceed the FP4 activation kernel's range without it. The
plain-FP4 control gets the same range protection, without channel smoothing
or a nonzero low-rank branch.

Norms, AdaLN curves, embedders, token refiner, output heads, attention, VAEs,
and sampling steps retain their original precision/behavior. The runner uses
the native ComfyUI H3 implementation with an explicit SwiGLU boundary in both
arms and independent Euler updates on the video/audio sigma grids (shifts
12 and 3). The default is 50 steps and CFG 1.

## Sources and environment

- Nunchaku base: `302e0e97024ebd68688fe890e5df83731edf7b54`.
- ComfyUI: `9e5ee761936faf42fea4fe90de5021e26c26caba`.
- BF16 source: `Comfy-Org/MiniMax-H3`, revision
  `4b53a35191437de05370da548e59aeabe2a5a09a`, file
  `diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors`.
- Source SHA-256:
  `a32572fb90b5508b201ec7c2eddcc184b13ddfd3c6f6d2cf06a0b46535d541b4`.
- Development environment: Python 3.10, PyTorch 2.11.0+cu130,
  torchvision 0.26.0, torchaudio 2.11.0, CUDA compiler 13.3, RTX 5090.

Use a separate virtual environment and install the pinned ComfyUI requirements.
Activate it before building so that its `ninja` executable is on `PATH`:

```sh
source /path/to/venv/bin/activate
export CUDA_HOME=/usr/local/cuda
export MAX_JOBS=8
export NUNCHAKU_INSTALL_MODE=FAST
python -m pip install -e . --no-build-isolation
python -m pip install pytest av safetensors
python -m pytest -q tests/test_svdq_fp4.py
```

All commands below run from the Nunchaku checkout. Set `COMFY`, `BF16`,
`ENCODER`, `VIDEO_VAE`, `AUDIO_VAE`, and `RUN` to your local paths. Model
weights are not included in this repository.

## Calibration and block comparison

```sh
python examples/h3/prepare_conditioning.py --comfy "$COMFY" \
  --encoder "$ENCODER" --output "$RUN/conditioning.pt"

CUDA_VISIBLE_DEVICES=0,2 python examples/h3/runtime.py calibrate \
  --comfy "$COMFY" --checkpoint "$BF16" \
  --conditioning "$RUN/conditioning.pt" --output "$RUN/calibration"

CUDA_VISIBLE_DEVICES=1 python examples/h3/compare_blocks.py \
  --comfy "$COMFY" --checkpoint "$BF16" \
  --calibration "$RUN/calibration" --output "$RUN/blocks.json"
```

Calibration uses three prompts at 512x288, 39 frames and 50 steps, capturing
steps 0, 25 and 49. Two other prompts are held out. This is a small exploratory
calibration set; its coverage is not a production-quality claim. Block checks
compare plain FP4, channel-smoothed FP4 and rank-32 SVD-style FP4 on identical
captured BF16 inputs. `--cases` can point at separate held-out captures.

## Convert and generate

```sh
python examples/h3/convert.py --checkpoint "$BF16" \
  --stats "$RUN/calibration/activation-max.pt" --output "$RUN/fp4-r32"
python examples/h3/convert.py --checkpoint "$BF16" \
  --stats "$RUN/calibration/activation-max.pt" --output "$RUN/fp4-r32" --assemble

python examples/h3/runtime.py generate --comfy "$COMFY" --checkpoint "$BF16" \
  --quant-dir "$RUN/fp4-r32" --conditioning "$RUN/conditioning.pt" \
  --output "$RUN/fp4-heldout" --devices 0 --indices 3,4 \
  --width 1344 --height 768 --frames 124 --steps 50
```

Conversion supports disjoint GPU workers via `--worker I --workers N`.
Wait for all workers to finish before `--assemble`. The assembled directory
contains the unquantized tensors as well as each packed block; generation
does not need to load the original BF16 tensors when `--quant-dir` is set.
For the sensitive-block ablation, add
`--keep-bf16-blocks 1,31,32,33,34,35,36,37`; that option also requires the
original BF16 checkpoint and increases per-GPU memory.

For a BF16 reference, omit `--quant-dir` and use two GPUs for layer placement.
This is a capacity solution, not a parallel throughput baseline. Add
`--capture-blocks` to capture block inputs for matched full-resolution tests.
`--capture-indices` selects additional blocks.

## Sequence parallelism

```sh
torchrun --standalone --nproc-per-node=2 examples/h3/check_sequence_parallel.py \
  --comfy "$COMFY"

torchrun --standalone --nproc-per-node=8 examples/h3/runtime.py generate \
  --sequence-parallel --comfy "$COMFY" --checkpoint "$BF16" \
  --quant-dir "$RUN/fp4-r32" --conditioning "$RUN/conditioning.pt" \
  --output "$RUN/fp4-sp8" --indices 3,4 \
  --width 1344 --height 768 --frames 124 --steps 50
```

The experimental sequence-parallel implementation exchanges token and head
dimensions with two all-to-all operations per attention layer. It removes
padding from keys/values before softmax. Each GPU holds the full quantized
model. PCIe communication and BF16 attention can dominate after GEMMs are
accelerated; no real-time performance is implied. Distributed workers use
one CPU thread each by default (`--cpu-threads` overrides this).

`check_block_parallel.py` compares a captured block with its single-GPU
execution. Add `--benchmark-output DIR` to collect warm, synchronized timings
and per-rank CUDA profiles. Run these measurements with no other GPU jobs.
Floating-point changes in attention and GEMM tiling mean different parallel
layouts are not bit-identical; compare final decoded clips as well.

## Decode and compare

```sh
python examples/h3/decode.py --comfy "$COMFY" \
  --sample "$RUN/fp4-sp8/sample-3.pt" --video-vae "$VIDEO_VAE" \
  --audio-vae "$AUDIO_VAE" --output "$RUN/fp4-preview"
```

Decode the BF16 sample identically, then use `compare_outputs.py` for paired
latent RMSE, video PSNR/SSIM and raw-audio differences. The script rejects
mismatched prompts, seeds, steps, shapes or sampler settings. Review the MP4
with sound as well: similarity to one BF16 sample is not an absolute quality
score. Denoising timings exclude model loading, text encoding and VAE decoding;
decode timings are reported separately. Capturing activations adds overhead.

## NVIDIA NVFP4 checkpoint

[NVIDIA's H3 NVFP4 model](https://huggingface.co/nvidia/MiniMax-H3-NVFP4)
uses ModelOpt with GPTQ and calibrated scales, and retains blocks 1 and 31-37
in BF16. It is the T2VA variant, with the full AdaLN branches, rather than the
pruned FL2VA source used here. Its public recipe is useful for sensitivity
checks, but its weights are not a drop-in SVDQuant checkpoint. Its published
metrics and this experiment's metrics should not be compared as matched runs.
