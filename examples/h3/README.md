# Experimental H3 SVDQuant-style NVFP4

The [active plan](PLAN.md) tracks current work, benchmarks and recovery details.
The [pose-matched QAT report](POSE_QAT.md) covers the larger 16-block
fit, the limits of same-seed hand supervision and a masked review.
Update 16 remains opt-in for eight-step text-to-video with VC throughout.

The [motion-aware training study](STE_ROLLOUT.md) tests higher-precision
gradients with the deployed FP4 and VC kernels. Both experimental
corrections remain disabled after the video comparisons.

The [native50/PDD8/SMD8 study](STUDENT_QUALITY.md) compares two matched seeds
per scene and adds an opt-in SMD8 FP4+VC preset. It measures about 11.2–11.3 s
through MP4 on eight 5090s, versus 11.0–11.1 s for the current PDD8 control.
Native SMD improves some violin contours, but the fast path retains motion
blur; it is not promoted as a native-quality or universal ghosting repair.
The [runtime optimization report](NUNCHUX_RUNTIME.md) covers resident auxiliary
models, exact-byte peer transport and parallel decoding on eight RTX 5090s.
Its validated eight-step preset is `bash examples/h3/run_nunchux_fast.sh NEW_OUTPUT`.
The [overlap and GPU export report](OVERLAP_NVENC.md) describes the current
head-chunk communication schedule, NVENC dependency, quality checks and rollback.
The [full PDD/decoder calibration](FULL_SVDQUANT.md) extends the original
converter below with the published DeepCompressor search and refinement.
Its [matched results](FULL_SVDQUANT_RESULTS.md) show 54.69 to 49.71 seconds
to decoded AV, with a 2.19x isolated decoder speedup and explicit quality limits.
[Related-author research](AUTHOR_RESEARCH.md) separates public implementation
leads from hypotheses about Nunchux's private H3 stack.

This directory converts the four large linear modules in each MiniMax-H3
FL2VA denoiser block to NVFP4 with a BF16 low-rank branch. It reuses Nunchaku's
fused activation/low-rank and GEMM kernels. It is an experimental calibration
recipe, not an official DeepCompressor H3 integration or a reproduction of a
proprietary real-time demo. See the [measured results and limitations](RESULTS.md).

The optional [eight-step PDD path](PDD.md) adds the public distilled adapter,
dense low-bit or sparse attention, and experimental INT8/FP8 sequence-parallel
transport. The original 50-step controls below remain available.
The [eight-step results](PDD_RESULTS.md) report the faster experimental path,
including complete warmups, held-out video/audio checks and lossy-output limits.

The optional [native W6A6 path](FP6.md) uses E2M3/group-32 FP6 on RTX 5090
to replace the sensitive BF16 fallback projections, or all main projections.
It supports resident SP and packed TP2xSP4, with a separate matched FP4 control.

The implementation uses channel smoothing, rank-32 randomized SVD, E2M1
residual weights, group-16 E4M3 scales and BF16 per-output outer scales.
Calibration also sets a global activation range factor: H3's post-SwiGLU
activations can exceed the FP4 activation kernel's range without it. The
plain-FP4 control gets the same range protection, without channel smoothing
or a nonzero low-rank branch.

In the original 50-step controls, norms, AdaLN curves, embedders, token refiner,
output heads, attention, VAEs and sampling steps retain their original
precision/behavior. The runner uses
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

## Matched resident layout benchmarks

`benchmark_layout.py` compares SP1, SP2 and TP2×SP4 using the same checkpoint,
conditioning, seed, sampler and mixed-precision block selection. It runs two
warmup steps on the original 50-step sigma grid, then measures two complete
50-step clips. Run layouts sequentially with the host otherwise idle.

```sh
export NCCL_P2P_LEVEL=SYS NCCL_P2P_READ_ENABLE=1
# Tune channel count with check_block_parallel.py before full-clip measurement.
export NCCL_MIN_NCHANNELS=2 NCCL_MAX_NCHANNELS=2
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 examples/h3/benchmark_layout.py \
  --layout tp2sp4 --comfy "$COMFY" --checkpoint "$BF16" \
  --quant-dir "$RUN/fp4-r32" --conditioning "$RUN/conditioning.pt" \
  --output "$RUN/layouts/tp2sp4" --indices 3 --repeats 2 --warmup-steps 2 \
  --width 1344 --height 768 --frames 124 --steps 50
```

Use `--layout sp2`, two processes and two visible GPUs for SP2. Use
`--layout sp1` with one visible GPU and ordinary `python` for SP1. The default
BF16 blocks are 1 and 31–37; specify `--keep-bf16-blocks` to override them in
every arm consistently. JSON records include checkpoint-manifest and
conditioning hashes, NCCL settings and maximum allocated memory across ranks.

TP groups follow adjacent **visible** GPU ranks: `[0,1]`, `[2,3]`, `[4,5]`,
`[6,7]`. SP groups are `[0,2,4,6]` and `[1,3,5,7]`. Order visible GPU UUIDs to
place each TP pair within one PCIe switch. `NCCL_P2P_LEVEL=SYS` permits P2P
between switches; it does not change the rank mapping or supply NVLink.

TP partitions Q/K/V heads and the gate/up FFN channels, and sums the partial
attention and FFN output projections within each pair. For FP4 row projections,
it first sums the small FP32 low-rank states so each branch is rounded only
after its complete down projection. All main block weights
are resident and sharded across TP ranks; other model components are replicated.
The packed FP4 partitioner copies complete MMA tiles and preserves the original
quantization, smoothing and low-rank factors. It does not requantize the model.
The BF16 fallback blocks are tensor-sharded too. Output and low-rank reductions
can outweigh the reduction in cross-switch attention traffic, so select layouts
from complete clip timings rather than GPU count.

For TP validation, pass `--tp-size 2` to `check_block_parallel.py` under eight
processes. It compares a captured real block against unsharded execution.
`tests/test_shard_fp4.py` additionally checks packed-byte preservation and fused
CUDA linear outputs. TP changes accumulation order, so decoded output review
remains necessary even when these checks pass.
The optional `--layout sp8` runs a matched control for the original eight-way
sequence-parallel path.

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

## Original 50-step latency on eight PCIe RTX 5090s

The [matched layout comparison](RESULTS.md#matched-single-clip-layout-follow-up)
selected **SP8**, with a 352.6-second median for the 1344x768, 124-frame,
50-step workload. TP2 x SP4 used less memory but took 398.8 seconds. These
are warmed denoising times and exclude loading, text encoding and decoding.

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NCCL_P2P_LEVEL=SYS NCCL_P2P_READ_ENABLE=1 \
NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1 \
torchrun --standalone --nproc-per-node=8 examples/h3/benchmark_layout.py \
  --layout sp8 --comfy "$COMFY" --checkpoint "$BF16" \
  --quant-dir "$RUN/fp4-r32" --conditioning "$RUN/conditioning.pt" \
  --output "$RUN/low-latency" --indices 3,4 --repeats 1 --warmup-steps 2 \
  --width 1344 --height 768 --frames 124 --steps 50
```

The original 50-step path has substantial same-seed variation between repetitions,
including on SP1. Use decoded video/audio review; do not treat fixed seeds
as a guarantee of numerical reproducibility.
