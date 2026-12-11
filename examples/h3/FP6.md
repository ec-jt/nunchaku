# Native W6A6 H3 on RTX 5090

This experimental path replaces selected H3 denoising projections with native
E2M3 FP6 weights and activations, groups of 32, and E8M0 scales. It extends the
[eight-step PDD experiment](PDD.md). The existing FP4 path remains available.
See the [matched measurements and quality checks](FP6_RESULTS.md).

The numerical recipe follows the public
[DeepCompressor MXFP6 proposal](https://github.com/nunchux-ai/deepcompressor/pull/59/files),
including its rounded-maximum exponent selection. That proposal uses fake
quantization. This implementation adds packed CUDA quantization and native
CUTLASS SM120 GEMMs. It does not reproduce Nunchux's unpublished H3 optimizer
or establish the precision policy used by its commercial service.

## Arithmetic and scope

- Weights and dynamic activations use E2M3 with a shared E8M0 scale per 32 values.
  Four six-bit values occupy three bytes. CUTLASS's physical scale layout is
  preserved in checkpoints and TP shards.
- Channel smoothing uses the existing activation maxima and alpha 0.5. The
  calibration remains the small original 50-step dataset, not a new production
  PDD calibration set.
- The PDD update is merged into each projection in FP32, rounded to BF16, then
  smoothed and quantized. It is not added twice during inference.
- Rank zero eliminates the correction branch. Optional rank-32 conversion
  retains an SVD correction in BF16; tensor parallel currently requires rank zero.
- The native GEMM accumulates in FP32 and returns BF16 activation boundaries.
  Bias, norms, nonlinearities, time conditioning, output heads, the token refiner
  and VAEs retain their original arithmetic. Removing the large BF16 fallback
  projections does **not** make the complete pipeline FP6.
- No BF16-dequantized matrix multiplication or silent kernel fallback is used
  for an `MXFP6Linear`. The disassembly contains
  `QMMA.SF.16832.F32.E2M3.E2M3.E8` instructions.

The hybrid configuration replaces all four projections in blocks
`1,31,32,33,34,35,36,37`: 32 FP6 projections plus 168 existing FP4 projections.
The all-FP6 configuration replaces all 200 main projections. Both remove every
large BF16 fallback in the main denoising blocks. Models remain resident.

The existing FP4 projections retain rank-32 SVD corrections and separate PDD
low-rank updates. All-FP6 folds those updates and can remove the correction
branch. Its comparison therefore includes the adapter representation change,
not only a bit-width change. The hybrid replaces projections whose BF16
baseline already had the PDD update merged.

## Build and convert

Use the same pinned ComfyUI, model, PDD adapter and conditioning as in `PDD.md`.
The tested environment is PyTorch 2.11/cu130 with CUDA compiler 13.3 and SM120.
Ninja and a host C++ compiler must be available on `PATH`. The extension builds
on first use; no package installation or download occurs at import time.

```sh
export H3_FP6_CUTLASS="$RUN/CUTLASS"
git clone https://github.com/NVIDIA/cutlass.git "$H3_FP6_CUTLASS"
git -C "$H3_FP6_CUTLASS" checkout 4c307811cae344367ea98073ae871383bc20cc75
export MAX_JOBS=2

python examples/h3/convert_fp6.py \
  --checkpoint "$BF16" --stats "$RUN/activation-max.pt" \
  --pdd-adapter "$RUN/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors" \
  --output "$RUN/fp6-pdd-r0" --rank 0
python examples/h3/convert_fp6.py \
  --checkpoint "$BF16" --stats "$RUN/activation-max.pt" \
  --pdd-adapter "$RUN/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors" \
  --output "$RUN/fp6-pdd-r0" --rank 0 --assemble
```

`--worker i --workers 8` assigns disjoint blocks to eight conversion processes;
select one physical GPU per worker with `CUDA_VISIBLE_DEVICES`. Wait for all
workers before assembling. The manifest records source, calibration, adapter
and packed-block hashes. Conversion is outside timed inference.

## Matched benchmark

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NCCL_P2P_LEVEL=SYS NCCL_P2P_READ_ENABLE=1 \
NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1 \
torchrun --standalone --nproc-per-node=8 examples/h3/benchmark_layout.py \
  --layout sp8 --comfy "$COMFY" --checkpoint "$BF16" \
  --quant-dir "$RUN/fp4-r32" --conditioning "$RUN/conditioning.pt" \
  --pdd-adapter "$RUN/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors" \
  --pdd-time-embedder "$RUN/pdd/time_embedder.safetensors" \
  --fp6-dir "$RUN/fp6-pdd-r0" --fp6-blocks 1,31,32,33,34,35,36,37 \
  --fp6-variant 1 --attention sol --transport int8_packed --steps 8 \
  --indices 3,4 --repeats 3 --warmup-steps 8 \
  --width 1344 --height 768 --frames 124 --output "$RUN/fp6-hybrid-sp8"
```

Omit the three `--fp6-*` flags for the unchanged FP4/BF16 control. Use
`--fp6-blocks all` for all 200 projections. SP1/SP2/SP4 require 1/2/4 processes;
TP2xSP4 requires eight and `--layout tp2sp4`. Adjacent TP ranks must follow the
physical same-switch GPU pairs. The benchmark records precision counts,
remaining fallback blocks, source hashes, peak memory and NCCL settings.

Timings cover denoising only, after a full eight-step warmup. Text encoding,
refinement, model loading, VAE decoding and MP4 encoding are excluded. Decode
identical seeds with `decode.py`, then use `compare_outputs.py` against both the
FP4 path and the paired eight-step BF16 reference. Similarity metrics are not
absolute video/audio quality scores.

For captured-input projection measurements, add `--capture-linear-inputs` to
the FP4 control and run `benchmark_fp6_linears.py`. It compares BF16, existing
FP4, and cooperative/ping-pong FP6 schedules, including dynamic activation
quantization. The independent reference quantizer and decoder are validation
tools and are never called by timed model inference.

```sh
python -m pytest -q tests/test_mxfp6.py tests/test_svdq_fp4.py \
  tests/test_shard_fp4.py tests/test_h3_pdd.py
```

Tests cover midpoint rounding, zero groups, padding, large dynamic ranges,
native arithmetic, non-default CUDA streams, repeatability, optional SVD,
checkpoint round trips and packed TP row/column selection.
