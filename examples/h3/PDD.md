# Eight-step H3 with SVDQuant-style FP4

This experiment combines the released Alibaba PAI FL2VA Parallel Decoding
Distillation adapter with the existing H3 FP4 conversion. The November 30
revision of [VC-Attention](https://arxiv.org/html/2609.15810) explicitly uses
this eight-step adapter for its H3 experiments. This is a reproducible public
component of the speed stack; it is not a reproduction of Nunchux's private
optimizer or attention kernel, nor evidence of their laptop demo's exact recipe.

The [measured results](PDD_RESULTS.md) include full-resolution layout comparisons,
warm repeats, paired BF16 references and the quality limitations.

## Model conversion

`prepare_pdd.py` downloads the pinned adapter and four original time-embedding
tensors. HTTP byte ranges avoid downloading an entire base-model shard.

```sh
python examples/h3/prepare_pdd.py --output "$RUN/pdd"
```

Sources:

- `alibaba-pai/MiniMax-H3-Acc-LoRAs`, revision
  `335001fb9e5455d68a0caa18ec2e319072150328`,
  `MiniMax-H3-FL2VA-Acc-8Step.safetensors`.
- Original time embedder: `MiniMaxAI/MiniMax-H3`, revision
  `12253298adb81e36757eabebb81d2ba1c0cc70cc`,
  `FL2VA/transformer/model-00001-of-00013.safetensors`.

`pdd.py` consumes all 728 adapter tensors. Its rank-64 updates join the fused
BF16 low-rank branch of each FP4 linear; packed FP4 weights and scales stay
unchanged. Q/K/V have separate adapter factors, so the fused QKV rank becomes
224 (32 + 3 x 64); the other three FP4 projections use rank 96. The eight
sensitive BF16 blocks and token refiner receive merged BF16 updates.

Diffusers packs SwiGLU as `[value, gate]`; the native H3 implementation packs
`[gate, value]`. Adapter output rows are reordered accordingly. AdaLN updates
consume the original SiLU time embedding, in the adapter's BF16 arithmetic,
while the base projection continues using its compressed eight-coordinate
curve. The final head banks are stored in ComfyUI's base-plus-offset form.

The sampler groups four intervals of the trained 32-interval head bank per
evaluation. Video and audio use their separate shifted grids (12 and 3),
with duration-weighted head fusion. There are eight actual model evaluations;
this is not an unmodified 50-step model simply stopped after eight iterations.

## Attention and communication

`benchmark_layout.py` accepts:

- `--attention bf16`: original dense attention.
- `--attention int8`: comfy-kitchen's dense INT8 attention.
- `--attention sol`: Sol sparse attention for the first six evaluations,
  dense INT8 for the final two. All text/audio prefix blocks and prefix queries
  remain exact; unselected visual blocks contribute a pooled softmax tail.
  `--sol-tau` and `--sol-end-step` control this experimental policy.
- `--attention sage3`: public SageAttention3 NVFP4 attention.
- `--attention sage3-hybrid`: INT8 first/last evaluations, SageAttention3 between.

Only the 50 main denoising blocks change attention. The text refiner retains
its native backend. Missing kernels raise an error instead of silently falling
back to a different implementation.

The tested environment uses comfy-kitchen 0.2.43 for INT8 and Sol. To build
SageAttention3 in the same virtual environment:

```sh
git clone https://github.com/thu-ml/SageAttention.git "$RUN/SageAttention"
git -C "$RUN/SageAttention" checkout eed55afe8c3213a2e32a7d6aec150fd79d6e49f5
python examples/h3/build_sage3.py --source "$RUN/SageAttention"
```

The helper applies a local include overlay for the tested PyTorch 2.11 /
CUDA 13.3 host-compiler issue and records the source/header/dependency versions.
It does not modify the installed PyTorch headers or upgrade its dependencies.

`--transport int8` compresses SP all-to-all payloads using per-token/head
symmetric INT8 scales. `--transport fp8` uses E4M3 at the same payload size.
NCCL transfers packed bytes plus FP32 scales; attention and linears
receive reconstructed BF16 tensors. This halves the main payload but adds scale
exchanges and quantization work. It is lossy and must be evaluated separately
from the default `--transport bf16`. TP reductions remain in their original
precision. No block or layer streaming is used.

`--transport int8_packed` combines data and scale bytes into a single packet
per destination, with each destination starting at a 256-byte boundary.
It uses the same quantizer as `int8` but restores two
all-to-all calls per attention layer instead of four. The distributed routing
check compares both versions bitwise with quantization after a BF16 exchange,
including zero rows and different source-rank values:

```sh
torchrun --standalone --nproc-per-node=8 examples/h3/check_transport.py
```

The initial E4M3 transport experiment measured 2.49% relative error on the
captured block-0 comparison and failed its unchanged 2% check. Per-token INT8
reduced that to 2.08%, also above the legacy criterion. Neither is described as
near-lossless. The explicit `--measure-only` mode reports the error and the
legacy pass/fail result without enforcing it; default strict behavior is
unchanged. Final selection evaluates decoded clips and favors INT8 over E4M3
for transport fidelity.

## Run

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NCCL_P2P_LEVEL=SYS NCCL_P2P_READ_ENABLE=1 \
NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1 \
torchrun --standalone --nproc-per-node=8 examples/h3/benchmark_layout.py \
  --layout sp8 --comfy "$COMFY" --checkpoint "$BF16" \
  --quant-dir "$RUN/fp4-r32" --conditioning "$RUN/conditioning.pt" \
  --pdd-adapter "$RUN/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors" \
  --pdd-time-embedder "$RUN/pdd/time_embedder.safetensors" \
  --attention sol --transport int8_packed --steps 8 \
  --indices 3,4 --repeats 2 --warmup-steps 8 \
  --width 1344 --height 768 --frames 124 --output "$RUN/pdd-sp8-sol"
```

SP1 uses one process, SP2 two, SP4 four, and SP8 / TP2xSP4 eight.
All layouts must be measured sequentially. Final comparisons warm the complete
eight-step schedule before timed repeats so that a late attention backend is
also warmed. Timings exclude model loading, text encoding/refinement and VAE
decoding. The adapter and original time-embedding hashes are recorded in each
sample alongside the base quantization and conditioning hashes.

For a BF16 eight-step reference, use `runtime.py generate`, omit `--quant-dir`,
and pass both PDD arguments, `--steps 8`, and `--devices 0,1`. Decode it and the
FP4 candidate identically, then run `compare_outputs.py`. These differences
measure similarity to the distilled BF16 reference, not similarity to the old
50-step model or an absolute perceptual quality score.

The original SVDQuant-style conversion remains calibrated on the small
50-step base-model dataset. No claim of production calibration coverage or
bitwise repeatability is made. Full video, stereo audio, dialogue and repeat
variation must be checked before selecting an experimental configuration.

## Verification

`tests/test_h3_pdd.py` checks SwiGLU ordering, independent original/compressed
AdaLN inputs, duration-weighted head fusion on both stream grids, and the CUDA
rank-224 fused adapter against explicit linear algebra. The FP4 test also
verifies that packed residual bytes are unchanged.

```sh
python -m pytest -q tests/test_svdq_fp4.py tests/test_shard_fp4.py tests/test_h3_pdd.py
```
