# FLUX SVDQuant implementation and branch audit — 2026-12-12

There are concrete calibration and fusion techniques to port. Our current H3
path uses Nunchaku's fused SVDQuant linear kernels, but its converter does not
implement the full published DeepCompressor calibration recipe. The public
branch audit did not reveal the private Nunchux H3 engine.

This is source research, not a new GPU benchmark. Performance budgets below
come from [our completed pipeline profile](PIPELINE_PROFILE.md). Community PR
benchmarks are explicitly identified and have not been reproduced on H3.

## How FLUX is quantized

The [published default recipe](https://github.com/nunchux-ai/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/examples/diffusion/configs/svdquant/__default__.yaml)
configures layer-output-error smoothing with grid search, a rank-32 branch,
and up to 100 low-rank calibration iterations with early stopping. The
[smoothing configuration implementation](https://github.com/nunchux-ai/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/deepcompressor/calib/config/smooth.py)
shows that `alpha: 0.5` under this grid-search strategy is not a fixed exponent:
with `beta: -2` and 20 grids, it considers no smoothing plus activation-only
and complementary activation/weight exponent candidates.

The [low-rank calibrator](https://github.com/nunchux-ai/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/deepcompressor/calib/lowrank.py)
alternates a low-rank approximation of `W - quantized_residual` with
requantization of `W - low_rank_weight`. It selects the candidate by the
configured error objective. This is materially different from a single SVD
followed by one residual quantization.

The [diffusion calibration integration](https://github.com/nunchux-ai/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/deepcompressor/app/diffusion/quant/weight.py)
can share the low-rank input branch across Q/K/V and evaluate their effect
through the attention module, or a containing parallel block, rather than
judging only reconstructed weight error. It passes cached activation inputs
and an input quantizer into calibration.

The [NVFP4 configuration](https://github.com/nunchux-ai/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/examples/diffusion/configs/svdquant/nvfp4.yaml)
uses E2M1 FP4 weights and dynamic activations with group-16 E4M3 scales.
Not every operation is FP4: the recipe has separate weight-only treatment for
modulation projections and excludes several boundary operations. The
[FLUX model configuration](https://github.com/nunchux-ai/deepcompressor/blob/69f3473f5e1c1504bae35cc50c7858ef900a9b17/examples/diffusion/configs/model/flux.1-dev.yaml)
lists these exclusions. The converter also emits an unquantized-layers file.

Our [converter](../../nunchaku/quantization/svdq_fp4.py) instead uses fixed
alpha-0.5 smoothing, activation maxima and one randomized SVD. Its own
docstring identifies it as a small experimental implementation. Existing
calibration still comes from the earlier 50-step model, while inference now
uses the eight-step PDD model. Consequently, our FP4 results are not a test of
the complete published FLUX calibration method.

**Actionable experiment:** collect representative inputs from the actual
PDD model and schedule, implement output-error smoothing and iterative
low-rank/residual calibration, and first evaluate the sensitive blocks 1 and
31–37 on held-out prompts. Compare against the existing native FP6 layers.
There is no evidence yet that this will make every sensitive layer acceptable
in FP4.

A second arm should merge the fixed PDD adapter before calibration. Today its
separate factors enlarge the FP4 QKV branch to rank 224 and other branches to
rank 96. Recalibrating the merged target could use a smaller correction branch;
simply truncating the existing factors is not equivalent. The current fused
adapter path already uses Nunchaku's supported low-rank mechanism.

## How FLUX runs efficiently

The [linear implementation](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/nunchaku/models/linear.py)
fuses activation quantization with the low-rank down projection, and the
low-bit GEMM with the low-rank up projection. **H3 already uses both fusions.**

The [fused operators](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/nunchaku/ops/fused.py)
add two useful patterns:

- QKV GEMM epilogues perform Q/K RMS normalization, RoPE and attention output
  packing. H3 needs adaptation for its split-half RoPE, normalization settings,
  distinct hidden/QKV widths and distributed transport layout.
- The GELU MLP passes quantized activations and the next low-rank intermediate
  directly between its GEMMs. The implementation has input quantization and
  two GEMM calls; its docstring's description of the entire MLP as one kernel
  is not literal. H3 uses SwiGLU, so this GELU epilogue is not a drop-in.

The [C++ offload helper](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/Module.h)
overlaps layer compute and next-layer loading on separate streams. Our DiT is
already resident, so adding layer streaming would not address its bottleneck.
Our remaining staging cost is the encoder/decoder placement between stages.
H3 denoising also already fits on one 5090; the tested single-GPU layouts were
slower than SP8 at this resolution. Smaller weights alone do not resolve that.

## Public branch audit

GitHub's branch listings returned eight upstream branches. The user's fork
contains those same eight heads plus our three H3 development branches.
Comparisons below use upstream main `302e0e97024ebd68688fe890e5df83731edf7b54`.

| Upstream branch        | Ahead / behind main | Finding                                                       |
| ---------------------- | ------------------: | ------------------------------------------------------------- |
| `main`                 |               0 / 0 | Public FLUX, Qwen, SANA and associated kernels                |
| `chore/python_abi`     |              0 / 11 | Already incorporated                                          |
| `chore/torch2.10-fix`  |              1 / 17 | Build/workflow changes                                        |
| `docs/links`           |               1 / 1 | Documentation/link changes                                    |
| `feat/demo-log`        |             0 / 112 | Already incorporated                                          |
| `feat/fp16`            |              0 / 36 | Already incorporated; no newer hidden FP16 engine             |
| `fix/qwen-image-speed` |               1 / 3 | Only call `empty_cache()` when offloading                     |
| `flexible_block_num`   |             1 / 206 | Configurable FLUX block count; not trained model distillation |

Sources: [upstream branches](https://github.com/nunchux-ai/nunchaku/branches),
[fork branches](https://github.com/ec-jt/nunchaku/branches),
[Qwen speed fix](https://github.com/nunchux-ai/nunchaku/commit/658959c4df35c11b176f31b6a66c1150ef057b3a).
No H3 backend or native FP6/VC-Attention implementation appeared in the inspected
upstream main tree and branch changes. This says nothing about private code.

DeepCompressor's canonical repository is now `nunchux-ai/deepcompressor`.
Its `main` and `deepcompressor-v0.2.0` point to `69f3473f5e1c1504bae35cc50c7858ef900a9b17`.
`deepcompressor-v0.3.0` at `502b18e74a3b8d7c5fdd361cae225f642588b31f`
is one commit ahead: quantizer/data changes, generalized group shapes,
SDXL/convolution recipes and an MXFP4 config. The branch diff does not add an
H3 calibration adapter. `lmquant-v0.0.0` is the remaining historical branch.
[Branch comparison](https://github.com/nunchux-ai/deepcompressor/compare/69f3473f5e1c1504bae35cc50c7858ef900a9b17...502b18e74a3b8d7c5fdd361cae225f642588b31f).

## Leads in open PR branches

These are unmerged proposals, not released H3 features. All 27 open upstream
PRs were enumerated; the following are the relevant leads.

| PR / source branch                                                                                   | Concrete lead                                                                                                                               | Applicability to H3                                                                                                                                                                               |
| ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [#960](https://github.com/nunchux-ai/nunchaku/pull/960), `Bluear7878:flux3-elementwise-kernels`      | Python bindings for existing SwiGLU, normalization, modulation and residual kernels; avoids redundant token-expanded modulation projections | Useful porting examples. SwiGLU is still between two linear calls, not a complete fused FP4 SwiGLU GEMM epilogue. Author reports 124.4 → 107.3 ms per FLUX.3 step on a 4090; not our measurement. |
| [#959](https://github.com/nunchux-ai/nunchaku/pull/959), `Bluear7878:flux3-support`                  | A recent Python SVDQuant model integration and QKV/RoPE handling                                                                            | Useful model-port pattern; #960 includes this prerequisite.                                                                                                                                       |
| [#927](https://github.com/nunchux-ai/nunchaku/pull/927), `tonera:feat/qwen_encoder_nunchaku`         | Quantized Qwen2.5-VL and Qwen3 encoder runtimes, metadata dispatch and transfer utilities                                                   | Potential residency lead. It does not claim Qwen3-VL support, which our encoder needs; existing encoder is already quantized. Compatibility and memory savings need measurement.                  |
| [#926](https://github.com/nunchux-ai/nunchaku/pull/926), `tonera:feat/flux2-klein_nunchaku`          | FLUX.2 Python runtime and transfer helpers                                                                                                  | Additional porting reference; no demonstrated H3 speedup.                                                                                                                                         |
| [#820](https://github.com/nunchux-ai/nunchaku/pull/820), `lantudou:deterministic`                    | Replaces floating-point atomic low-rank reductions with fixed-point integer reductions                                                      | Direct diagnostic lead for our FP4 repeat variation. It does not prove the cause of our large final latent differences. Fixed-point range/rounding must be checked on H3 before adoption.         |
| [#918](https://github.com/nunchux-ai/nunchaku/pull/918), `Bluear7878:fbcache_fix`                    | First-block residual caching for HunyuanVideo                                                                                               | Skipping blocks could also skip their SP collectives. Reported 3.18× uses 50 steps and CPU offload; it cannot be extrapolated to our eight-step resident PDD model.                               |
| [#944](https://github.com/nunchux-ai/nunchaku/pull/944), `danielwoz:fix-int32-overflow-w4a4-large-m` | Promotes large matrix offsets and size checks to int64                                                                                      | Correctness audit for large-token/video shapes, not an identified latency improvement or confirmed cause of our results.                                                                          |

Reviewed PR head pins: #960 `f36ee9b875a7bdae79721e4b48a6669be521434c`,
#959 `d790a87c4653ab195d62aed55b9468d1732596f4`,
#927 `d8720e5631edc68850dad5b46343d7c68e97e019`,
#926 `0c8379d10b4b9017928d02fd0fdb2c26b991a8b6`,
#820 `3713fa963503a5f236c4ec99b4d97cb38fc1e631`,
#918 `56b207a8875e37f8ad6be5567ae10a0389f61033`,
#944 `20e7bf797adc51a9b65661216664da1108204cd3`.

## Priorities against the measured pipeline

| Work                                |       Existing measured budget | Next experiment                                                                                                                                                |
| ----------------------------------- | -----------------------------: | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Video decoder FP16 GEMMs            | 10.565 s within ~14 s decoding | Apply calibrated SVDQuant/FP6 to the decoder's own linears; validate pixels, motion and audio alignment. Parallel independent tiles are a separate candidate.  |
| Text encoding and component staging | ~10.482 s in complete requests | Reduce auxiliary-model residency/transfers; assess the Qwen PR only after checking encoder architecture and memory. Resident encoder compute is only ~0.23 s.  |
| SP communication                    |   22.776 s in traced denoising | Fewer trained evaluations or validated caching; investigate transport changes independently. A faster local linear does not remove exchanges.                  |
| Transport packing/unpacking         |                        2.610 s | Investigate adapting GEMM epilogues to produce transport-ready layouts. Existing FLUX helpers do not implement our INT8 collective packet format.              |
| All DiT FP4/FP6 projections         |                1.519 + 0.643 s | Improve calibration and repeatability first, then measure smaller correction ranks/fusions. This entire compute budget is only ~2.2 s on the current SP8 path. |

For calibration, start with matched PDD data and the sensitive blocks; for
single-clip latency, the decoder is the clearest new application of the FLUX
quantization techniques. Keep the selected SP8 layout until a changed model or
runtime wins a fresh matched comparison. A two/four-step DWD model is a separate
route that changes both step count and decoder; it needs its matching weights,
schedule and new calibration. These sources do not establish that Nunchux used
DWD or any particular private multi-GPU layout.
