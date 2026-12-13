# Residual/QK arithmetic and native 50-step controls

In progress on `codex/h3-native-arithmetic`, based on `97487ab`.
The user requests full clips and latency measurements, plus the original
native H3 at 50 evaluations to distinguish model flaws from distillation
and implementation differences. Serving remains eight evaluations at
1344×768, 124 frames and stereo. Both separate reference routes retain
their checkpoints and schedules; the new arithmetic is opt-in and requires
the guarded eight-step T2VA exact-AdaLN cache.

## Controlled factors

Native residual updates round the gate/output multiplication to BF16,
then add it to the BF16 residual. The existing `addcmul_` path has one
rounding boundary. Native RoPE separately rounds both multiplications
before the addition; the existing fused QK/RoPE path combines them at higher
precision. Matching these boundaries is reference fidelity, not a claim
that more rounding is intrinsically better mathematics.

`native_arithmetic.py` keeps the two factors independently selectable:
`port`, `residual`, `qk` or `both`. Explicit PyTorch reference operations
and fused implementations are available. The fused residual and rotary
kernels preserve intermediate BF16 rounding, with FP contraction disabled.
QK normalization uses native PyTorch RMSNorm: the earlier fused normalization
has rare differences even with identity rotary matrices. There is no global
ComfyUI monkey patch, and the older QKV packet fusions are rejected when
native QK arithmetic is selected. The new optional `H3_QKV_FUSION=arithmetic`
keeps native RMSNorm and combines native rotary rounding with INT8 transport
packing; full-trajectory equality and latency are measured separately.

The BF16 factorial holds exact AdaLN and separate PDD fixed. Its `port`
control is the previous study's `both` arm. The FP4 factorial holds the
joint-refit denoiser, exact AdaLN, VC8 attention, compressed peer transport,
FP4 decoder and streaming NVENC/audio export fixed. FP4 weights contain
merged PDD updates; the cross-precision comparison does not isolate weight
quantization alone. Sol6/VC2 is measured separately for the historical
9.2-second latency comparison.

## Matched-input results

Complete native inputs from watch steps 0/7 and blocks 0/24/49 are reused,
so local operator differences do not include accumulated trajectory drift.

| Arithmetic                          | Median block relative L2 from native |
| ----------------------------------- | -----------------------------------: |
| Current, exact AdaLN + separate PDD |                            0.481131% |
| Native residual only                |                            0.187768% |
| Native QK/RoPE only                 |                            0.288716% |
| Both                                |                            0.005704% |
| Both plus native SDPA/separate QKV  |                            0.005704% |

All six fused combined outputs match the explicit PyTorch combined outputs
byte for byte. Native SDPA does not change the measured result in these
cases. QK normalization alone has native-relative differences of
0.000274–0.001719% across 12 checks using 4,096 actual projected rows each.
The production candidate therefore retains native RMSNorm rather than
approximating it with the old fused reduction.

Ten arithmetic tests pass with CUDA, including the released rotary operator,
unaligned lengths, full head width, unchanged unrotated channels, both
per-channel/per-token gates and byte-exact INT8 packets for distinct head slices.
The combined CPU suite passes 15 tests and skips eight GPU checks; seven of
those were covered by the CUDA run, while the unrelated FP4 adapter-extension
test remains skipped. There are 22 unique passing cases. A separate scope test
confirms patching one model does not modify another model's methods.

These are arithmetic measurements, not an anatomy or perceptual-quality
acceptance result. The first face result illustrates the distinction: combined
BF16 arithmetic has 10.10% video-latent drift from native, versus 5.95% for
the existing exact-AdaLN/separate-PDD control. Full factorial and serving
results remain pending.

## Native full-step control

`native_bf16_control.py --base-evaluations 50` loads the uncompressed
MiniMax checkpoint revision `12253298adb81e36757eabebb81d2ba1c0cc70cc` without
loading PDD or its cache. It uses native AdaLN, QK/RoPE, attention and the
released scheduler. The scheduler includes terminal zero in its point
count, so 51 points produce exactly 50 model evaluations. CFG remains 1:
the released base is already guidance-distilled and has no CFG branch.

Original prompts, seeds 1001–1004, cached text embeddings, initial video
and audio noise and the FP16 decoder match the eight-step native controls.
This separates denoiser/step differences while holding conditioning and
decode fixed. The text embeddings use the same NVFP4 encoder as before;
this is a native BF16 denoiser control, not a newly independent end-to-end
BF16 text-to-video implementation. Prior BF16-text and native-decoder
experiments remain documented in `BF16_QUALITY.md`.

All four native 50-evaluation clips are complete. Sparse frame review finds
different face identity and speech timing, changed violin composition, and
similar guitar/watch action. The watch's main numerals are ordered, but its
fine branding and outer glyphs remain malformed at five seconds. Native
eight-step PDD also has malformed small lettering. Unprompted Whisper-small
transcribes the 50-step face ending as “paper, Prabig” and the watch phrase
correctly. These are ASR diagnostics, not listening or lip-sync acceptance.
The four scenes do not establish a dependable anatomy/detail improvement from
50 steps, or a model-wide quality verdict.

The two four-GPU native batches and four two-GPU BF16 arithmetic batches
are capacity runs, not serving benchmarks. The study queue holds the GPU
phase lock and waits for all quality work before launching uncontended
FP4 request timings. Startup and raw evidence capture are excluded from
those request times; encoding, decoding and final MP4 muxing are included.

## Reproduction and acceptance

Server root: `/mnt/nvme0/h3-svdquant-20261211`. Evidence is under
`artifacts/native-arithmetic`.

```bash
root=/mnt/nvme0/h3-svdquant-20261211
cd "$root/nunchaku"
H3_QUALITY_DEVICES=0,1,2,3 H3_QUALITY_INDICES=1,2 \
  bash examples/h3/run_native_base50.sh "$root/artifacts/native-arithmetic/native50-a"
H3_QUALITY_DEVICES=4,5,6,7 H3_QUALITY_INDICES=3,4 \
  bash examples/h3/run_native_base50.sh "$root/artifacts/native-arithmetic/native50-b"
# The two native batches may run concurrently on their distinct GPUs.
bash examples/h3/run_native_arithmetic_study.sh
```

Compare full native 50-step clips with native eight-step PDD first, then
the BF16 arithmetic factorial, then its FP4 counterpart. Same-seed output
can change composition; numerical closeness alone does not establish
better faces, hands, object geometry, speech or temporal consistency.
No new serving default is selected before those results are reviewed.

The [VC paper](https://arxiv.org/html/2609.15810), checked on 2026-12-13,
evaluates MiniMax-H3 with Alibaba PAI's eight-step PDD adapter, Euler and
no CFG. Its fidelity reference is the same distilled model in BF16.
The [Nunchux cloud comparison](https://www.nunchux.ai/blog/video-generation-on-amd-mi355x)
instead pairs example outputs with a 50-step SGLang baseline and describes
comparable visual quality. Its request timing excludes final MP4 encoding.
These are distinct baselines; neither establishes the quality of this port.
The current study keeps both native 50- and eight-evaluation references.
