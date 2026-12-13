# Residual/QK arithmetic and native 50-step controls

Completed ablation on `codex/h3-native-arithmetic`, based on `97487ab`. The original
native H3 has been rendered at 50 evaluations without PDD on the same four
prompts. Fine watch lettering remains malformed, while the fast path also
has motion artifacts that this control cannot attribute to the base model.
Native residual/QK arithmetic improves matched-block fidelity but does not
establish a dependable face, hand or detail repair in complete clips. Serving remains eight evaluations at
1344×768, 124 frames and stereo. Both separate reference routes retain
their checkpoints and schedules; the new arithmetic is opt-in and requires
the guarded eight-step T2VA exact-AdaLN cache.

Published in [draft PR #15](https://github.com/ec-jt/nunchaku/pull/15),
stacked on #14, with measured results through `8ba20a4`.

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
The opt-in implementation therefore retains native RMSNorm rather than
approximating it with the old fused reduction.

Ten arithmetic tests pass with CUDA, including the released rotary operator,
unaligned lengths, full head width, unchanged unrotated channels, both
per-channel/per-token gates and byte-exact INT8 packets for distinct head slices.
The combined CPU suite passes 15 tests and skips eight GPU checks; seven of
those were covered by the CUDA run, while the unrelated FP4 adapter-extension
test remains skipped. There are 22 unique passing cases. A separate scope test
confirms patching one model does not modify another model's methods.

These are arithmetic measurements, not anatomy or perceptual-quality acceptance.
All 16 full eight-step BF16 trajectories are complete and finite. The four
current-arithmetic controls reproduce the previous study exactly.

| Video latent relative L2 vs native eight-step PDD |   Face | Guitar | Violin |  Watch |
| ------------------------------------------------- | -----: | -----: | -----: | -----: |
| Current arithmetic                                |  5.95% | 28.55% | 44.67% | 26.72% |
| Native residual                                   |  5.05% | 32.01% | 58.26% | 31.26% |
| Native QK/RoPE                                    |  5.92% | 42.66% | 37.72% | 23.39% |
| Both                                              | 10.10% | 41.50% | 41.57% | 30.83% |

No variant improves video agreement in every scene. Audio is also mixed:
the combined arm changes native-relative L2 from 5.52/27.75/22.45/12.26%
to 8.71/12.27/17.53/27.51% for face/guitar/violin/watch. Improved local
operator agreement therefore does not establish native full-trajectory
parity or a general quality improvement.

The three new BF16 variants were inspected at 0/2.5/5 seconds, with
768-pixel watch details at five seconds. Faces retain the same identity and
expression sequence; guitar finger poses and framing change without a
dependable string-contact repair. All violin variants retain a music stand,
with changed bow/head poses and camera framing. All watch variants have
readable major numerals and malformed fine branding/outer glyphs. No general
face, hand or detail repair is established. These are sparse-frame observations,
not blinded ratings or a musical-performance acceptance result.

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
are capacity runs, not serving benchmarks. The native 50-step denoiser took
about 999–1,021 seconds per clip in those capacity-sharded runs; this is not
a hardware-matched speed comparison with SP7 serving. A GPU phase lock
separates quality work from uncontended FP4 request timings. Startup and raw evidence capture are excluded from
those request times; encoding, decoding and final MP4 muxing are included.

## FP4 visual review

All four FP4 arithmetic variants were reviewed at 0/2.5/5 seconds, with
768-pixel watch detail at five seconds and additional control/combined face
frames at one second. Face identity is broadly retained within the FP4 arms,
while expression timing, clothing, guitar fingering and scene composition
change. The unchanged control already has visible translucent/doubled contours
around moving violin bow/hands and watch hands; none of the corrections
reliably removes those artifacts. The combined watch adds a poorly formed
subsidiary dial that the control lacks. Fine watch branding remains invented.
These observations do not establish a general visible quality upgrade.

Native 50-step fine-lettering flaws and extra FP4 motion artifacts are separate
findings. The full-step control does not justify attributing every fast-path
artifact to the base model. These cross-precision columns change several
pipeline factors, so the study does not newly isolate a causal source for the
ghosting. Earlier matched denoiser/decoder controls remain in
`FUSION_ACCEPTANCE.md`. All complete clips are retained for review;
sparse frames and ASR do not establish listening or lip-sync quality.

The FP4 latent comparison also has mixed outcomes; these distances are not
perceptual quality scores.

| FP4 video latent relative L2 vs native eight-step PDD |   Face | Guitar | Violin |  Watch |
| ----------------------------------------------------- | -----: | -----: | -----: | -----: |
| Current arithmetic                                    | 37.97% | 73.30% | 77.28% | 66.44% |
| Native residual                                       | 38.00% | 75.16% | 81.42% | 72.14% |
| Native QK/RoPE                                        | 38.99% | 58.95% | 74.40% | 69.83% |
| Both                                                  | 35.62% | 70.57% | 72.50% | 69.61% |

The combined arm reduces video distance on three scenes and increases it on
the watch. Its poorer subsidiary watch dial shows why closer latents alone
cannot establish a quality upgrade.

## Serving latency

All timings below use the common violin/watch prompts, eight evaluations,
SP7 plus one auxiliary 5090, three requests per prompt and the two warmed
requests per prompt for the reported median/range. Text encoding, denoising,
decoding, streaming NVENC, audio encoding and final mux are included. Model
loading, warm-up and evidence capture are excluded. All eight GPUs negotiate
PCIe Gen4 ×16 under load.

| Attention and arithmetic     | Warm MP4 median |           Range |
| ---------------------------- | --------------: | --------------: |
| VC8, current                 |        11.196 s | 11.158–11.246 s |
| VC8, native residual         |        11.183 s | 11.166–11.200 s |
| VC8, native QK/RoPE          |        11.601 s | 11.566–11.614 s |
| VC8, both                    |        11.371 s | 11.353–11.390 s |
| Sol6/VC2, current            |         9.135 s |   9.119–9.160 s |
| Sol6/VC2, both               |         9.343 s |   9.308–9.351 s |
| VC8, current closing control |        10.985 s | 10.915–11.067 s |

The closing control is 0.211 s faster than the opening control, so small
cross-arm differences cannot be treated as precise causal speedups. Neither
the visual results nor these timings justify replacing the existing preset.
The hybrid rows reproduce the historical ~9.2-second timing boundary; they
are separate from the all-eight-VC quality comparisons.

At the actual SP7 shape, native QK/RoPE costs 0.791 ms with the fused rotary
implementation versus 1.521 ms for explicit PyTorch and 0.205 ms for the old
arithmetic. Native residual costs 0.187 ms fused versus 0.171 ms explicit and
0.104 ms for the current operation. The fused residual does not establish a
standalone speed gain. Native rotary plus packet packing costs 0.809 ms versus
0.998 ms separately, with exact packet bytes. These synthetic-value CUDA-event
measurements exclude input reset and do not substitute for complete requests.

## Exact packet-fusion result

The optional native-RoPE/INT8 packet fusion was measured between two native
arithmetic controls on the same violin/watch prompts. Warm MP4 medians were
11.267 s before, 11.345 s fused and 11.268 s after. The approximately 19% gain
in the isolated normalization/rotary/packing microbenchmark did not transfer
to end-to-end latency; the candidate was about 0.7% slower than the bracket.
It remains opt-in and is not selected as a serving optimization. All 24
packet/bracket requests match the original native-arithmetic counterpart
exactly in video/audio latents, raw decoded AV and decoded MP4 streams.

Across the main 66-request study, repeated latents, raw AV and decoded MP4
streams are also exact. Current-arithmetic controls reproduce the previous
study. The packet audit initially needed explicit CPU mapping for saved
CUDA-tagged tensors; the corrected audit passes, with the original error log
retained. No inference outputs were regenerated for that loader correction.

## Review and disposition

The [40-clip review](http://127.0.0.1:8766/native-arithmetic/) opens with
native 50-step H3 versus native eight-step PDD. Each scene also provides the
four BF16 and four all-VC FP4 arithmetic variants, paired playback, a frame
slider, zoom, soundtrack selection and original clip links. All 40 local
copies match their server source hashes. Decoding verified 124 uniform
24-fps frames at 1344×768 and stereo; all 86 local HTTP resources return 200,
and JavaScript syntax passes. Interactive browser automation was unavailable
because the native pipe was missing, so browser playback was not verified.

Unprompted Whisper-small was run on all 16 BF16/FP4 dialogue clips. Every
face variant retains an incorrect “paper bag” ending in ASR, including
“prabic”/“propic”; every watch variant recovers “Look what I found.” The native
50-step face also has an incorrect ending in ASR. Audio is finite and stereo.
These remain diagnostics, not listening-quality or lip-sync acceptance.

No new quality or latency preset is promoted. The full-step comparison shows
that some small-detail flaws persist without PDD; it does not absolve the
fast path of additional artifacts. Matching native residual and attention
arithmetic substantially improves local block fidelity but does not establish
native trajectory parity or a general perceptual repair. The broader quality
objective remains open. Full measurements, visual notes, provenance and
verification are in [NATIVE_ARITHMETIC_RESULTS.json](NATIVE_ARITHMETIC_RESULTS.json).

## Reference isolation

The dedicated Ref2VA runner retains its released 50-evaluation checkpoint;
VDN Ref2VA-like retains its separate eight-evaluation DMD checkpoint. The
reference runner, fixtures and audit files are unchanged from `97487ab`, and
per-model isolation plus exact-cache rejection of reference tasks pass. Full
reference clips were not rerun for this arithmetic study; the prior one- and
two-image end-to-end acceptance remains in `FUSION_ACCEPTANCE.md`. These are
capacity-sharded reference routes, not the optimized T2VA serving benchmark.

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
bash examples/h3/run_native_arithmetic_packet.sh
bash examples/h3/finish_native_arithmetic_study.sh
```

The existing serving preset uses `H3_ARITHMETIC_MODE=port` and
`H3_QKV_FUSION=off`. The diagnostic runners set the exact eight-step AdaLN
cache and joint-refit weights explicitly; `residual`, `qk` and `both` select
the independent arithmetic changes. `H3_QKV_FUSION=arithmetic` requires
native QK arithmetic and remains an opt-in packet experiment. Reload the
model when changing arithmetic modes.

Compare full native 50-step clips with native eight-step PDD first, then
the BF16 arithmetic factorial, then its FP4 counterpart. Same-seed output
can change composition; numerical closeness alone does not establish
better faces, hands, object geometry, speech or temporal consistency.
The arithmetic changes remain opt-in. The measured local fidelity gains do not
justify promoting a general quality repair; the existing serving defaults stay
unchanged.

The [VC paper](https://arxiv.org/html/2609.15810), checked on 2026-12-13,
evaluates MiniMax-H3 with Alibaba PAI's eight-step PDD adapter, Euler and
no CFG. Its fidelity reference is the same distilled model in BF16.
The [Nunchux cloud comparison](https://www.nunchux.ai/blog/video-generation-on-amd-mi355x)
instead pairs example outputs with a 50-step SGLang baseline and describes
comparable visual quality. Its request timing excludes final MP4 encoding.
These are distinct baselines; neither establishes the quality of this port.
The tests here also separate visible base-model limitations from extra fast-path
artifacts rather than attributing every defect to the generator.
The current study keeps both native 50- and eight-evaluation references.
