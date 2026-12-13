# Exact AdaLN and native PDD arithmetic

Completed 2026-12-13 on `codex/h3-native-parity`, based on `a0cb304`.
Implementation and measured evidence: [draft PR #14](https://github.com/ec-jt/nunchaku/pull/14),
through `5236cce`, stacked on #13.
The aim is to identify avoidable implementation error before attributing
face, hand and detail problems to the generator. Numerical similarity to
native Diffusers is not a perceptual quality score. Eight PDD evaluations,
1344×768, 124 frames and stereo remain fixed. Serving defaults and both
separate reference routes remain unchanged.

## Controlled changes

The Comfy checkpoint replaces large AdaLN time-conditioning projections
with a compressed curve basis. The existing PDD integration also merges
its low-rank updates into rounded BF16 base weights. The native release
evaluates the original AdaLN and keeps the PDD branches separate. These
are distinct sources of numerical differences.

| BF16 arm         | AdaLN                               | Denoiser PDD linears       |
| ---------------- | ----------------------------------- | -------------------------- |
| Current          | Compressed curves                   | Merged BF16 weights        |
| Exact            | Original projection outputs, cached | Merged BF16 weights        |
| Separate         | Compressed curves                   | Separate BF16 branches     |
| Both             | Original projection outputs, cached | Separate BF16 branches     |
| Native reference | Original projections                | Released separate branches |

The native reference additionally retains its own RMSNorm, rotary,
attention, residual arithmetic, head evaluation and scheduler operations.
The four port arms retain the existing operations outside the two named
factors. All five share cached NVFP4 text embeddings, CPU-generated initial
noise and the FP16 decoder. The original four diagnostic scenes cover a
speaking face, guitar hands, a violinist and a pocket watch, seeds 1001–1004.

The exact AdaLN arm includes the original BF16 projection/branch rounding
and final modulation dtype. It is not merely a higher-resolution curve
interpolation. The separate-PDD arm keeps the base BF16 weight unchanged,
evaluates the rank-64 update and adds it after both branches have rounded
to BF16. Q/K/V updates remain separate rather than using a block-diagonal
low-rank product. Packed base QKV and other port operators remain unchanged.
The calibrated FP4 weights already contain merged PDD updates; the separate
mode is deliberately restricted to dense BF16 controls.

## Exact schedule cache

`prepare_exact_adaln.py` builds a 232 MiB table from the original MiniMax
checkpoint revision `12253298adb81e36757eabebb81d2ba1c0cc70cc` and the pinned
Alibaba eight-evaluation PDD adapter. It includes all 25 distinct float32
labels encountered by the native and port video/audio schedules. The port's
sigma × 1000 ÷ 1000 and audio-shift mapping introduce additional rounded
labels, which are evaluated explicitly rather than mapped to a nearest row.

The time embedder and SiLU run in FP32, followed by original BF16 base/PDD
projections and BF16 branch addition. All 816 grouped evaluations produce
identical rows when a label repeats. Independently, the complete native
model verifies all 408 AdaLN outputs across eight calls byte for byte.
Tracing preserves the original native watch video/audio latents exactly.

Table SHA-256:
`45ba08aa6b8f520d80e86d6c4d105b6eb4e84a4c34a3cffc76ad745ab05647d3`.

The runtime verifies the table and adapter hashes, rejects unknown labels,
and requires the exact nine-point video grid and shifts 12/3. It rejects
reference payloads and masked sampling. The cache is specific to eight-step
T2VA; dedicated Ref2VA keeps its released 50-step checkpoint and VDN
Ref2VA-like keeps its separate eight-evaluation DMD checkpoint. Neither
reference runner is patched to use this cache.

## Matched-input diagnostics

The native trace saves complete inputs/outputs for blocks 0, 24 and 49 at
steps 0 and 7 of the watch example. `replay_native_blocks.py` replays all four
port arms on those identical inputs, with native time labels and rotary
coordinates. This separates a local operator difference from accumulated
sampling drift. Additional diagnostic variants restore native residual
multiply/add rounding, RMSNorm, then separate QKV/native QK normalization,
rotary operations and SDPA. These are diagnostic overrides, not serving
changes or claims of performance parity.

## Reproduction

Server root: `/mnt/nvme0/h3-svdquant-20261211`. Evidence lives under
`artifacts/native-parity`. The cache is `models/h3-exact-adaln-pdd8`.
The four capacity runs use distinct pairs of GPUs. Their denoising timings
are not optimized serving latency and must not be compared directly with
the 9.2-second FP4 path.

```bash
root=/mnt/nvme0/h3-svdquant-20261211
cd "$root/nunchaku"
H3_QUALITY_DEVICES=0,1 bash examples/h3/run_native_parity.sh exact \
  "$root/artifacts/new-native-parity-exact"

# After all capacity runs, decoding and block replay finish:
bash examples/h3/run_native_parity_serving.sh
```

The serving script acquires an exclusive GPU-phase lock and checks that
all GPUs are idle. It compares the user-accepted joint-refit FP4 denoiser
with current/exact AdaLN under all-eight VC and the Sol6/VC2 schedule,
then repeats the all-VC control. It retains SP7 plus one auxiliary GPU,
the FP4 decoder, communication overlap and streaming NVENC/audio export.
Each prompt gets three full requests; the first request is excluded from
warm latency summaries. Raw evidence saving and model startup are excluded
from request timers. This script does not change the default checkpoint.

## Results

All 16 BF16 clips finish the declared workload with finite outputs. The
four fresh current controls reproduce the previous video/audio latents
exactly. Distances below use the native latent as the denominator; this
differs from the denominator used in the earlier native-control report.

| Video latent relative L2 vs native |   Face | Guitar | Violin |  Watch |
| ---------------------------------- | -----: | -----: | -----: | -----: |
| Current                            | 11.15% | 40.12% | 61.50% | 48.88% |
| Exact AdaLN only                   |  7.30% | 41.59% | 61.84% | 40.42% |
| Separate PDD only                  | 10.90% | 40.96% | 53.83% | 34.88% |
| Both                               |  5.95% | 28.55% | 44.67% | 26.72% |

Together, the two changes reduce video drift in all four examples. Neither
change alone does so. Audio is mixed: the combined arm changes native-relative
errors from 6.74/19.33/29.43/45.92% to 5.52/27.75/22.45/12.26%. In particular,
the guitar audio moves farther from native. These are trajectory comparisons,
not evidence that the changed audio is perceptually worse or better.

The six matched block inputs localize a further arithmetic gap:

| Matched-input variant               | Median block relative L2 vs native |
| ----------------------------------- | ---------------------------------: |
| Current                             |                            1.0377% |
| Exact AdaLN                         |                            0.5304% |
| Separate PDD                        |                            0.9084% |
| Both                                |                            0.4811% |
| Both + native residual multiply/add |                            0.1878% |
| Also native RMSNorm                 |                            0.1878% |
| Also native attention arithmetic    |                            0.0057% |

The final diagnostic range is 0.0030–0.0259%. All 18 Q/K/V projection
comparisons in a follow-up replay are byte-identical between packed and
separate base projections with the same unmerged adapters. Packed QKV is
therefore not responsible for this gap in the tested cases. The remaining
attention difference is in QK normalization/rotary/attention arithmetic;
the grouped diagnostic does not isolate each of those operations. Restoring
ordinary block RMSNorm makes no measurable change in these six checks.
None of these extra diagnostic overrides is deployed into the serving path.
The fused residual uses fewer rounding stages than the native Python
multiply/add sequence. Matching the reference deliberately restores those
rounding boundaries; the difference alone does not establish a broken
operator or explain poor anatomy.

Capacity-run denoising medians are 155.94/157.63/164.58/167.06 seconds for
current/exact/separate/both. These concurrent runs on separate GPU pairs
are not serving speed comparisons. The separate branches add computation;
they cannot simply be removed from the existing premerged FP4 checkpoint.

At 0/2/4 seconds the speaking-face variants are very similar. Guitar
fingering, shirt detail and framing change slightly without establishing
more reliable string contact. In the violin example, the separate-adapter
and combined arms add a music stand, as in the native control; the exact-only
arm retains the stand-free composition. Finger poses and facial detail also
change, so closeness to a particular composition is not an anatomy score.
The 5-second watch close-ups retain readable major numerals but invented
branding/markings in all variants. Watch size, hand positions and apparent
time differ; these changes do not establish a dependable fine-detail repair.

Unprompted Whisper-small still transcribes the face clip as “Please bring
me the blue paper prabic.” in all four port arms. All four watch clips
recover “Look what I found.” The eight dialogue clips pass container,
timestamp, stereo and finite-audio checks. ASR is not listening or lip-sync
acceptance. Visual observations use sampled frames, not blinded ratings;
the gallery retains the complete clips and individual soundtracks.

## FP4 serving results

The table uses the same violin/watch prompts and seeds for every row, with
two warm measurements per prompt after discarding its first request. These
are complete-MP4 request times, including fresh resident text encoding,
denoising, decoding, encoding and muxing, on eight RTX 5090s (SP7 plus one
auxiliary GPU). Model startup and raw diagnostic capture are excluded.

| Joint-refit FP4 serving variant | Warm median |      Warm range |
| ------------------------------- | ----------: | --------------: |
| VC8, current AdaLN              |    11.175 s | 11.158–11.207 s |
| VC8, exact AdaLN                |    11.170 s | 11.145–11.197 s |
| Sol6/VC2, current AdaLN         |     9.153 s |   9.146–9.187 s |
| Sol6/VC2, exact AdaLN           |     9.196 s |   9.187–9.210 s |
| VC8, closing current control    |    11.073 s | 10.985–11.116 s |

The cache adds no material latency in this small sample: the hybrid median
increases 43 ms (0.47%), while the paired VC8 medians differ by 5 ms. The
closing control is 102 ms faster than the opening control, so this is not
evidence of a cache-induced speedup. Across all four scenes, VC8 current and
exact medians are 11.164 and 11.159 seconds. All 42 requests repeat exactly
within each prompt/arm in video/audio latents, raw decoded media and decoded
MP4 streams. The closing VC8 control also reproduces the opening latents.

Fresh resident NVFP4 text encoding and token tags match the cached BF16
control inputs byte for byte for all four scenes. Different text-encoder
placement therefore does not explain the large FP4/BF16 trajectory changes
in these examples. The fast columns also change denoiser precision,
attention, peer transport and decoder precision; their comparison with
BF16 does not isolate quantization alone.

Exact AdaLN reduces native-relative FP4 video latent L2 on all four scenes:
38.76→37.97%, 77.95→73.30%, 79.04→77.28% and 72.98→66.44%. Audio moves closer
on face/watch and farther on guitar/violin. These distances remain large and
are not perceptual scores. The exact-cache watch at 5 seconds has a more
coherent major-numeral sequence than the current-cache clip, but invented
lettering remains and the watch is larger in frame. Face expressions,
instrument hand poses, clothing and composition also change; no dependable
face/hand repair is demonstrated. Both FP4 face clips retain the erroneous
“blue paperprabic” ASR result, while both watch clips recover the requested
line. All four fast dialogue clips pass container/timestamp/stereo checks.

## Review and disposition

The [local review page](http://127.0.0.1:8766/native-parity/) contains 28 clips:
five BF16 controls and two VC8 FP4 variants for each scene, synchronized
play/seek controls, selectable soundtracks, zoom and six-moment contact
sheets. Every clip's hash, dimensions, 124 frames, 24 fps timestamps and
stereo layout is verified. HTML links, JavaScript syntax and HTTP serving
pass; interactive browser automation is unavailable, so playback controls
have not been exercised through the browser tool.

`NATIVE_PARITY_RESULTS.json` retains measured results and provenance.
Twelve arithmetic/schedule/reference tests pass; one unrelated native FP4
GPU test was skipped in the CPU-only test invocation. Python formatting,
lint, compilation, shell syntax and whitespace checks pass. Both reference
runners are unchanged from the base commit, and the new cache rejects
reference inputs. Their earlier end-to-end acceptance remains recorded in
`FUSION_ACCEPTANCE.md`; full reference renders were not repeated here.

The requested ablation is complete; the broader face/hand/detail quality
objective is not achieved. Keep exact AdaLN as an explicit eight-step T2VA
option and separate adapters as a BF16 diagnostic. Neither becomes a
default quality upgrade. A native-style residual/attention experiment can
test the remaining arithmetic gap, but matching native still cannot promise
to repair anatomy or lettering already wrong in the native sample.
