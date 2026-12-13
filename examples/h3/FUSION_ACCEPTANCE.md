# H3 fusion, attention efficiency and reference acceptance

Work on `codex/h3-fusion-acceptance`, based on `56bb551` / the streaming-AV
branch. Server artifacts are under
`/mnt/nvme0/h3-svdquant-20261211/artifacts/fusion-acceptance`.
Published as [draft PR #11](https://github.com/ec-jt/nunchaku/pull/11), stacked
on #10. Implementation and numerical evidence commit: `ea24580`.

The final control–candidate–control run measures **9.203 s through MP4** for
native SwiGLU plus direct return packing, versus **9.314 s** for both controls:
about **1.2% lower single-clip latency** in this run. All full trajectories
repeat exactly; representative decoded MP4 video and AAC audio match the
control exactly. Four additional held-out prompts also match the unfused control
exactly in latents, raw decoded video/audio and decoded MP4 streams.

| Arm                                   | Warm denoising | Warm decoded AV readiness | Warm MP4 |
| ------------------------------------- | -------------: | ------------------------: | -------: |
| Control before                        |        7.654 s |                   9.171 s |  9.314 s |
| Native SwiGLU + direct return packing |        7.542 s |                   9.054 s |  9.203 s |
| Control after                         |        7.648 s |                   9.165 s |  9.314 s |

Each arm contains six complete requests, three repeats for each of the same
two prompts. Warm medians exclude the first request for each prompt, leaving
four requests per arm. No minimum-of-many result is selected. The gain is
small; it is not an order-of-magnitude improvement. The final bracket did not
save raw pre-encoder frames, so its audit explicitly reports those as absent
and checks latents plus decoded MP4 instead. The broader batch saves raw AV
outside the request timer for an additional direct comparison.

## Measurement contract

The latency workload is 1344×768, 124 frames at 24 fps, stereo audio, eight
PDD evaluations, calibrated SVDQuant-style NVFP4 denoiser and decoder. SP7
uses GPUs 0–6; GPU 7 holds the text encoder and audio decoder. Requests
include fresh text encoding, denoising, video/audio decoding and streaming
NVENC/AAC export. Model loading and initial kernel compilation are excluded
from warm request latency and recorded separately.

The default attention schedule is Sol for six evaluations and VC for two.
The VC path is our independent SM120 ExpCast-FP4 prototype, with restored
value-tile means and deterministic grouping, built on the SageAttention3 kernel
base. It is not the unreleased Nunchux H3 engine. Full VC and dense BF16
attention are separate controls using the **same FP4
weights, decoder and INT8 peer transport**. Dense-attention results are not
full-BF16 model results. Pixel/latent distances measure deviation, not
perceptual quality. Do not equate these MP4 timings with Nunchux's MI355X
text-to-decoded-video timing boundary.

## Kernel and transport results

| Change                                                 | Evidence                                                                                                                                  | Disposition                                                 |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| Native FC1/SwiGLU/smoothing/FP4 preparation            | Full-size operator 2.47–2.48 → 2.29–2.31 ms; exact activations, fixed-order low-rank states and projected output on tested blocks/shapes  | Combined exact-output result above                          |
| Direct attention-return packing and strided unpack     | Exact full trajectories and raw decoded AV on both initial prompts; distributed padding, reference layout, reuse and eviction checks pass | Combined exact-output result above                          |
| Native QKV/projection/RMS/partial RoPE/packet epilogue | Removes the full QKV output; about 3% faster projection boundary; rare rounding differences on captured real inputs                       | Experimental; not the default                               |
| Matrix-free VC correction, cooperative v4              | Finite and repeatable, but 11.3–12.1 ms versus 4.8–5.4 ms for the existing operator                                                       | Reject for latency                                          |
| BF16 correction storage                                | Exactly preserves already BF16-rounded values; halves correction storage; 5.33/4.83 ms early/late                                         | Memory improvement; no isolated speed claim                 |
| Deterministic grouping graph                           | Exact on original and alternate inputs with retained outputs; 4.10 → 4.00 ms in isolation                                                 | Exact full trajectory; capture cost makes this experimental |

Native SwiGLU losslessly reorders loaded FC1 rows into tiles containing 64
gate and 64 up channels. The GEMM epilogue preserves the original BF16
SiLU, multiplication and smoothing boundaries, and the FP4 scale/reciprocal
rounding. It avoids writing the entire two-branch FC1 output. The activated
tensor remains for deterministic FC2 low-rank reduction; FC1 input
quantization and FC2 GEMM remain separate. This is a runtime weight layout,
not a new quantization calibration. Do not serialize it as a standard
checkpoint. Switching it off requires reloading; TP sharding is rejected.

The first native SwiGLU prototype changed reciprocal/scaling rounding and
failed output parity. Its results are retained. The revised build is the
one tested here. The native kernels are isolated extensions and do not
replace `nunchaku._C`.

QKV fusion supports H3's actual 96-channel partial RoPE. On captured real
inputs, blocks 0/24/49 are exact at step 0 and each differs at one of
2,752,512 packet elements at step 7. Those small differences do **not**
justify a whole-clip parity claim: the full trajectory changes substantially.
Native and Triton packet variants generate the same changed trajectory.
One combined candidate's transcript repeats “Look”; the control does not.
Its provisional 9.144 s MP4 result is not quality-accepted.

The correction matrix has shape `[batch, heads, padded_Q/128, padded_K]`.
At four heads and 37,749 tokens it occupies about 170 MiB in FP32 and
85 MiB in BF16. The inline version replaces it with linear-size centered
keys and means, but repeated key reads and in-kernel arithmetic lose on
SM120. Removing a buffer is not inherently a latency improvement. Full-VC graph replay
preserves the original trajectory, but its first request on the second prompt
takes 16.43 s versus 11.35 s in the original full-VC run. Warm MP4 latency
is 11.267 s versus 11.262 s: no meaningful complete-request improvement.
Graph capture remains experimental for fresh prompts.

Return fusion removes padding materialization and a destination copy. It
keeps the same INT8 codes, FP32 scales and peer packet sizes: **wire traffic
does not decrease**. Existing peer/attention overlap remains enabled. This
does not reproduce MI355X's interconnect or establish Nunchux kernel parity.

## Selected-path profile

One warm denoising invocation traced on rank 0 spans **7.771 s**, with all
50,112 activities matched to launch annotations. Profiling adds overhead;
use the untraced 7.542 s denoising median for performance claims.
The following bins are a disjoint union across this process's device contexts,
including peer copies. They are not eight-rank aggregate work totals.

| Exposed work or overlap                                      | Seconds |
| ------------------------------------------------------------ | ------: |
| FP4 projections, low-rank branch and fused SwiGLU boundary   |   2.121 |
| Peer exchange and staging copies                             |   2.069 |
| Attention and preprocessing                                  |   1.142 |
| Simultaneous categories, principally peer copies + attention |   1.336 |
| Uncovered intervals / host gaps                              |   0.511 |
| Other device work                                            |   0.592 |

The main peer-copy/attention overlap is 1.280 s. Another 0.056 s overlaps
packing with attention or copies. Exposed peer work remains about 27% of
this trace; it includes synchronization/staging behavior, not just a direct
measurement of bytes on the PCIe wires. Uncovered intervals may include
untraced peer activity or event waits. Native SwiGLU's annotation now includes
activation/preparation inside the projection boundary, so its category total
must not be compared naively with the older unfused projection-only category.

The selected full-pipeline warm stage medians are 0.199 s fresh text encoding,
7.577 s denoiser invocation (including its call overhead) and 1.423 s after
denoising through MP4. Within the overlapped tail, distributed video decode
is 1.274 s, audio decode 0.543 s, audio encoding 0.236 s and final mux
0.087 s. These overlapping stage medians must not be added together.

Return fusion does not change payload volume, GPU topology or the best-tested
SP7-plus-auxiliary placement. The earlier overlap schedule remains active.
No interconnect breakthrough or Nunchux timing parity was established.

## Reference routes

`prepare_reference_acceptance.py` creates matched fresh conditioning for a
portrait alone and that portrait plus a landscape café reference. The source
images are pinned VDN examples. Both routes use the same prompt, reference
ordering, image latent geometry, 1344×768 canvas, 124 frames and seed 821.
Different frameworks/checkpoints are not assumed to share identical noise
trajectories.

| Route                    | Checkpoint/schedule                                                | Result                                               |
| ------------------------ | ------------------------------------------------------------------ | ---------------------------------------------------- |
| Dedicated MiniMax Ref2VA | Released INT8 convrot transformer, 50 steps, CFG 1, BF16 attention | Both complete renders, finite latents and stereo MP4 |
| VDN FL2VA Ref2VA-like    | Published DMD stage, BF16 transformer, eight evaluations, CFG 1    | Both complete renders, finite latents and stereo MP4 |

These are faithful capacity-sharded acceptance runners, with consecutive
layers on seven GPUs and stock decode on the eighth. Their timings are
**not the optimized FP4/SP7 latency**. No FL2VA PDD adapter is applied to
dedicated Ref2VA, and no PDD-premerged FP4 weights or global VC replacement
is applied to VDN. Optimized FP4 serving for these reference checkpoints
would require separate calibration/integration.

VDN source is `e262cb5770b3dc992d4f44f251cd17bbfe0c4d8b`, model revision
`2ce18deb1d1c6b115d6bb3732f3750fdbac95173`. Its environment is Python 3.12,
Torch 2.13+cu129, matching torchvision 0.28+cu129 and patched Diffusers.
The dedicated runner uses the existing Python 3.10/Torch 2.11 environment.

Retained VDN failures include a mismatched torchvision wheel, recursive
GPU-0 placement and failure of the upstream TF32 Gram matrix at Cholesky.
The accepted functional runner enumerates device placement, enters each
block's CUDA device context and explicitly uses FP32 frame statistics.
No diagonal jitter, altered step count or weight modification is used to
hide the failure. FP32 statistics and device context were corrected together;
their individual contributions to recovery were not separately ablated.
Multi-device compile-limit warnings remain in the logs;
this path is not presented as an optimized VDN benchmark.

## Quality diagnostics and limits

Frame review covers complete five-second reference clips at two frames
per second. The dedicated clips retain blonde hair/pink shirt attributes,
coherent cup lifting and a stable subject; the two-reference case also
retains the café layout. VDN's first reference clip likewise preserves the
visible attributes and cup action; its two-reference clip retains the café
setting and the portrait attributes as well. These observations are fixture-specific,
not a generalized identity-fidelity score.

Container diagnostics check frame count, uniform timestamps, dimensions,
stereo channels, finite samples and clipping. Unprompted Whisper-small
transcription checks speech content without supplying the expected words.
AAC padding is reported separately from video duration.

Lip-sync diagnostics use the original
[SyncNet implementation](https://github.com/joonson/syncnet_python), pinned
to `907c0b579c2e2d83f0eae1b2ac9e720cde4e5623`, official weights and its
face-tracking/cropping procedure. Its calibration example reproduces the
expected +3-frame offset (confidence 10.08, distance 5.348). On the 25 fps
diagnostic grid, both dedicated references and the existing hybrid/full-VC
dialogue estimate −1 frame; dense-attention dialogue estimates 0 frames.
VDN's one-/two-reference estimates are 0/−2 frames (0/−80 ms), with
confidence 3.35/3.10. Confidence is lower on these short clips. No universal pass threshold,
phoneme-level accuracy or listening-quality certification is inferred.

Broader held-out motion, explicit speech, guitar fingering and ball impacts
are defined in `acceptance_prompts.json`. The selected fusion preserves the
control exactly on all four, including raw decoded AV. Its four warm requests
have a 9.183 s MP4 median, against 9.316 s for the unfused control. Full VC
is 11.052 s and dense BF16 attention 18.518 s. All three attention arms repeat
exactly. Relative to dense attention, hybrid raw-video PSNR is
16.13/12.69/11.55/9.62 dB; full VC is 18.18/16.64/11.63/13.15 dB across
footwork/speech/guitar/ball. These large composition-sensitive differences
are not quality ratings. Both methods still use FP4 weights and INT8 transport.

Unprompted ASR does not recover the broader speech fixture's final words
“paper bag” in any attention mode: outputs end in “paperpropic” (hybrid) or
“paper prabic” (VC/dense). This flags a speech-content or recognition failure,
not proof from listening. It must not be reported as a passed exact-phrase test.
All three SyncNet estimates are −1 frame (−40 ms), with confidence
6.11/4.66/5.15. Similar estimated synchronization does not establish correct
pronunciation. All twelve broader review clips have 124 uniformly timed
frames, stereo finite audio and no decoded clipping.

`audit_ball_events.py` plots a fixture-specific orange-ball trajectory against
10 ms audio RMS. Peaks near bounces are visible, along with extra transients;
this is not a semantic sound detector. Static brown brickwork confused the
first color-only tracker. The retained v2 adds temporal-background rejection;
its sampled centers and curves were checked against the clips. Missing detections
remain explicit. Plot dependencies are isolated under `work/review-plot-deps`.

## Isolated precision comparisons

Fresh BF16 and calibrated FP4 denoisers use the same two-GPU consecutive-layer
placement, dense BF16 attention, full-precision layer transfers, original
conditioning, seeds 1003/1004, PDD adapter and eight-step grid. Both are decoded
through the same FP16 video VAE and FP32 audio VAE. No Sol/VC or INT8 peer
transport enters this comparison. The fresh BF16 latents exactly reproduce the
prior BF16 reference for both video and audio.

| Changed component                                  | Violin PSNR / SSIM | Dialogue PSNR / SSIM |
| -------------------------------------------------- | -----------------: | -------------------: |
| BF16 → calibrated FP4 denoiser, fixed FP16 decoder |   13.38 dB / 0.523 |     13.37 dB / 0.555 |
| FP16 → FP4 video decoder, identical BF16 latents   |   45.40 dB / 0.994 |     48.44 dB / 0.995 |
| FP16 → FP4 video decoder, identical FP4 latents    |   42.89 dB / 0.990 |     47.02 dB / 0.993 |

Decoder-only audio is exactly equal in all four cases. The raw metric routine
uses a finite numerical floor for zero-error SNR; its huge finite SNR values
are not measured dynamic-range claims. Denoiser quantization changes video
latents by relative RMSE 0.748/0.657 and raw audio by 0.920/0.799. Those are
trajectory/signal differences, not perceptual ratings.

The visual denoiser control changes the violinist's dress trim and courtyard
statue/planting, and changes the dialogue man's facial hair, room and box
presentation. Both still produce coherent sampled frames and the expected
“Look what I found” transcript. The decoder-only comparisons retain the same
scene and action with much smaller pixel differences. On these fixtures,
**attention and denoiser quantization explain much larger sample changes than
video-decoder quantization**. This does not prove every FP4 sample is worse.

Eight-step distillation versus an undistilled T2VA schedule and isolated INT8
peer-transport error are not measured by these ablations. Dedicated Ref2VA's
50-step clip is a different checkpoint/task and must not be used as that
control. Human preference, detailed listening and frame-by-frame instrument
articulation remain for the supplied review packet.

## Broader visual review

All three attention schedules were inspected over the complete five-second
clips at one frame per second; the selected footwork clip was also reviewed
at two frames per second. This is sampled-frame review, not a claim that
every frame or musical articulation is correct.

- Fast footwork retains a stable person and room. At about 4 seconds the VC
  version shows a pronounced doubled arm outline; the dense-attention frame
  is cleaner there. Hybrid motion also has doubled outlines around shoes and
  limbs. Switching to full VC therefore does not remove every motion defect.
- Speech retains a coherent face and changing mouth pose in each schedule,
  but hairstyle, jewelry and apparent face attributes differ. Dense and VC
  are closer in composition on this fixture; matching a seed does not force
  identical generated identity across attention methods.
- Guitar clips preserve an instrument and moving hands, with different chord
  positions and framing across schedules. These views do not establish that
  fingering matches the soundtrack or that every finger is anatomically correct.
- All ball clips show a bounce/roll sequence. Hybrid and dense begin with the
  ball outside the visible frame and later pan, despite the requested steady
  shot and continuously visible ball. VC's framing differs substantially.
  Higher numerical precision does not guarantee perfect prompt compliance.

The accepted fusions reproduce the hybrid control exactly, so these observed
control defects are not caused by native SwiGLU or direct return packing.
Attention is one contributor to differences; the separate denoiser/decoder
ablations above isolate additional changes from FP4.

## Reproduction and rollback

On server137, use the pinned environment and existing calibrated checkpoints.
The native extension requires the checkout's submodules, CUDA 13.3 and the
SM120-capable PyTorch environment; it is not an upstream H3 release.

```bash
root=/mnt/nvme0/h3-svdquant-20261211
cd "$root/nunchaku"
export PYTHONPATH=. H3_RUN_ROOT="$root"
"$root/.venv/bin/python" examples/h3/build_fused_qkv.py \
  --repo "$PWD" --kind swiglu --output "$root/work/h3-fused-swiglu-v2"
bash examples/h3/run_nunchux_fast.sh "$root/artifacts/new-selected-run"
```

The selected preset enables `H3_MLP_FUSION=native`, `H3_RETURN_FUSION=1`,
`H3_QKV_FUSION=off`, deterministic grouping and the existing VC v5 build.
A new process with `H3_MLP_FUSION=off H3_RETURN_FUSION=0` restores the prior
control. Native FC1 row permutation increases model setup time; that cost is
outside the resident-request timing, not eliminated.

```bash
H3_MLP_FUSION=off H3_RETURN_FUSION=0 \
  bash examples/h3/run_nunchux_fast.sh "$root/artifacts/new-control-run"
H3_ATTENTION=vc bash examples/h3/run_nunchux_fast.sh "$root/artifacts/new-vc-run"
H3_ATTENTION=bf16 bash examples/h3/run_nunchux_fast.sh "$root/artifacts/new-dense-run"
bash examples/h3/run_quality_ablation.sh "$root/artifacts/new-quality-ablation"
```

Broader comparison uses `H3_CONDITIONING` pointing to fresh conditioning from
`acceptance_prompts.json`, `H3_INDICES=0,1,2,3`, `H3_REPEATS=2` and
`H3_SAVE_MEDIA=1`. The latter captures raw AV outside the latency timer;
it is not enabled by default. `audit_fusion.py` records exactness and timing;
`build_quality_review.py` assembles the completed experiment directory into
an offline review with separate soundtracks, synchronized playback and zoom.

## Verification

Twenty-two GPU regression cases pass, covering transport padding/strided
destinations, reference-preserving grouping, retained graph outputs and
lossless correction storage. Existing distributed pipeline tests additionally
cover asynchronous reuse and cache eviction. Native QKV and SwiGLU device
memory checks report zero errors at short and full SP shapes.

An earlier checker run reports a CUDA API selective-code-recompilation
warning in a PyTorch reduction. That log is retained. The final checks use
`--report-api-errors no` to isolate device memory checking; they do not
claim a warning-free CUDA API run. Sanitizer timings are never benchmarks.

Build native fusion against this checkout with `build_fused_qkv.py --kind swiglu` or `--kind qkv`. Build correction alternatives with
`build_vc_sm120.py --bf16-correction` or `--inline-correction`; the flags
are mutually exclusive. Source/binary manifests identify the isolated
extensions. Runtime options remain explicit: `H3_MLP_FUSION`,
`H3_RETURN_FUSION`, `H3_QKV_FUSION`, `H3_VC_BUILD`, `H3_VC_GROUPING`.

The rebuilt published QKV extension also executes short/full SP7 and SP8
shapes successfully; it remains experimental because of the measured output
changes. Static Python formatting/lint, compilation, shell syntax and diff
checks pass. SyncNet's wrapper disconnects interactive stdin so upstream
FFmpeg cannot consume later commands in an SSH batch.

The numerical evidence, source-file hashes and raw artifact references are in
[FUSION_ACCEPTANCE_RESULTS.json](FUSION_ACCEPTANCE_RESULTS.json). The offline
review is generated under `artifacts/fusion-acceptance/review` and copied into
the local workspace's `work/research-evidence/fusion-acceptance/review` folder.
It includes synchronized original clips, input reference images, four
identical-latent decoder comparisons, matched frame sheets and two labeled
side-by-side previews. Preview movies use the left source's soundtrack only;
individual players retain their own audio.

The local packet contains 15 comparison groups, 31 unique original clips and
36 player cards. All original clip hashes match the server manifest, all 106
page links resolve to local files or section anchors, and the local HTTP
endpoint responds successfully. Browser automation was unavailable during
finalization, so interactive playback and zoom were not verified in-browser.

The two fresh precision-control dialogue clips both transcribe “Look what I
found.” SyncNet estimates 0 frames for BF16 and −1 for FP4, with low confidence
1.88/2.10 on this short utterance. All eight precision-control exports have
124 uniform frames, finite stereo audio and valid dimensions. Their quality
controls are not resident SP7 performance measurements.
