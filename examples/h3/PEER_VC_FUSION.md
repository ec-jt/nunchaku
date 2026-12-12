# H3 peer transfers and repeatable fused VC on eight RTX 5090s

Measured 2026-12-12 on server37 (`10.101.8.137`), branch
`codex/h3-peer-vc-fusion`, based on `bbfb030`, published in
[draft PR #7](https://github.com/ec-jt/nunchaku/pull/7). This follows
[the 11.901-second runtime](NUNCHUX_RUNTIME.md). Raw artifacts are under
`/mnt/nvme0/h3-svdquant-20261211/artifacts/peer-vc-fusion`.

The selected warm request takes **11.111 seconds to decoded video and stereo
audio**, 6.64% less latency than the previous 11.901-second result, and 7.12%
less than the fresh 11.962-second control. Transfer changes alone take
11.338 seconds and preserve the control's video/audio latents exactly.
The selected Sol+VC hybrid changes attention numerics, but its trajectories
repeat exactly. It must not be described as byte-identical to Sol/INT8.

## Matched complete-request results

All arms use 1344x768, 124 frames at 24 fps, stereo 32 kHz audio, eight PDD
evaluations, Euler, CFG 1, the same calibrated rank-32 FP4 denoiser and decoder,
and the same two held-out prompts/seeds. GPUs 0–6 run sequence-parallel
denoising and temporal decoder tiles; GPU 7 retains text/audio models.
No step, frame or resolution reduction is included in this comparison.

| Configuration                               | Decoded AV median |          Warm range | Denoising median | Through MP4 median |
| ------------------------------------------- | ----------------: | ------------------: | ---------------: | -----------------: |
| Previous accepted result                    |          11.901 s |     11.878–11.972 s |         10.271 s |           17.403 s |
| Fresh control, Sol/INT8 + event IPC         |          11.962 s |     11.873–11.995 s |         10.361 s |           17.426 s |
| Local host barrier                          |          11.847 s |     11.821–11.863 s |         10.278 s |           17.321 s |
| Local barrier + IPC hidden-state gather     |          11.338 s |     11.321–11.364 s |          9.757 s |           16.830 s |
| **Same transfers + Sol/VC, selected**       |      **11.111 s** | **11.082–11.133 s** |      **9.583 s** |       **16.626 s** |
| Full VC + local barrier, NCCL hidden gather |          14.021 s |     13.992–14.126 s |         12.477 s |           19.473 s |
| Full VC + local barrier + IPC hidden gather |          13.597 s |     13.592–13.602 s |         11.932 s |           19.127 s |

Each main arm has three requests per prompt; the first request per prompt is
discarded, leaving four warm samples. The last full-VC arm has two requests
per prompt, leaving two warm samples. There is a separate complete eight-step
denoising warmup. Startup, model loading, compilation and raw evidence export
are excluded. MP4 encoding is measured separately; its roughly 5.5 seconds
must not be included when comparing decoded AV with the Nunchux cloud post.
Medians of individual stages need not sum to the median total.

The selected arm's stage medians are 0.200 s text encoding, 0.003 s
conditioning broadcast, 9.622 s denoising invocation, 1.224 s distributed
video decoding and 0.061 s audio decoding. Peak allocated model-worker memory
is 18.489 GB and auxiliary-worker memory is 16.871 GB. These are PyTorch
allocated peaks, not total driver-reserved GPU memory.

## Final validation and profile

The independent selected-preset confirmation takes **11.173 s** on the warm
violin request and retains the measured hybrid's exact latents. The final
audit passes **30 video/audio equality comparisons**, covering repeated
requests, transfer-only identity, full-VC transport identity and preset
identity. **26 GPU tests pass** (transport, fixed-order low-rank, VC and
three-pass/grouping invariants). Source hashes match the checked-in Python
and shell files in [PEER_VC_FUSION_RESULTS.json](PEER_VC_FUSION_RESULTS.json).

Offline Whisper-small, revision `973afd24965f72e36ca33b3055d56a652f456b4d`,
recovers “Look what I found!” from both dialogue clips without receiving the
expected words. All checked audio is finite with zero samples outside [-1, 1].
Full-VC checks use raw decoder audio; hybrid checks use the exported MP4's
audio, including codec padding. Amplitude normalization is recorded in the
audit. This does not establish listening quality or lip sync.

The selected hybrid's rank-zero Nsight window is 9.924 s. The following are
disjoint unions across that process's CUDA contexts, including peer-copy
contexts, rather than sums of overlapping kernels or times across all ranks:

| Component                            | Selected traced time |
| ------------------------------------ | -------------------: |
| IPC peer exchange and staging copies |              3.462 s |
| Attention and preparation            |              2.328 s |
| FP4 projections and low-rank branch  |              1.968 s |
| Uncovered host/event/peer gaps       |              1.256 s |
| Other block activation/layout        |              0.391 s |
| Transport packing/unpacking          |              0.225 s |
| Normalization, modulation and RoPE   |              0.207 s |
| Remaining copies, heads and sampler  |              0.088 s |
| NCCL                                 |           0.000010 s |

All 42,612 device activities match launch annotations. The transfer-only
control's trace is 10.003 s, including 3.466 s IPC and 2.443 s attention.
Profiling adds instrumentation overhead, so the complete-request table uses
untraced timings. Peer traffic remains the largest measured component;
removing the remaining NCCL gathers did not remove the all-to-all data volume.

## Peer-transfer changes

The event-ordered copy-engine pull remains the transfer mechanism. A Linux
process-shared POSIX barrier replaces Gloo barriers on the hot path; Gloo
still establishes and tears down the shared mappings. CUDA ready/done events
protect each generation of the exported source and consumer buffers.

The final hidden-state all-gather now uses the same exact-byte IPC pull,
without expanding the local shard into a replicated send packet. On seven
ranks the 405,898,752-byte gathered output takes **22.095 ms**, versus
**92.306 ms** with NCCL. There are eight such gathers per clip. The small
514-byte-per-rank control favors NCCL (0.439 versus 0.846 ms), so this is not
a blanket claim that IPC is preferable for every collective.

For the actual 119,596,288-byte SP7 QKV packet, the local barrier reduces the
isolated exchange from 8.927 to 6.991 ms. Concurrent copy streams take
8.731 ms with that barrier and are rejected. Direct pushes and native SM
remote loads are also rejected: the corrected native mapping is byte-correct
but takes 173.57 ms versus 7.91 ms for the event copy-engine pull on the
eight-rank 104 MB case. Early native-read attempts exposed an IPC mapping
context error; the retained experiment explicitly opens the exported handle
in the consumer context. It is never selected by the preset.

Whole-pipeline gains are smaller than summing isolated microbenchmark gains.
The microbenchmarks synchronize around each exchange, while the pipeline
already overlaps parts of host dispatch, device work and peer waiting.
Tests cover exact payload bytes, twenty asynchronous reuse generations and
fourteen exchanges through seven shapes to force cache eviction. This remains
a pinned-version, single-host Linux benchmark transport, not a fault-tolerant
distributed collective implementation.

## VC fusion and repeatability

The previous eager Lloyd centroid calculation uses floating-point atomic
updates. On the real early-step H3 capture, repeated grouping changed roughly
36,000 permutation positions, while attention with a frozen permutation
repeated exactly. Fixed-order native assignment and centroid reductions
remove that source of variation. A real seven-head grouping call takes
7.173 ms versus 6.843 ms eager: this fix establishes repeatability, not a
grouping speedup. Ten Lloyd iterations and the original initialization are
retained. Only generated video rows are reordered.

The runtime now defaults to deterministic grouping and three native
**post-RoPE** preparation passes:

1. Quantize Q and calculate its block means.
1. Calculate the global K mean.
1. Gather/quantize K and V, restore the physical K layout, calculate V means,
   and reuse centered K tiles for score correction.

The third pass eliminates the separate correction launch and padded K tensor.
The correction matrix remains materialized because the native attention ABI
consumes it. RoPE still executes upstream of sequence-parallel exchange.
This is an independent Triton/CUDA implementation; it is not the private
Nunchux CuTe kernel or proof of identical fusion boundaries.

| Real late-step operator |       INT8 | Previous VC | Fused Q/K VC | Three-pass VC |
| ----------------------- | ---------: | ----------: | -----------: | ------------: |
| 124 frames, 7 heads     |  10.274 ms |    9.393 ms |     8.797 ms |      8.684 ms |
| 243 frames, 56 heads    | 332.484 ms |  307.792 ms |   290.620 ms |    287.319 ms |

These timings include preparation and attention. Early-step grouping is
reported separately in the raw results; it is not charged to INT8. The
operator comparisons use the same frozen grouping order for all VC variants.
Sampled attention relative RMSE remains 0.019985 and 0.026582, respectively,
at the reported precision. Controlled FP16/BF16 fixtures preserve packed
operands exactly; the fused FP32 mean reduction changes rounding and is
checked with explicit tolerances rather than an unjustified byte-equality
claim.

Full VC repeats both complete video/audio trajectories exactly across three
runs per prompt. Sol+VC does too. The faster hybrid uses Sol for evaluations
1–6 and dense VC for evaluations 7–8; the latter lie outside the grouping
window. Full VC remains optional because its complete request is slower.

## Reference modes and quality boundaries

Dedicated MiniMax Ref2VA and VDN's FL2VA-based Ref2VA-like route remain distinct.
The dedicated checkpoint is retained without an FL2VA PDD adapter; VDN's
weights and window/linear attention are not replaced by globally permuted VC.
Each retains its own supported schedule. The eight-step latency claim here
applies to the current PDD T2VA benchmark.

Reference guards exercise the installed Comfy packed layout and pinned VDN
geometry/anchor functions with one image and multiple mixed-aspect-ratio
images. They check immutable reference rows/rotary positions, exclusion from
the generated-video permutation and VDN linear span, and preservation of
global reference rows and the distinct reference anchor route. These guards
do **not** establish full-model reference identity, fidelity or latency.
The VDN model is still not assembled or integrated into this benchmark runtime;
its reference route is checked at source/layout level. Both complete
reference-mode validations remain open in
[VDN_REFERENCE_PLAN.md](VDN_REFERENCE_PLAN.md).

Sparse frame review covers both prompts for full VC and the selected hybrid.
The violinist, bowing action and courtyard remain coherent in the samples;
the dialogue clip shows a box reveal, smiling speaker and watch close-up.
Fast hand motion is blurred and box/hand interactions need denser review for
fine temporal fidelity. This is not a general perceptual-quality claim or a
listening/lip-sync assessment. Audio amplitude and offline ASR checks are
recorded separately in the machine-readable audit.

## Reproduction and rollback

On the pinned server environment, run the selected preset with a new output
directory:

```bash
bash examples/h3/run_nunchux_fast.sh /absolute/new/output/directory
```

It selects SP7 plus the resident auxiliary GPU, fixed-order low-rank
reductions, event IPC, the local barrier, IPC hidden gather, and Sol+VC with
three-pass preparation. `H3_VC_BUILD` defaults to the validated v5 build under
`H3_RUN_ROOT/work/h3-vc-sm120-v5`. The extension must already be built.

For the transfer-only path, retain identical transport settings and run:

```bash
H3_STABLE_LOWRANK=1 H3_TRANSPORT=int8_ipc_events \
H3_IPC_HOST_BARRIER=posix H3_IPC_ALLGATHER=1 H3_IPC_PARALLEL=0 \
H3_ATTENTION=sol bash examples/h3/run_runtime_comparison.sh \
  sp7 768 resident /absolute/new/transfer-only-output
```

Reproduce the old transport control with `H3_IPC_HOST_BARRIER=gloo`,
`H3_IPC_ALLGATHER=0`, `H3_IPC_PARALLEL=0` and `H3_ATTENTION=sol`.
Legacy VC comparisons additionally set `H3_VC_GROUPING=eager` and
`H3_VC_PREPROCESS=separate`. Do not use the selected-preset wrapper for
rollback: it deliberately fixes the validated flags.

## What eight steps means

Eight steps are eight denoiser evaluations that progressively refine the
whole video/audio latent sequence. They are not eight frames. Our model uses
Alibaba PAI's distilled eight-step PDD adapter, rather than simply truncating
the original model's 50-step schedule.

The [VC paper's appendix](https://arxiv.org/html/2609.15810v2#A1) explicitly
uses eight-step PDD for H3, Euler and no CFG. In the
[MI355X cloud post](https://www.nunchux.ai/blog/video-generation-on-amd-mi355x),
50 steps describes the SGLang baseline; the optimized run's step count is
undisclosed. The laptop post also does not disclose its count. Their public
paper therefore supports eight-step research, not an inference that the
1.33-second cloud run executes all 50 original steps.

The private Nunchux optimizer, exact attention kernel/precision map and MI355X
peer fabric remain unreproduced. The 1.33-second target remains unmet.
