# Decoder-to-NVENC streaming and audio overlap

The selected preset finishes an MP4 in **9.318 s**, versus **9.765 s** for
the fresh serial-export control: **0.446 s / 4.6% less latency**. Work after
denoising falls from 1.880 s to 1.424 s, a 24.3% reduction. All eight model
evaluations, pixels, decoded video and decoded audio remain unchanged.

Measured on 2026-12-12 on `10.101.8.137`, eight RTX 5090s, branch
`codex/h3-streaming-av` based on `7227090`. Artifacts are under
`/mnt/nvme0/h3-svdquant-20261211/artifacts/streaming-av`.
This follows the [attention-overlap/NVENC path](OVERLAP_NVENC.md).
Published in [draft PR #10](https://github.com/ec-jt/nunchaku/pull/10), stacked
on #9; implementation and evidence commit `5229309`.

## Matched complete requests

Every arm uses 1344x768, 124 frames at 24 fps, stereo 32 kHz audio, eight PDD
evaluations, the same two prompts/seeds, and the same calibrated rank-32 FP4
denoiser and decoder. Seven GPUs handle denoising/parallel video decoding;
GPU 7 holds the text encoder and audio decoder. Sol handles evaluations 1–6
and VC handles 7–8. No weights, steps, attention or communication math change.

Each arm has an eight-evaluation denoising warmup and three complete requests
per prompt. Discard the first request per prompt; medians use the remaining
four requests. Text encoding runs afresh. Loading and raw evidence saving are
outside request timers. The traced run is excluded from latency selection.

| Schedule                                         | Denoising | Decoded AV ready | Finished MP4 | Post-denoising work |
| ------------------------------------------------ | --------: | ---------------: | -----------: | ------------------: |
| Serial decode/export control                     |   7.644 s |          8.969 s |      9.765 s |             1.880 s |
| Video streaming; audio starts after video decode |   7.612 s |          9.254 s |      9.538 s |             1.679 s |
| Video streaming and concurrent audio             |   7.657 s |          9.171 s |  **9.318 s** |         **1.424 s** |

Warm MP4 ranges are 9.680–9.841 s, 9.478–9.595 s and 9.305–9.340 s,
respectively. Denoising differences are small run variation; this change
targets the work after denoising. Stage medians are not additive.

This selects **finished-clip latency**. Decoded AV readiness is 0.202 s later
than the serial control because video decoding now shares resources with
export. Use `H3_POSTPROCESS=off` when that earlier decoded-tensor boundary
matters more than the finished file.

## Frame and audio scheduling

`DistributedH3Decoder` keeps the stock temporal overlap/blend implementation.
Rank zero receives raw decoded chunks as the stock decoder requests them,
then observes its finalized, non-overlapping output writes. For this workload
the callback emits seven 17-frame batches and a final five-frame batch.
No unblended overlap frames reach the encoder.

`StreamingAVExport` hands those GPU uint8 views to an encoder thread through
a two-batch queue. Producer CUDA events protect readiness, `record_stream`
protects allocator lifetimes, and the encoder owns a separate CUDA stream.
Worker errors propagate to the producer instead of leaving a full queue
blocked. Cancellation synchronizes and releases the encoder surface/session.
The complete GPU output remains available for evidence and downstream users;
only the handoff queue, not the entire output allocation, is bounded.

A second worker decodes audio on GPU 7, performs the unchanged normalization,
and encodes AAC while video decoding/encoding runs. The final mux combines
compressed H.264 and AAC packets, preserving timestamps and AAC priming.
Compressed packets are buffered until final mux; this is frame streaming into
NVENC, not a network/live-playback server.

The encoder retains PyNvVideoCodec 3.0.0, P5, QP18, no B frames, and the
previously validated conversion option and full-range BT.709 output tags.
PyAV is 17.1.0. A new worker must establish its CUDA context with an actual
operation before querying `cuCtxGetCurrent`; obtaining a pooled stream alone
was insufficient. The initial null-context test failure is retained in the
artifact log; the corrected worker passes all four tests.

Raw video never moves to the CPU for encoding. GPU RGB-to-ABGR surface copies
and encoder-internal conversion remain, and compressed packets/audio use the
CPU. This is not literally zero-copy.

## Overlap trace

The captured post-denoising window spans 1.484 s. Encoder submission ranges
overlap the video-decode range for 0.333 s; audio decode/AAC ranges overlap it
for 0.876 s. These are host ranges including waits, not measurements of
simultaneous fixed-function encoding. Captured CUDA work directly shows
26.4 ms of audio/video GPU overlap, out of 31.4 ms of audio GPU activity.
Audio's longer worker wall time includes host/context scheduling and waits.

The trace records 124 encoder surface copies totaling 511,967,232 bytes,
all device-to-device. Captured device-to-host copies are the 1,324,800-byte
decoded audio buffer and a one-byte video finite-value flag. There is no
captured raw-pixel host transfer. This agrees with the GPU-input code path.

Nsight warns that its CUDA 13.3 tracing library predates the 13.4 driver and
that CUDA/NVTX event coverage may be incomplete. It also explicitly reports
that GPU video-accelerator tracing is unsupported on these cards: there are
no actual NVENC API or hardware events, only table markers. Consequently the
trace establishes observed overlap and copies, not complete NVENC occupancy
or a complete decomposition of the critical path. Uninstrumented full runs
determine the selected latency; profiler start/stop overhead is excluded.

## Validation and limits

All **18 full requests** across the three arms pass exact comparisons of
video/audio latents, raw pixels, raw audio, decoded MP4 video, decoded AAC,
and video/audio timestamps. All files have 124 frames, 24 fps, correct color
tags and finite stereo 32 kHz audio. Codec PSNR is unchanged from the prior
NVENC path: 42.14 dB / 43.59 dB against the two clips' uncompressed pixels.
This proves equivalence to the existing path, not new model-quality acceptance.

The separate seven-GPU decoder check matches stock serial output byte for
byte on both real latents, including every finalized callback batch. Four
GPU exporter tests cover nonuniform batches on an independent producer
stream, exact video/AAC with and without audio overlap, worker failure and
incomplete-input cleanup. Formatting, lint, shell syntax and diff checks pass.

Dedicated Ref2VA and VDN Ref2VA-like routes remain distinct. Their geometry,
source and checkpoint guards pass again. Full-model reference fidelity and
latency remain open; these checks do not establish new end-to-end acceptance.
The FL2VA PDD adapter is not applied to the dedicated checkpoint and VDN's
window/linear attention is not replaced.

## Reproduce and roll back

In the pinned server environment:

```sh
# Selected video/audio streaming preset:
bash examples/h3/run_nunchux_fast.sh NEW_OUTPUT

# Explicit arms for the same six-request comparison:
H3_POSTPROCESS=off H3_SAVE_MEDIA=1 bash examples/h3/run_nunchux_fast.sh CONTROL_OUTPUT
H3_POSTPROCESS=video H3_SAVE_MEDIA=1 bash examples/h3/run_nunchux_fast.sh VIDEO_OUTPUT
H3_POSTPROCESS=av H3_SAVE_MEDIA=1 bash examples/h3/run_nunchux_fast.sh AV_OUTPUT

python -m pytest -q tests/test_h3_streaming_export.py
python examples/h3/audit_streaming_av.py --folder ARTIFACTS --output AUDIT_JSON
```

The audit expects `baseline`, `video` and `av` subdirectories. Keep the
default three repeats and two prompt indices. `H3_EXPORT=libx264` automatically
uses the serial schedule unless explicitly overridden. `H3_POSTPROCESS=off`
restores the preceding NVENC path without changing denoising.

For a post-denoising capture, retain the selected attention/transport exports
from `run_nunchux_fast.sh`, set `H3_EXPORT=nvenc H3_POSTPROCESS=av`, and run
`run_runtime_comparison.sh sp7 768 post-profile NEW_OUTPUT`. Rank zero traces
the second request, including its GPU 7 audio work, using software CUDA,
NVTX and NVVideo tracing. Export the report to SQLite and run
`analyze_streaming_profile.py TRACE.sqlite --output PROFILE_JSON`.

See [machine-readable results](STREAMING_AV_RESULTS.json) for latency,
identity, media, reference and trace evidence and final source hashes.
