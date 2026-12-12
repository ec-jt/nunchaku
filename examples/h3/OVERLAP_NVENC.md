# Attention/peer overlap and GPU video export

The selected preset takes **8.988 s to decoded video/audio and 9.764 s through
MP4**, versus 11.143 s and 16.632 s for the matched prior-path control.
That is 19.3% less generation latency and 41.3% less time to the finished file,
with eight evaluations and exact video/audio trajectories retained.

Measured on 2026-12-12 on `10.101.8.137`, eight RTX 5090s. Branch
`codex/h3-overlap-nvenc` starts at `7396adf`, following
[the 11.205-second path](PEER_LAYOUTS.md). Raw artifacts are under
`/mnt/nvme0/h3-svdquant-20261211/artifacts/overlap-nvenc`.
Published in [draft PR #9](https://github.com/ec-jt/nunchaku/pull/9), stacked
on #8; implementation and evidence commit `51e5fe6`.

## Workload and controls

All full requests retain 1344x768, 124 frames, 24 fps, stereo 32 kHz audio,
eight PDD evaluations, the same two prompts/seeds, calibrated rank-32 FP4
denoiser/decoder and fixed-order low-rank reductions. Sol runs for the first
six evaluations and VC for the final two. Seven GPUs handle denoising and
parallel decoding; GPU 7 holds the text encoder and audio decoder.

Each arm has an eight-evaluation denoising warmup and three complete requests
per prompt. Discard the first request for each prompt and take the median of
the four remaining requests. Text encoding is fresh per request. Model loading
and raw evidence saving are outside request timers. Decoded AV and MP4 are
separate boundaries; hardware encoding does not count as faster denoising.

| Schedule, CPU x264 export         | Decoded AV | Denoising | Through MP4 |
| --------------------------------- | ---------: | --------: | ----------: |
| Fresh prior-path control          |   11.143 s |   9.540 s |    16.632 s |
| Serial four-head chunks           |   13.788 s |  12.145 s |    19.359 s |
| Overlap, four-head chunks         |    9.306 s |   7.712 s |    14.913 s |
| Overlap, two-head chunks          |    9.309 s |   7.699 s |    14.853 s |
| Grouped overlap, four-head chunks |    9.186 s |   7.621 s |    14.806 s |
| Grouped overlap, two-head chunks  |    9.221 s |   7.711 s |    14.716 s |

The four-head grouped schedule wins on generation latency. Two heads do not
improve denoising; their slightly lower MP4 time is CPU-encoder variation.
Serial chunking is slower, so smaller attention calls alone do not explain
the gain. All 36 full-request video/audio latent comparisons are exact.

With GPU-resident pixels and NVENC added, the final six-request run has a warm
decoded-AV range of 8.943–9.012 s and median denoising time of 7.656 s.
Median stages are 0.200 s text encoding, 7.686 s denoising invocation,
1.033 s distributed video decoding, 0.063 s audio decoding and 0.782 s export.
Stage medians need not add to the median of whole requests. Peak allocated
memory is 18.886 GB on the main card and 16.871 GB on the auxiliary card.
All **42** full-request trajectory comparisons across seven arms are exact.

## Scheduling and lifetime

`attention_pipeline.py` splits independent heads, preserving every token,
reference prefix, modality order and unpadded sequence boundary. Each chunk
owns separate exported QKV and output buffers. A communication stream copies
the next QKV chunk while the compute stream processes attention. Return copies
for an earlier chunk can run while later attention is still executing.

The selected grouped schedule packs INT8 bytes directly into exported buffers,
publishes QKV chunks with one generation fence, and publishes a completion
event for each output chunk. A pair of host barriers per direction makes event
generations visible on every rank. Producer reuse waits for all consumers;
the compute stream waits for assembled output before the output projection.
Native peer copies explicitly initialize peer access. No quantization math,
attention selection, weights, steps or token positions change.

The older per-chunk schedule and serial control remain selectable. A two-shape
cache releases imported allocations collectively; the operator benchmark
exercises 20 asynchronous generations per reference case and three shapes
to force eviction. FP16/BF16 packet tests verify direct-buffer packing,
including zero padding and the large SP2 launch geometry.

The selected denoising trace spans 7.872 s and directly observes 1.279 s of
simultaneous IPC copies and attention. Disjoint time includes 2.092 s of
exposed IPC copies, 1.067 s attention, 1.973 s FP4/low-rank projections and
0.498 s host/event gaps. These categories and the remaining smaller bins
sum to the trace window; overlapping work is not counted twice. This is one
traced rank/process including its peer-copy contexts, not all-rank GPU work.
Nsight warns that its 13.3 tracing library predates the installed 13.4 driver;
the denoising capture reports no incomplete-event drops and every activity
has a launch annotation. Uninstrumented runs determine latency selection.

## GPU export

`distributed_decoder.py` can leave finalized uint8 pixels on GPU 0. Stock
temporal blending and pixel conversion remain unchanged. On both benchmark
latents, every GPU-resident output byte matches stock serial decoding.

`nvenc_export.py` supplies a CUDA RGB-to-ABGR surface to NVENC, then muxes
compressed H.264 packets and the unchanged AAC audio with PyAV. It uses P5,
QP18 and no B frames. The adapter is pinned to PyNvVideoCodec 3.0.0: this
version expects `cuda()` to return a CUDA-array-interface object and returns
packet dictionaries, unlike the older examples in the online guide.

The ABGR conversion produces full-range BT.709, while its elementary stream
leaves color metadata unspecified. Explicit MP4 color tags are necessary:
without them the decoder infers the wrong matrix/range. The untagged export
was rejected; the corrected path is checked against the same raw pixels.
Keep the pinned encoder's explicit `colorspace=bt601` conversion option:
omitting it also fails the pixel-error check. The output tags are based on
the measured decoded data, not an assumption that this option is a VUI tag.

This avoids host staging of raw video pixels. It still packs an ABGR surface
on the GPU and may copy/convert it internally in NVENC. Compressed video and
decoded audio reach the CPU for muxing. It is not a claim of zero copies
inside the encoder or zero CPU involvement.

The software CUDA export trace records 249 kernels and 124 device-to-device
copies totaling 511,967,232 bytes (the ABGR surfaces), with **no device-to-host
copy activities**. The raw RGB clip is 383,975,424 bytes. This supports the
no-host-pixel-staging claim while showing that encoder input copies remain.
An earlier short hardware-trace capture dropped incomplete events and was
discarded; it was not interpreted as proof of missing transfers.

Final output checks use the exact raw pixels from the current selected model:

| Clip                    | x264 RGB PSNR | NVENC RGB PSNR | x264 file | NVENC file |
| ----------------------- | ------------: | -------------: | --------: | ---------: |
| Violinist, seed 1003    |      38.80 dB |       42.14 dB |   5.27 MB |   10.72 MB |
| Pocket watch, seed 1004 |      41.17 dB |       43.59 dB |   2.70 MB |    4.33 MB |

These are codec-error metrics against identical uncompressed pixels, not
model-quality scores. NVENC QP18 spends more bytes than x264 CRF18 here.
Both files have 124 correctly timed frames at 24 fps, stereo 32 kHz audio,
finite samples and identical decoded AAC to the prior full pipeline.
Final raw pixels match stock-decoder output exactly. Sparse visual inspection
at one-second intervals found coherent frames and expected scene progression;
it is not a full perceptual or listening evaluation. Seventeen relevant GPU
regression tests and both distributed pipeline/reuse/eviction suites pass.

See [machine-readable evidence](OVERLAP_NVENC_RESULTS.json) for all warm
samples, source hashes, reference guards, profile bins and codec checks.

[NVENC accepts CUDA input](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/nvenc-video-encoder-api-prog-guide/index.html).
[nvJPEG](https://developer.nvidia.com/nvjpeg) handles JPEG images; it is not
the H.264/MP4 export path. The neural video decoder is also separate from
NVDEC, which decodes compressed video codecs rather than model latents.

## Reference-mode limits

Dedicated Ref2VA and VDN's FL2VA-based Ref2VA-like route remain distinct.
Their checkpoint/source, reference geometry and routing are preserved.
One/two mixed-aspect reference guards and head-pipeline reference-prefix
fixtures pass. VDN's window/linear attention is not replaced with dense VC,
and the FL2VA PDD adapter is not applied to the dedicated Ref2VA checkpoint.

Full-model reference fidelity and latency remain unvalidated, as recorded in
the prior plan. These are preservation checks, not a new claim that either
reference mode has passed complete eight-step generation acceptance.

## Reproduce and roll back

In the existing pinned environment, install the optional codec package without
changing the model stack: `python -m pip install --no-deps PyNvVideoCodec==3.0.0`.
The validated PyAV version is 17.1.0.

```sh
bash examples/h3/run_nunchux_fast.sh NEW_OUTPUT

# Same generation optimization with the earlier CPU encoder:
H3_EXPORT=libx264 bash examples/h3/run_nunchux_fast.sh NEW_OUTPUT

# Prior 11.2 s generation path and prior export:
H3_ATTENTION_PIPELINE=off H3_EXPORT=libx264 \
  bash examples/h3/run_nunchux_fast.sh NEW_OUTPUT

# Distributed operator, reuse and eviction validation:
python -m torch.distributed.run --standalone --nproc-per-node=7 \
  examples/h3/benchmark_attention_pipeline.py --comfy "$ROOT/ComfyUI" \
  --schedule grouped --output grouped-operators.json
```

Set `H3_RUN_ROOT` for a different installation. The packet/IPC path retains
its single-host Linux and pinned-PyTorch constraints. Latency measurements
describe this server and workload, not all resolutions, GPU counts or models.
