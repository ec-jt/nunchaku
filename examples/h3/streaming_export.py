"""Bounded GPU-frame handoff to NVENC, with independent audio decode/AAC work."""

import ctypes
import io
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction

import torch
from nvenc_export import CudaPlane


@contextmanager
def range_(label):
    torch.cuda.nvtx.range_push(label)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


@torch.inference_mode()
def encode_audio(decode, rate):
    import av

    started = time.perf_counter()
    with range_("stream:audio_decode"):
        audio = decode()
    decoded_at = time.perf_counter()
    if audio.device.type != "cpu" or audio.ndim != 2 or audio.shape[0] != 2 or not torch.isfinite(audio).all():
        raise ValueError("Expected finite decoded stereo audio on CPU")
    playback = (audio / max(1.0, audio.std().item() * 5)).clamp(-1, 1)
    memory = io.BytesIO()
    with range_("stream:audio_encode"), av.open(memory, "w", format="mp4") as container:
        stream = container.add_stream("aac", rate=rate)
        stream.layout = "stereo"
        for position in range(0, playback.shape[1], 1024):
            frame = av.AudioFrame.from_ndarray(
                playback[:, position : position + 1024].numpy().copy(), format="fltp", layout="stereo"
            )
            frame.sample_rate = rate
            frame.pts, frame.time_base = position, Fraction(1, rate)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return dict(
        audio=audio,
        bytes=memory.getvalue(),
        decoded_at=decoded_at,
        decode_seconds=decoded_at - started,
        encode_seconds=time.perf_counter() - decoded_at,
    )


def mux(bitstream, audio_bytes, count, path):
    import av

    with (
        av.open(io.BytesIO(bitstream), format="h264") as video,
        av.open(io.BytesIO(audio_bytes), format="mp4") as audio,
        av.open(str(path), "w") as output,
    ):
        vs = output.add_stream_from_template(video.streams.video[0])
        vs.time_base = Fraction(1, 24)
        vs.codec_context.colorspace = 1
        vs.codec_context.color_range = 2
        vs.codec_context.color_primaries = 1
        vs.codec_context.color_trc = 1
        aus = output.add_stream_from_template(audio.streams.audio[0])
        written = 0
        for packet in video.demux(video=0):
            if not packet.size:
                continue
            packet.pts = packet.dts = written
            packet.duration, packet.time_base = 1, Fraction(1, 24)
            packet.stream = vs
            output.mux(packet)
            written += 1
        if written != count:
            raise RuntimeError(f"Expected {count} NVENC frames, received {written}")
        for packet in audio.demux(audio=0):
            if packet.dts is None:
                continue
            packet.stream = aus
            output.mux(packet)


class StreamingAVExport:
    """One encoder thread owns its context/stream; finalized inputs stay immutable."""

    def __init__(self, width, height, count, device, rate, decode_audio, overlap_audio=True):
        if width % 2 or height % 2 or count <= 0:
            raise ValueError("NVENC requires positive frame count and even dimensions")
        self.width, self.height, self.count = width, height, count
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Specify a concrete CUDA device for the encoder")
        self.rate, self.decode_audio = rate, decode_audio
        self.origin = time.perf_counter()
        self.queue = queue.Queue(maxsize=2)
        self.cancel = threading.Event()
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="h3-av")
        self.submitted = 0
        self.submissions = []
        self.video = self.pool.submit(self._video)
        self.audio = None
        if overlap_audio:
            self.start_audio()

    def start_audio(self):
        if self.audio is None:
            self.audio = self.pool.submit(encode_audio, self.decode_audio, self.rate)

    def _put(self, value):
        while True:
            if self.video.done():
                self.video.result()  # Propagate worker failures instead of blocking a full queue.
                raise RuntimeError("Encoder finished before all input was submitted")
            try:
                self.queue.put(value, timeout=0.05)
                return
            except queue.Full:
                pass

    def submit(self, frames, start):
        if (
            frames.device != self.device
            or frames.dtype != torch.uint8
            or frames.ndim != 4
            or tuple(frames.shape[1:]) != (self.height, self.width, 3)
        ):
            raise ValueError("Expected finalized CUDA uint8 T/H/W/RGB frames")
        if start != self.submitted or start + len(frames) > self.count:
            raise ValueError("Finalized frame batches must be ordered, complete and non-overlapping")
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.device))
        self._put((frames, ready, start))
        self.submissions.append(
            dict(start=start, frames=len(frames), submitted_seconds=time.perf_counter() - self.origin)
        )
        self.submitted += len(frames)

    @torch.inference_mode()
    def _video(self):
        import PyNvVideoCodec as nvc

        if nvc.__version__ != "3.0.0":
            raise RuntimeError("Streaming encoder requires PyNvVideoCodec==3.0.0")
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream(device=self.device)
            # A pooled stream alone need not bind a context on a new host
            # thread. Launch the surface initialization before querying it.
            with torch.cuda.stream(stream):
                rgba = torch.empty(self.height, self.width, 4, dtype=torch.uint8, device=self.device)
                rgba[..., 3].fill_(255)
            driver = ctypes.CDLL("libcuda.so.1")
            driver.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            context = ctypes.c_void_p()
            status = driver.cuCtxGetCurrent(ctypes.byref(context))
            if status or not context.value:
                raise RuntimeError(f"Cannot get the encoder CUDA context: {status}")
            with range_("stream:encoder_initialize"):
                encoder = nvc.CreateEncoder(
                    self.width,
                    self.height,
                    "ABGR",
                    False,
                    gpu_id=self.device.index,
                    cudacontext=context.value,
                    cudastream=stream.cuda_stream,
                    codec="h264",
                    preset="P5",
                    tuning_info="high_quality",
                    rc="constqp",
                    constqp=18,
                    fps=24,
                    gop=self.count,
                    bf=0,
                    colorspace="bt601",
                    repeatspspps=1,
                )
            initialized_at = time.perf_counter()
            packets, batches = [], []
            try:
                with torch.cuda.stream(stream):
                    wrapper = CudaPlane(rgba)
                    while True:
                        if self.cancel.is_set():
                            raise RuntimeError("Streaming export cancelled")
                        try:
                            item = self.queue.get(timeout=0.05)
                        except queue.Empty:
                            continue
                        if item is None:
                            break
                        frames, ready, start = item
                        begin = time.perf_counter()
                        stream.wait_event(ready)
                        frames.record_stream(stream)
                        with range_(f"stream:encode_frames:{start}:{len(frames)}"):
                            for frame in frames:
                                rgba[..., :3].copy_(frame)
                                packets.extend(bytes(packet["data"]) for packet in encoder.Encode(wrapper))
                        batches.append(
                            dict(
                                start=start,
                                frames=len(frames),
                                begin_seconds=begin - self.origin,
                                end_seconds=time.perf_counter() - self.origin,
                            )
                        )
                        del frames, item
                    with range_("stream:encoder_flush"):
                        packets.extend(bytes(packet["data"]) for packet in encoder.EndEncode())
            finally:
                stream.synchronize()
                del encoder
        return dict(
            bytes=b"".join(packets),
            batches=batches,
            initialize_seconds=initialized_at - self.origin,
            completed_seconds=time.perf_counter() - self.origin,
        )

    def finish(self, path):
        if self.submitted != self.count:
            self.abort()
            raise RuntimeError(f"Expected {self.count} finalized frames, submitted {self.submitted}")
        self.start_audio()
        try:
            self._put(None)
            video, audio = self.video.result(), self.audio.result()
            before_mux = time.perf_counter()
            with range_("stream:final_mux"):
                mux(video["bytes"], audio["bytes"], self.count, path)
            details = dict(
                backend="streaming_pynvvideocodec_nvenc",
                version="3.0.0",
                codec="h264",
                preset="P5",
                qp=18,
                color_matrix="bt709",
                color_range="full",
                input_conversion_option="bt601",
                input_device=str(self.device),
                host_raw_video_bytes=0,
                compressed_video_bytes=len(video["bytes"]),
                compressed_audio_container_bytes=len(audio["bytes"]),
                frames=self.count,
                queue_capacity=2,
                submissions=self.submissions,
                encoded_batches=video["batches"],
                encoder_initialize_seconds=video["initialize_seconds"],
                video_completed_seconds=video["completed_seconds"],
                audio_decode_seconds=audio["decode_seconds"],
                audio_encode_seconds=audio["encode_seconds"],
                audio_decoded_seconds=audio["decoded_at"] - self.origin,
                mux_seconds=time.perf_counter() - before_mux,
                note="Overlapping intervals are not additive. GPU input surface copies remain; raw pixels never visit CPU.",
            )
            return audio["audio"], audio["decoded_at"], details
        except BaseException:
            self.cancel.set()
            raise
        finally:
            self.pool.shutdown(wait=True)

    def abort(self):
        self.cancel.set()
        self.pool.shutdown(wait=True)


@torch.inference_mode()
def run_postprocess(decoder, video_latents, decode_audio, rate, result, path, device, overlap_audio=True):
    started = time.perf_counter()
    export = StreamingAVExport(
        result["width"], result["height"], result["frames"], device, rate, decode_audio, overlap_audio
    )
    try:
        with range_("stream:video_decode"):
            frames = decoder.decode(video_latents, uint8=True, output_device=device, on_frames=export.submit)
            torch.cuda.current_stream(device).synchronize()
        video_ready = time.perf_counter()
        frames = frames.flatten(0, 1)[: result["frames"]]
        export.start_audio()
        audio, audio_ready, details = export.finish(path)
    except BaseException:
        export.abort()
        raise
    return (
        frames,
        audio,
        max(video_ready, audio_ready),
        dict(
            post_denoise_streaming=time.perf_counter() - started,
            video_vae_distributed=video_ready - started,
            audio_vae_resident=details["audio_decode_seconds"],
            audio_encode_overlapped=details["audio_encode_seconds"],
            final_mux=details["mux_seconds"],
        ),
        details,
    )
