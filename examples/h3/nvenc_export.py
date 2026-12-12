"""GPU-resident RGB input to NVENC, followed by compressed-stream/AAC muxing.

No raw video frame visits host memory. RGB is packed into an ABGR CUDA input
surface; the codec may copy/convert that surface internally. This is not a
claim that the hardware encoder has no internal device-to-device copies.
"""

import ctypes
import io
import time
from fractions import Fraction

import torch


class CudaPlane:
    def __init__(self, tensor):
        self.tensor = tensor
        self.__cuda_array_interface__ = {
            "shape": tuple(tensor.shape),
            "strides": tuple(stride * tensor.element_size() for stride in tensor.stride()),
            "typestr": "|u1",
            "data": (tensor.data_ptr(), False),
            "version": 3,
            "stream": torch.cuda.current_stream(tensor.device).cuda_stream or 1,
        }

    def cuda(self):
        # PyNvVideoCodec 3.0 calls cuda() and reads the returned object's CAI.
        # Older documentation shows a list of planes, which 3.0 rejects.
        return self


@torch.inference_mode()
def export_mp4(frames, audio, rate, path, qp=18):
    import av
    import PyNvVideoCodec as nvc

    if nvc.__version__ != "3.0.0":
        raise RuntimeError("This GPU export adapter is validated with PyNvVideoCodec==3.0.0")

    if frames.device.type != "cuda" or frames.dtype != torch.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("NVENC export requires GPU uint8 frames in T/H/W/RGB layout")
    if audio.device.type != "cpu" or audio.ndim != 2 or audio.shape[0] != 2:
        raise ValueError("Expected decoded stereo audio on CPU")
    count, height, width, _ = frames.shape
    if width % 2 or height % 2:
        raise ValueError("H.264 4:2:0 output requires even dimensions")
    started = time.perf_counter()
    with torch.cuda.device(frames.device):
        producer = torch.cuda.current_stream(frames.device)
        stream = torch.cuda.Stream(device=frames.device)
        stream.wait_stream(producer)
        frames.record_stream(stream)
        driver = ctypes.CDLL("libcuda.so.1")
        driver.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        context = ctypes.c_void_p()
        status = driver.cuCtxGetCurrent(ctypes.byref(context))
        if status or not context.value:
            raise RuntimeError(f"Cannot get the active CUDA context for NVENC: {status}")
        encoder = nvc.CreateEncoder(
            width,
            height,
            "ABGR",
            False,
            gpu_id=frames.device.index,
            cudacontext=context.value,
            cudastream=stream.cuda_stream,
            codec="h264",
            preset="P5",
            tuning_info="high_quality",
            rc="constqp",
            constqp=qp,
            fps=24,
            gop=count,
            bf=0,
            # Keep the pinned encoder's explicit conversion option. Its
            # measured output needs the BT.709/full-range MP4 tags below.
            colorspace="bt601",
            repeatspspps=1,
        )
        with torch.cuda.stream(stream):
            rgba = torch.empty(height, width, 4, device=frames.device, dtype=torch.uint8)
            rgba[..., 3].fill_(255)
            wrapper = CudaPlane(rgba)
            packets = []
            for frame in frames:
                rgba[..., :3].copy_(frame)
                packets.extend(bytes(packet["data"]) for packet in encoder.Encode(wrapper))
            packets.extend(bytes(packet["data"]) for packet in encoder.EndEncode())
        stream.synchronize()
        del encoder
    bitstream = b"".join(packets)
    encoded_seconds = time.perf_counter() - started
    playback = (audio / max(1.0, audio.std().item() * 5)).clamp(-1, 1)
    video_packets = 0
    with av.open(io.BytesIO(bitstream), format="h264") as source, av.open(str(path), "w") as container:
        vs = container.add_stream_from_template(source.streams.video[0])
        vs.time_base = Fraction(1, 24)
        # The pinned ABGR path produces full-range BT.709 YUV. Its elementary
        # stream leaves these fields unspecified; without container tags,
        # players infer limited-range BT.601 and visibly distort the colours.
        vs.codec_context.colorspace = 1
        vs.codec_context.color_range = 2
        vs.codec_context.color_primaries = 1
        vs.codec_context.color_trc = 1
        aus = container.add_stream("aac", rate=rate)
        aus.layout = "stereo"
        for packet in source.demux(video=0):
            if not packet.size:
                continue
            packet.pts = packet.dts = video_packets
            packet.duration, packet.time_base = 1, Fraction(1, 24)
            packet.stream = vs
            container.mux(packet)
            video_packets += 1
        if video_packets != count:
            raise RuntimeError(f"NVENC produced {video_packets} access units for {count} frames")
        for position in range(0, playback.shape[1], 1024):
            frame = av.AudioFrame.from_ndarray(
                playback[:, position : position + 1024].numpy().copy(), format="fltp", layout="stereo"
            )
            frame.sample_rate = rate
            frame.pts, frame.time_base = position, Fraction(1, rate)
            for packet in aus.encode(frame):
                container.mux(packet)
        for packet in aus.encode():
            container.mux(packet)
    return dict(
        backend="pynvvideocodec_nvenc",
        version=nvc.__version__,
        codec="h264",
        preset="P5",
        qp=qp,
        input_format="ABGR",
        input_device=str(frames.device),
        input_conversion_option="bt601",
        color_matrix="bt709",
        color_range="full",
        host_raw_video_bytes=0,
        compressed_video_bytes=len(bitstream),
        frames=video_packets,
        encode_seconds=encoded_seconds,
        mux_audio_seconds=time.perf_counter() - started - encoded_seconds,
        note="No host pixel staging; GPU surface packing and encoder-internal copies/conversion remain possible.",
    )
