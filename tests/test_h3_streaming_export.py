"""Asynchronous finalized-frame handoff, codec identity and failure cleanup."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/h3"))
from nvenc_export import export_mp4
from streaming_export import StreamingAVExport

if not torch.cuda.is_available():
    pytest.skip("CUDA/NVENC required", allow_module_level=True)
av = pytest.importorskip("av")
pytest.importorskip("PyNvVideoCodec")


def decode(path, kind):
    with av.open(str(path)) as container:
        frames = list(container.decode(**{kind: 0}))
        if kind == "video":
            return [float(f.pts * f.time_base) for f in frames], np.stack(
                [f.to_ndarray(format="rgb24") for f in frames]
            )
        return np.concatenate([f.to_ndarray() for f in frames], axis=1)


@pytest.mark.parametrize("audio_overlap", [False, True])
@torch.inference_mode()
def test_streamed_frames_and_aac_match_serial(tmp_path, audio_overlap):
    torch.manual_seed(921)
    frames = torch.randint(0, 256, (9, 3, 128, 256), dtype=torch.uint8, device="cuda").permute(0, 2, 3, 1)
    audio = torch.randn(2, 12000) * 0.05
    serial, streamed = tmp_path / "serial.mp4", tmp_path / "streamed.mp4"
    export_mp4(frames, audio, 32000, serial)
    job = StreamingAVExport(256, 128, 9, frames.device, 32000, lambda: audio, audio_overlap)
    producer = torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(producer):
            # Different nonuniform chunk boundaries; no host synchronization.
            for start, stop in ((0, 1), (1, 4), (4, 9)):
                staged = frames[start:stop].clone()
                job.submit(staged, start)
        actual_audio, _, record = job.finish(streamed)
    except BaseException:
        job.abort()
        raise
    assert torch.equal(actual_audio, audio)
    assert record["frames"] == 9 and record["host_raw_video_bytes"] == 0
    old_pts, old_video = decode(serial, "video")
    new_pts, new_video = decode(streamed, "video")
    assert old_pts == new_pts
    assert np.array_equal(old_video, new_video)
    assert np.array_equal(decode(serial, "audio"), decode(streamed, "audio"))


def test_worker_failure_reaches_submit_without_queue_deadlock(monkeypatch):
    def fail(self):
        raise RuntimeError("encoder failed")

    monkeypatch.setattr(StreamingAVExport, "_video", fail)
    job = StreamingAVExport(256, 128, 1, torch.device("cuda", 0), 32000, lambda: None, False)
    try:
        with pytest.raises(RuntimeError, match="encoder failed"):
            job.video.result(timeout=5)
        with pytest.raises(RuntimeError, match="encoder failed"):
            job.submit(torch.zeros(1, 128, 256, 3, dtype=torch.uint8, device="cuda"), 0)
    finally:
        job.abort()


def test_missing_frames_abort_worker():
    job = StreamingAVExport(256, 128, 2, torch.device("cuda", 0), 32000, lambda: None, False)
    with pytest.raises(RuntimeError, match="submitted 0"):
        job.finish("unused.mp4")
    assert job.video.done()
