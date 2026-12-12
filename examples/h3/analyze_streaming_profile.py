"""Measure post-denoising CPU ranges, GPU overlap and host-copy traffic."""

import argparse
import collections
import json
import sqlite3
from pathlib import Path


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def seconds(intervals):
    return sum(end - start for start, end in union(intervals)) / 1e9


def overlap(left, right):
    left, right = union(left), union(right)
    a = b = 0
    total = 0
    while a < len(left) and b < len(right):
        total += max(0, min(left[a][1], right[b][1]) - max(left[a][0], right[b][0]))
        if left[a][1] < right[b][1]:
            a += 1
        else:
            b += 1
    return total / 1e9


def analyze(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    strings = dict(db.execute("SELECT id,value FROM StringIds"))
    ranges, by_name = collections.defaultdict(list), collections.defaultdict(list)
    for row in db.execute("SELECT start,end,text,textId,globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL"):
        label = row["text"] or strings.get(row["textId"], "")
        ranges[row["globalTid"]].append((row["start"], row["end"], label))
        by_name[label].append((row["start"], row["end"]))
    assert len(by_name["stage:post_denoise"]) == 1
    lo, hi = by_name["stage:post_denoise"][0]
    launches = {}
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table not in tables:
            continue
        for row in db.execute(f"SELECT start,globalTid,correlationId FROM {table}"):
            labels = [label for start, end, label in ranges[row["globalTid"]] if start <= row["start"] < end]
            launches[(row["globalTid"] & ~0xFFFFFF, row["correlationId"])] = labels
    work, copies = collections.defaultdict(list), collections.defaultdict(lambda: dict(count=0, bytes=0))
    for kind in ("KERNEL", "MEMCPY", "MEMSET"):
        table = "CUPTI_ACTIVITY_KIND_" + kind
        if table not in tables:
            continue
        for row in db.execute(f"SELECT * FROM {table} WHERE end > ? AND start < ?", (lo, hi)):
            labels = launches.get((row["globalPid"], row["correlationId"]), [])
            stream_label = next((label for label in labels if label.startswith("stream:")), "unannotated")
            category = stream_label.split(":")[1] if stream_label != "unannotated" else stream_label
            work[f"gpu{row['deviceId']}:{category}"].append((max(lo, row["start"]), min(hi, row["end"])))
            if kind == "MEMCPY":
                # CUPTI: 1 HtoD, 2 DtoH, 8 DtoD, 10 PtoP.
                direction = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}.get(row["copyKind"], str(row["copyKind"]))
                value = copies[f"{category}:{direction}"]
                value["count"] += 1
                value["bytes"] += row["bytes"]
    video = work["gpu0:video_decode"]
    audio = work["gpu7:audio_decode"]
    encode = work["gpu0:encode_frames"]
    cpu_encode = [span for name, spans in by_name.items() if name.startswith("stream:encode_frames:") for span in spans]
    cpu_video = by_name["stream:video_decode"]
    cpu_audio = by_name["stream:audio_decode"] + by_name["stream:audio_encode"]
    nvvideo = {
        name: db.execute(f'SELECT COUNT(*) FROM "{name}" WHERE end > start').fetchone()[0]
        for name in tables
        if "NVVIDEO" in name.upper() or "NV_VIDEO" in name.upper()
    }
    diagnostics = (
        [dict(row) for row in db.execute("SELECT * FROM DIAGNOSTIC_EVENT")] if "DIAGNOSTIC_EVENT" in tables else []
    )
    return dict(
        source=str(path),
        window_seconds=(hi - lo) / 1e9,
        cpu_ranges=[
            dict(name=name, start_seconds=(start - lo) / 1e9, end_seconds=(end - lo) / 1e9)
            for name, spans in by_name.items()
            if name.startswith("stream:")
            for start, end in spans
        ],
        cpu_video_decode_and_encode_overlap_seconds=overlap(cpu_video, cpu_encode),
        cpu_video_decode_and_audio_overlap_seconds=overlap(cpu_video, cpu_audio),
        gpu_work_union_seconds={name: seconds(spans) for name, spans in work.items()},
        gpu_video_decode_and_audio_overlap_seconds=overlap(video, audio),
        gpu_video_decode_and_export_overlap_seconds=overlap(video, encode),
        cuda_copies=dict(copies),
        nvvideo_api_events=nvvideo,
        diagnostics=diagnostics,
        note="One process, GPUs 0 and 7 plus its communication contexts. CPU ranges include waits; their overlap does not prove simultaneous NVENC hardware execution. GPU overlap uses captured CUDA activities only. Work totals are not additive latency. Profiled timings do not select the preset.",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.sqlite)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("cpu_ranges", "diagnostics")}, indent=2))


if __name__ == "__main__":
    main()
