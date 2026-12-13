"""Attribute a single-process Nsight SQLite trace using launch-time NVTX ranges.

Reports disjoint device timeline bins: simultaneous categories are explicitly an
overlap bin, never added twice to clip latency. NCCL kernel residence includes
peer waiting and is not a measurement of bytes-on-wire transfer time.
"""

import argparse
import collections
import json
import re
import sqlite3
from pathlib import Path


def classify(name, labels, component, full_name=""):
    joined = "|".join(labels)
    if "nccl" in name.lower():
        return "NCCL (transfer and peer wait)"
    if "collective:ipc_peer_exchange" in joined:
        return "IPC peer exchange and staging copies"
    if name.startswith("memcpy:"):
        return "device memory copies"
    if component != "dit":
        # Some Comfy linear_input_act calls bypass module.forward. The kernel
        # name distinguishes their GEMMs from the surrounding attention module.
        if "gemm" in full_name.lower():
            return "matrix multiplications"
        if "flash_fwd" in name or "attn_kernel" in name:
            return "attention kernel"
        if "rope_kernel" in name:
            return "RoPE"
        if "norm_kernel" in name:
            return "normalization"
        if re.search(r"Conv[123]d|ConvTranspose|CausalConv", joined):
            return "convolutions"
        if "Norm" in joined:
            return "normalization"
        if "Attention" in joined or "attn" in joined:
            return "attention"
        if "Linear" in joined:
            return "linears"
        return "other device work"
    if "transport:pack_exchange_unpack" in joined:
        return "transport quantization/packing/unpacking"
    if "attention:kernel_and_preprocessing" in joined:
        return "attention and its preprocessing"
    if "projection:native_" in joined:
        return "FP4 projections (including low-rank branch)"
    if re.search(r"blocks\.\d+\.(attn\.(qkv_proj|out_proj)|mlp\.fc[12])", joined):
        return "FP6 projections" if "MXFP6Linear" in joined else "FP4 projections (including low-rank branch)"
    if "final_layer" in joined:
        return "output heads"
    if "_mod_" in joined or "Norm" in joined or "rms_rope" in name.lower():
        return "normalization, modulation, RoPE"
    if "blocks." in joined:
        return "other block work (activation/layout)"
    return "embedding, sampler, other"


def analyze(path, component):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    strings = dict(db.execute("SELECT id,value FROM StringIds"))
    ranges = collections.defaultdict(list)
    outer = []
    for row in db.execute("SELECT start,end,text,textId,globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL"):
        label = row["text"] or strings.get(row["textId"], "")
        ranges[row["globalTid"]].append((row["start"], row["end"], label))
        if label.startswith(("sample:traced_full_clip", "stage:")):
            outer.append((row["start"], row["end"]))
    if len(outer) != 1:
        raise ValueError(f"Expected one captured stage, found {outer}")
    lo, hi = outer[0]
    for values in ranges.values():
        values.sort()
    pointers, active = collections.defaultdict(int), collections.defaultdict(list)
    launches, api_stats = {}, collections.defaultdict(lambda: [0, 0])
    for row in db.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start"):
        t, tid = row["start"], row["globalTid"]
        values, pointer = ranges[tid], pointers[tid]
        while pointer < len(values) and values[pointer][0] <= t:
            active[tid].append(values[pointer])
            pointer += 1
        pointers[tid] = pointer
        active[tid] = [r for r in active[tid] if r[1] > t]
        labels = [r[2] for r in sorted(active[tid], key=lambda r: r[1] - r[0], reverse=True)]
        # Nsight globalTid combines the process in upper bits and thread in lower 24 bits.
        launches[(tid & ~0xFFFFFF, row["correlationId"])] = labels
        if lo <= t < hi:
            stat = api_stats[strings[row["nameId"]]]
            stat[0] += 1
            stat[1] += row["end"] - t
    events, stats, module_stats = collections.defaultdict(list), {}, {}
    matched, unmatched = 0, 0
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for table in ("KERNEL", "MEMCPY", "MEMSET"):
        full = "CUPTI_ACTIVITY_KIND_" + table
        if full not in tables:
            continue
        for row in db.execute(f"SELECT * FROM {full} WHERE end > ? AND start < ?", (lo, hi)):
            start, end = max(lo, row["start"]), min(hi, row["end"])
            labels = launches.get((row["globalPid"], row["correlationId"]), [])
            if labels:
                matched += 1
            else:
                unmatched += 1
            name = (
                strings[row["shortName"]]
                if table == "KERNEL"
                else (f"memcpy:{row['copyKind']}" if table == "MEMCPY" else "memset")
            )
            full_name = strings[row["demangledName"]] if table == "KERNEL" else name
            category = classify(name, labels, component, full_name)
            device = row["deviceId"]
            events[device].extend(((start, 1, category), (end, -1, category)))
            key = (category, name)
            stat = stats.setdefault(key, [0, 0])
            stat[0] += 1
            stat[1] += end - start
            module = next((label for label in reversed(labels) if label.startswith("module:")), "unannotated")
            module_stats[module] = module_stats.get(module, 0) + end - start

    def timeline(changes):
        counts, bins, previous = collections.Counter(), collections.Counter(), lo
        for t, delta, category in sorted(changes):
            names = sorted(k for k, v in counts.items() if v)
            label = names[0] if len(names) == 1 else ("overlap: " + " + ".join(names) if names else "idle / host gaps")
            bins[label] += t - previous
            counts[category] += delta
            previous = t
        bins["idle / host gaps"] += hi - previous
        if sum(bins.values()) != hi - lo:
            raise AssertionError("Device timeline did not reconcile")
        return {k: v / 1e9 for k, v in bins.most_common() if v}

    timelines = {device: timeline(changes) for device, changes in events.items()}
    # Peer copies can be attributed to the source GPU's context even when
    # rank zero is the receiver. Their intervals are not idle CPU time.
    all_contexts = timeline([event for changes in events.values() for event in changes])
    return {
        "source": str(path),
        "component": component,
        "window_seconds": (hi - lo) / 1e9,
        "activity_launch_annotations_matched": matched,
        "activity_launch_annotations_missing": unmatched,
        "disjoint_device_seconds": timelines,
        "disjoint_all_contexts_seconds": all_contexts,
        "kernel_work": [
            dict(category=k[0], name=k[1], count=v[0], summed_seconds=v[1] / 1e9)
            for k, v in sorted(stats.items(), key=lambda item: -item[1][1])
        ],
        "top_modules_summed_seconds": {
            k: v / 1e9 for k, v in sorted(module_stats.items(), key=lambda item: -item[1])[:50]
        },
        "cuda_api": {
            k: dict(count=v[0], summed_host_seconds=v[1] / 1e9)
            for k, v in sorted(api_stats.items(), key=lambda item: -item[1][1])
        },
        "note": "One traced rank/process. Disjoint timeline bins sum to the captured stage wall time. "
        "The all-context union includes this process's peer-device copies, not other ranks' compute. "
        "Uncovered intervals can include host gaps, event waits or untraced peer activity. "
        "Kernel/module/API sums are work totals, not additive latency; NCCL includes peer waits.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite")
    parser.add_argument("--component", choices=["dit", "text", "video", "audio"], required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = analyze(args.sqlite, args.component)
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "window_seconds",
                    "disjoint_device_seconds",
                    "activity_launch_annotations_matched",
                    "activity_launch_annotations_missing",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
