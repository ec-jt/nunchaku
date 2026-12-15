"""Validate the saved matched experiment and print paired sensitivity results. CPU only."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent / "results"
LABELS = {
    ("bf16", "bf16", "bf16"): "BF16",
    ("bf16", "bf16", "vc"): "BF16+VC",
    ("fp4", "fp4", "bf16"): "FP4",
    ("fp4", "fp4", "vc"): "FP4+VC",
    ("fp4", "bf16", "vc"): "FP4-attn-proj+VC",
    ("bf16", "fp4", "vc"): "FP4-MLP+VC",
}
INDICES = (8, 9, 10)


def at(row, key, site):
    return row[key][row["boundaries"].index(str(site))]


def audit(data, prior_path):
    old = json.loads(prior_path.read_text())
    assert hashlib.sha256(prior_path.read_bytes()).hexdigest() == data["prior"]
    assert data["checkpoint"] == old["checkpoint"]
    assert (data["task"], data["steps"], data["step"], data["sp"], data["packets"], data["scale"]) == (
        "t2va",
        8,
        5,
        7,
        "bf16",
        0.0001,
    )
    assert [x["index"] for x in data["inputs"]] == list(INDICES)
    assert len(data["rows"]) == len(INDICES) * len(LABELS)
    grouped = {label: [] for label in LABELS.values()}
    sites = ["input"]
    for j in range(1, 51):
        if j <= 2:
            sites.extend(
                f"{j}.{suffix}" for suffix in ("qkv_in", "qkv_out", "attended", "out_proj", "after_attention_residual")
            )
        sites.append(str(j))
    for case in data["inputs"]:
        i = case["index"]
        prior = next(r for r in old["rows"] if r["index"] == i and r["packets"] == "bf16")
        assert case["seed"] == 6100 + i and case["input_changes"] == prior["input_changes"]
        assert case["original"] != case["edited"] and 0 < case["relative_l2"] < 1e-7
        rows = [r for r in data["rows"] if r["index"] == i]
        assert len(rows) == len(LABELS)
        seen = set()
        for r in rows:
            label = LABELS[r["attention_projections"], r["mlp"], r["attention"]]
            assert label not in seen and r["exact_replay"]
            seen.add(label)
            assert r["boundaries"] == sites
            assert len(r["changed_tokens"]) == len(r["changed_elements"]) == len(r["relative_l2"]) == len(sites)
            assert all(0 <= t <= min(e, r["tokens"]) for t, e in zip(r["changed_tokens"], r["changed_elements"]))
            assert all(
                math.isfinite(v) and v >= 0 for v in r["relative_l2"] + [r["video_velocity"], r["audio_velocity"]]
            )
            if label == "FP4+VC":
                assert r["prior_matched"] and abs(r["video_velocity"] - prior["video_velocity"]) < 1e-7
                for key in ("relative_l2", "changed_elements", "changed_tokens"):
                    for j in range(51):
                        new = at(r, key, j or "input")
                        assert abs(new - prior[key][j]) < 1e-7
            grouped[label].append(r)
        # A change downstream must not affect the first block's earlier measurements.
        for a in rows:
            for b in rows:
                assert a["tokens"] == b["tokens"] == 37770
                last = "1.qkv_in"
                if a["attention_projections"] == b["attention_projections"]:
                    last = "1.qkv_out"
                    if a["attention"] == b["attention"]:
                        last = "1.after_attention_residual"
                stop = sites.index(last) + 1
                for key in ("relative_l2", "changed_elements", "changed_tokens"):
                    assert a[key][:stop] == b[key][:stop]
        assert len({r["clean_sha256"][0] for r in rows}) == len(rows)
        assert len({r["edited_sha256"][0] for r in rows}) == len(rows)
    return grouped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, nargs="?", default=HERE / "step5-precision.json")
    parser.add_argument("--prior", type=Path, default=HERE / "rollout-loss-layers.json")
    args = parser.parse_args()
    data = json.loads(args.result.read_text())
    groups = audit(data, args.prior)
    print("Relative L2 in percent, paired against each configuration's own clean prediction")
    print("Configuration           6108      6109      6110     video     audio")
    video = {}
    for name, rows in groups.items():
        video[name] = [100 * r["video_velocity"] for r in rows]
        numbers = video[name] + [mean(video[name]), 100 * mean(r["audio_velocity"] for r in rows)]
        print(f"{name:20s}" + "".join(f"{v:10.5f}" for v in numbers))
    print("Paired changes in percentage points")
    for x, y in (("FP4", "BF16"), ("FP4+VC", "BF16+VC"), ("BF16+VC", "BF16"), ("FP4+VC", "FP4"), ("FP4+VC", "BF16")):
        delta = [a - b for a, b in zip(video[x], video[y])]
        print(x, "minus", y, round(mean(delta), 5), [round(d, 5) for d in delta])
    print("Mean hidden relative L2 in percent", *groups)
    for site in groups["BF16"][0]["boundaries"]:
        print(f"{site:28s}", *(f"{100*mean(at(r,'relative_l2',site) for r in rows):10.6f}" for rows in groups.values()))
    print("Mean changed tokens at the first 13 boundaries", *groups)
    for site in groups["BF16"][0]["boundaries"][:13]:
        print(f"{site:28s}", *(f"{mean(at(r,'changed_tokens',site) for r in rows):10.1f}" for rows in groups.values()))


if __name__ == "__main__":
    main()
