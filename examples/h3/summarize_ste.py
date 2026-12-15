"""Verify the saved STE experiment and summarize all arms, including failed tests."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def summarize_training(folder):
    data = read(folder / "training-audit.json")
    j = data["joint"]
    for arm, files in [
        (
            "joint",
            dict(training="train_ste", backward="ste_backward", objective="ste_objective", adapter="rollout_adapter"),
        ),
        ("branch", dict(training="train_ste_branch", adapter="ste_adapter")),
    ]:
        cfg = data[arm]["config"]
        assert cfg["gate_sha256"] == digest(folder / "gate.json")
        for key, name in files.items():
            assert cfg[key + "_sha256"] == digest(HERE / (name + ".py")), name

    base = {r["index"]: r["loss"] for r in j["base"]}
    trials = j["search"] + j["balanced"]["rows"][1:]
    selection = set(j["config"]["validation"])
    assert len(trials) == 12 and len(base) == 7
    counts = dict(pairs=0, lower_loss=0, lower_hand_term=0)
    for trial in trials:
        assert {r["index"] for r in trial["rows"]} == set(base)
        for r in trial["rows"]:
            counts["pairs"] += 1
            counts["lower_loss"] += int(r["loss"] < base[r["index"]])
            counts["lower_hand_term"] += int(mean(r["crops"].values()) < base[r["index"]])

    drift = {}
    for stream in ("video", "audio"):
        values = [mean(r[stream + "_drift"] for r in t["rows"] if r["index"] in selection) for t in trials]
        drift[stream] = [min(values), max(values)]
    return dict(comparisons=counts, selection_mean_drift_range=drift, joint_accepted=j["decision"]["accepted"])


def by_file(folder, name):
    rows = read(folder / name)["rows"]
    indexed = {Path(r["path"]).name: r for r in rows}
    assert len(indexed) == len(rows)
    return indexed


def summarize_media(folder, rows, renders=78, voice_clips=12):
    media = by_file(folder, "media.json")
    speech = by_file(folder, "speech.json")
    sync = by_file(folder, "lipsync/results.json")
    assert len(media) == len(rows) == renders
    assert len(speech) == voice_clips and speech.keys() == sync.keys()
    speakers = []
    for i, r in enumerate(rows):
        name = f"pipeline-{i}.mp4"
        assert r["position"] == i
        item = media[name]
        assert item["frames"] == 124 and item["size"] == [1344, 768] and item["fps"] == 24
        assert item["video_timestamps_uniform"] and item["video_start"] == item["audio_start"] == 0
        assert item["stereo"] and item["sample_rate"] == 32000 and item["audio_finite"]
        assert abs(item["audio_duration"] - item["video_duration"]) < 1 / 24
        q = r["request"]
        if q["repeat"] == 0 and q["index"] in (1, 4):
            asr = speech[name]["asr"]
            assert not asr["expected_text_supplied"]
            tracks = [{k: v for k, v in t.items() if k != "mean_distance_by_offset"} for t in sync[name]["tracks"]]
            speakers.append(
                dict(
                    position=i,
                    seed=q["seed"],
                    arm=q["arm"],
                    model=asr["model"],
                    transcript=asr["transcript"].strip(),
                    tracks=tracks,
                )
            )
    assert len(speakers) == len(speech)
    return dict(
        checked=len(media),
        max_clipping_fraction=max(x["clipping_fraction"] for x in media.values()),
        min_stereo_difference_rms=min(x["stereo_difference_rms"] for x in media.values()),
        syncnet={k: v for k, v in read(folder / "lipsync/results.json").items() if k != "rows"},
        speech=speakers,
    )


def verify_viewer(folder, rows, per_group=5):
    review = folder / "review"
    groups = read(review / "manifest.json")["groups"]
    assert len(groups) == 11
    rendered = set()
    for g in groups:
        assert len(g["clips"]) == per_group
        for clip in g["clips"]:
            assert digest(review / clip["file"]) == clip["sha256"]
            assert (review / clip["poster"]).stat().st_size > 0
            rendered.add(clip["sha256"])
    required = {r["sha256"]["mp4"] for r in rows if r["request"]["repeat"] == 0}
    assert required <= rendered
    return dict(groups=len(groups), unique_mp4=len(rendered), current_run=len(required))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    folder = parser.parse_args().study
    report = read(folder / "serving-audit.json")
    assert not report["issues"]
    output = dict(training=summarize_training(folder), viewer=verify_viewer(folder, report["rows"]))
    output["review_means"] = {}
    for arm, checks in [("joint", "joint_checks"), ("final_step", "checks")]:
        results = report[checks]
        assert len(results) == 8
        output["review_means"][arm] = dict(
            video_relative_l2=mean(r["latent_relative_l2"]["video"] for r in results),
            audio_relative_l2=mean(r["latent_relative_l2"]["audio"] for r in results),
            waveform_relative_l2=mean(r["waveform_relative_l2"] for r in results),
            raw_psnr_vs_control=mean(r["raw_psnr_vs_control"] for r in results),
        )
    output["endpoint_failures"] = read(folder / "endpoint-audit.json")["failures"]
    output["media"] = summarize_media(folder, report["rows"])
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
