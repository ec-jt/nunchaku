"""Failure-path tests for the motion experiment and resident serving audit."""

import json

import pytest
import torch
from audit_motion import pci, summarize
from audit_motion_checks import VARIANTS, check
from train_motion import check_gate
from train_smd_recovery import digest


@pytest.mark.parametrize("field", ["loss", "detail"])
def test_failed_score_overrides_pass_flag(tmp_path, field):
    pairs = {str(i): dict(index=i, split="training" if i < 6 else "validation") for i in range(10)}
    torch.save(pairs, tmp_path / "pairs.pt")

    def view():
        return dict(
            original=dict(loss=1.0, detail=1.0),
            **{
                name: dict(loss=2.0, detail=2.0)
                for name in ("box_3", "box_7", "trail_25pct", "trail_50pct", "double_edge")
            },
        )

    rows = {k: dict(**v, native=view(), served=view()) for k, v in pairs.items()}
    record = dict(
        rows=rows, passed=True, optimizer_steps=0, inputs_sha256={}, pairs_sha256=digest(tmp_path / "pairs.pt")
    )
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(record))
    assert check_gate(tmp_path)[0] == pairs
    rows["8"]["served"]["double_edge"][field] = 1.0
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Failed pre-training check"):
        check_gate(tmp_path)


@pytest.mark.parametrize("passed,steps", [(False, 0), (True, 1)])
def test_gate_stops_before_reading_pairs(tmp_path, passed, steps):
    (tmp_path / "gate.json").write_text(json.dumps(dict(passed=passed, optimizer_steps=steps)))
    with pytest.raises(ValueError, match="Pre-training motion"):
        check_gate(tmp_path)


def test_link_filter_handles_percent_and_rejects_narrow_or_unmeasured_links(tmp_path):
    log = tmp_path / "links.csv"
    log.write_text("time,index,utilization,gen,width\nt,0,25 %,1,8\nt,0,50 %,4,16\nt,1,100,4,8\n")
    rows = pci(log)
    assert len(rows) == 8 and rows[0]["loaded"] == 1 and rows[0]["all_gen4_x16"]
    assert not any(r["all_gen4_x16"] for r in rows[1:])


def test_warm_rule_and_paired_delta():
    rows = []
    for i in range(8):
        for arm, delay in [("motion", 0.25), ("control", 0.0)]:
            for repeat in range(3):
                rows.append(
                    dict(
                        request=dict(seed=i, arm=arm, repeat=repeat, split="review"),
                        mp4_seconds=(100 if repeat == 0 else i) + delay,
                        denoise_seconds=1,
                    )
                )
    rows.append(
        dict(request=dict(seed=9, arm="motion", repeat=1, split="validation"), mp4_seconds=100, denoise_seconds=100)
    )
    result = summarize(rows)
    assert result["control"]["median"] == 3.5 and result["motion"]["median"] == 3.75
    assert result["median_paired_delta"] == 0.25 and result["faster_seeds"] == 0


def test_post_training_screen_reports_a_rewarded_double_edge():
    rows = {
        k: dict(degradation=dict.fromkeys(VARIANTS, 0.1), noise_count=30, minimum_noise_penalty=0.1)
        for k in ("8-0", "9-0", "10-0", "10-1")
    }
    assert check(rows)["passed"]
    rows["10-0"]["degradation"]["double_edge"] = -0.002
    result = check(rows)
    assert not result["passed"] and result["noise_samples"] == 120
    assert result["failures"] == [dict(track="10-0", variant="double_edge", delta=-0.002)]
