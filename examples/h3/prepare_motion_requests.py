"""Counterbalance checkpoint order within each held-out prompt and seed."""

import argparse
import json
from pathlib import Path

import motion_study
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    out = motion_study.path(args.root)
    original = torch.load(out.parent / "bf16-quality/original-conditioning.pt", weights_only=True)
    held = torch.load(out.parent / "hand-detail/conditioning.pt", weights_only=True)
    cases = []
    ste = out.name == "ste-rollout"
    for offset in [1000, 2000]:
        for i in (3, 2, 4, 1):
            # ABBAAB with opposite starting arm for the next prompt and next seed.
            first = (i + offset // 1000) % 2
            for r in range(3):
                arms = [("control", "motion")[(first + pos + r) % 2] for pos in (0, 1)]
                if ste:
                    arms.insert((r + i + offset // 1000) % 3, "joint")
                for arm in arms:
                    meta = dict(arm=arm, seed=offset + i, index=i, repeat=r, split="review")
                    cases.append(dict(original[i], motion_request=meta))
    for i in (8, 9, 10):
        for arm in (("joint", "motion") if ste else ("motion",)):
            meta = dict(arm=arm, seed=6100 + i, index=i, repeat=0, split="validation")
            cases.append(dict(held[i], motion_request=meta))
    torch.save(cases, out / "requests.pt")
    (out / "requests.json").write_text(json.dumps([v["motion_request"] for v in cases], indent=2) + "\n")
    print(",".join(str(i) for i in range(len(cases))))


if __name__ == "__main__":
    main()
