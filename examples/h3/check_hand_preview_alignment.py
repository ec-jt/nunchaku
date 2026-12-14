"""Measure native loss-decoder pixels against the ComfyUI previews used in curation."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from hand_detail_loss import FrozenHandDecoder, windows_for_region


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--curation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    study = a.root / "artifacts/hand-detail"
    decoder = FrozenHandDecoder(a.root, torch.device("cuda:0"))
    rows = []
    for row in json.loads(a.curation.read_text())["candidates"]:
        if not row["accepted"]:
            continue
        sample = torch.load(study / row["sample"], weights_only=True)
        preview = torch.load((study / row["preview"]).with_name("decoded.pt"), weights_only=True)["video"]
        windows = [w for region in row["regions"] for w in windows_for_region(region)]
        for window in (windows[0], windows[-1]):
            native = decoder(sample["video"], window).cpu()[0].permute(1, 2, 3, 0)
            f0, f1 = window["global_frames"]
            x0, y0, x1, y1 = window["global_box"]
            target = preview[f0:f1, y0:y1, x0:x1].float() / 255
            assert native.shape == target.shape
            error = native - target
            rows.append(
                dict(
                    index=row["index"],
                    window=window,
                    mean_absolute=float(error.abs().mean()),
                    maximum_absolute=float(error.abs().max()),
                    psnr=float(-10 * error.square().mean().clamp_min(1e-12).log10()),
                )
            )
    passed = bool(rows) and all(row["psnr"] > 50 for row in rows)
    receipt = dict(
        passed=passed,
        curation_sha256=hashlib.sha256(a.curation.read_bytes()).hexdigest(),
        rows=rows,
        comparison="Native float crop versus unencoded ComfyUI uint8 preview pixels",
        criterion="Every checked crop exceeds 50 dB PSNR; checks crop/time geometry, not student quality",
    )
    a.output.write_text(json.dumps(receipt, indent=2) + "\n")
    if not passed:
        raise RuntimeError("Native loss-decoder crops differ from the inspected previews")
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
