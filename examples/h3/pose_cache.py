"""Cache deployed step-eight prefixes on student inputs and matching native50 states."""

import argparse
from pathlib import Path

import torch
from geometry_pairs import load_target
from hand_detail_loss import FrozenHandDecoder
from motion_suffix import KEYS, Suffix
from PIL import Image, ImageDraw
from policy_common import load, read, save_json, sha

FIRST = 34
TEACHER = 100


class PoseSuffix(Suffix):
    def __init__(self, root, write=False):
        folder = root / "artifacts/pose-qat"
        super().__init__(root, write, first=FIRST, cache=folder / "hidden")
        self.source = {}
        for i, r in list(self.records.items()):
            states, path = load_target(root / "artifacts/hand-detail", i)
            for k, v in zip(KEYS, states[-1], strict=True):
                assert torch.equal(v, r["teacher"][k])
            self.source[i] = sha(path)
            self.inputs[TEACHER + i] = states[7]
            self.records[TEACHER + i] = r
            self.contexts[TEACHER + i] = self.contexts[i]
            if not write:
                entry = read(self.cache / "contract.json")["rows"][str(i)]
                assert self.source[i] == entry["teacher"] and sha(self.hidden(TEACHER + i)) == entry["forced_hidden"]
                self.states[TEACHER + i] = load(self.hidden(TEACHER + i))


def sheet(path, key, w, videos):
    n, h, b = videos[0].shape[2:]
    ids = sorted({round(t * (n - 1) / 4) for t in range(5)})
    sheet = Image.new("RGB", (len(ids) * b, 3 * h + 18))
    ImageDraw.Draw(sheet).text((1, 0), f"{key}   native / forced / free   {w['global_frames']}", fill="white")
    for j, frames in enumerate(videos):
        for ix, t in enumerate(ids):
            data = (frames[0, :, t].permute(1, 2, 0) * 255).round().byte().numpy()
            sheet.paste(Image.fromarray(data), (ix * b, 18 + j * h))
    sheet.save(path)


@torch.no_grad()
def prepare(root):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = root / "artifacts/pose-qat"
    old = root / "artifacts/motion-aligned"
    info = read(old / "windows.json")
    assert info["windows_sha256"] == sha(old / "windows.pt")
    windows = load(old / "windows.pt")
    model = PoseSuffix(root, write=True)
    decoder = FrozenHandDecoder(root, model.devices[1]).eval()
    rows = {}
    (d / "inspection").mkdir(exist_ok=True)
    for j, i in enumerate(model.train + model.valid):
        forced = model(TEACHER + i)
        assert all(t.isfinite().all() for t in forced)
        raw = model(i)
        sp = load(old / f"baseline/sample-{i}-r0.pt")
        for v, k in zip(raw, KEYS, strict=True):
            assert torch.equal(v.cpu(), model.baseline[i][k]) and torch.equal(v.cpu(), sp[k])
        samples = {}
        for key, row in windows.items():
            if int(key.split("-")[0]) != i:
                continue
            w = row["window"]
            teacher = decoder(model.records[i]["teacher"]["video"], w).cpu()
            assert torch.equal(teacher, row["y"]) and torch.equal(decoder(raw[0], w).cpu(), row["x"])
            y = decoder(forced[0], w).cpu()
            sheet(d / "inspection" / (key + ".png"), key, w, [teacher, y, row["x"]])
            samples[key] = dict(**row, forced=y)
        target = d / f"pairs-{i}.pt"
        torch.save(dict(values=[t.cpu() for t in forced], samples=samples), target)
        rows[i] = dict(
            exact=True,
            prefix=sha(model.prefix(i)),
            hidden=sha(model.hidden(i)),
            teacher=model.source[i],
            forced_hidden=sha(model.hidden(TEACHER + i)),
            pairs=sha(target),
            windows=len(samples),
            split=model.records[i]["split"],
        )
        print("pairs", i, len(samples), flush=True)
    save_json(
        model.cache / "contract.json",
        dict(
            rows=rows,
            first_block=FIRST,
            base_sha256=sha(root / "models/h3-smd-native-best-r32/manifest.json"),
            baseline_sha256=info["baseline_sha256"],
            windows_sha256=info["windows_sha256"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    prepare(p.parse_args().root)
