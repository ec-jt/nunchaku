"""Cache exact frozen computation before eight trainable blocks in SMD evaluation eight."""

import argparse
import json
import types
from pathlib import Path

import torch
from train_hand_detail import load_curated
from train_smd_recovery import build, digest

START = 42
KEYS = ("video", "audio")


class Suffix:
    def __init__(self, root, write=False, *, first=START, cache=None):
        self.first = first
        self.root = root
        self.path = root / "artifacts/motion-aligned"
        old = root / "artifacts/hand-detail"
        self.records, self.train, self.valid = load_curated(root, old / "curation.json")
        self.devices = [torch.device("cuda", i) for i in range(8)]
        self.cache = self.path / "hidden" if cache is None else cache
        self.baseline = torch.load(old / "training-latent/baseline-outputs.pt", map_location="cpu", weights_only=True)
        self.write = write
        self.states = {}
        self.inputs = {}
        self.contexts = {}
        if write:
            self.cache.mkdir(exist_ok=False)
        else:
            manifest = json.loads((self.cache / "contract.json").read_text())
            assert manifest["first_block"] == first and manifest["base_sha256"] == digest(
                root / "models/h3-smd-native-best-r32/manifest.json"
            )
            assert manifest["baseline_sha256"] == digest(old / "training-latent/baseline-outputs.pt")
            for i in self.records:
                row = manifest["rows"][str(i)]
                assert (
                    row["exact"] and row["prefix"] == digest(self.prefix(i)) and row["hidden"] == digest(self.hidden(i))
                )
        self.model = build(root, self.devices, "int8")
        assert len(self.model.blocks) == 50
        for block in self.model.blocks[:first]:
            block.requires_grad_(False)
        self.model._run_blocks = types.MethodType(self.blocks, self.model)
        with torch.no_grad():
            for i, r in self.records.items():
                c = r["condition"]
                self.contexts[i] = self.model.preprocess_text_embeds(c["context"].to(self.devices[0], torch.bfloat16))
                item = torch.load(self.prefix(i), weights_only=True, map_location="cpu")
                assert item["seed"] == 6100 + i and item["prompt"] == c["prompt"]
                self.inputs[i] = [item[k] for k in KEYS]
                if not write:
                    self.states[i] = torch.load(self.hidden(i), weights_only=True, map_location="cpu")

    def prefix(self, i):
        return self.path / f"prefix/prefix-{6100+i}.pt"

    def hidden(self, i):
        return self.cache / f"before-{self.first}-{i}.pt"

    def blocks(self, model, h, t_emb, segments, layout, transformer_options):
        from train_fourtune import train_blocks

        assert transformer_options["h3_step"] == 7

        def run(x, blocks):
            proxy = types.SimpleNamespace(blocks=blocks, rope_freqs=model.rope_freqs, final_layer=model.final_layer)
            return train_blocks(proxy, x, t_emb, segments, layout, transformer_options)

        if self.write:
            assert not torch.is_grad_enabled()
            h = run(h, model.blocks[: self.first])
            torch.save(h.contiguous().cpu(), self.hidden(self.index))
        else:
            h = self.states[self.index].to(h.device)
        # VC8 uses no block-dependent scheduling in this step.
        return run(h, model.blocks[self.first :])

    def __call__(self, i):
        from smd import sigma_grids

        self.index = i
        device = self.devices[0]
        vg, ag = sigma_grids(device)
        states = [x.to(device) for x in self.inputs[i]]
        result = self.model(
            states,
            vg[7:8] * 1000,
            self.contexts[i],
            transformer_options=dict(sample_sigmas=vg, h3_step=7, h3_steps=8),
            minimax_payload=dict(text_token_tags=self.records[i]["condition"]["tags"].to(device)),
        )
        return [torch.add(x, v.float(), alpha=float(grid[8] - grid[7])) for x, v, grid in zip(states, result, (vg, ag))]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    s = Suffix(a.root, write=True)
    rows = {}
    for i in s.train + s.valid:
        sp = torch.load(s.path / f"baseline/sample-{i}-r0.pt", map_location="cpu", weights_only=True)
        assert sp["seed"] == 6100 + i and sp["executed_steps"] == 8
        output = s(i)
        for k, value in zip(KEYS, output):
            assert torch.equal(value.cpu(), sp[k]) and torch.equal(sp[k], s.baseline[i][k]), (i, k)
        rows[i] = dict(
            exact=True,
            hidden=digest(s.hidden(i)),
            prefix=digest(s.prefix(i)),
            physical_sp7=digest(s.path / f"baseline/sample-{i}-r0.pt"),
        )
        print("prefix exact", i, flush=True)
    report = dict(
        rows=rows,
        first_block=START,
        base_sha256=digest(a.root / "models/h3-smd-native-best-r32/manifest.json"),
        baseline_sha256=digest(a.root / "artifacts/hand-detail/training-latent/baseline-outputs.pt"),
    )
    (s.cache / "contract.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
