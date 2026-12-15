"""Observe joint SMD trajectories or temporarily install merged output weights."""

import os
from pathlib import Path

import benchmark_layout as layout
import benchmark_resident_pipeline as resident
import torch
from policy_common import INDICES, MODALITIES, TRAIN, VALID, load, prefix, rows, sha


class OutputPolicy:
    def __init__(self, model, checkpoint, path):
        self.dest = Path(path) if path else None
        self.layers = {n: getattr(model.final_layer, n + "_out") for n in MODALITIES}
        self.base = {n: layer.weight.detach().clone() for n, layer in self.layers.items()}
        self.iteration, self.identity, self.merged = 0, None, {}
        base_sha = sha(Path(os.environ["H3_SVDQ_DIT"]) / "manifest.json")
        assert model.final_layer.pdd_steps == 1
        for (n, w), dim in zip(self.base.items(), (96, 32)):
            assert w.dtype == torch.float32 and w.shape == (dim, 5376)
        if checkpoint:
            state = load(checkpoint)
            config = state["config"]
            if (
                config["base_sha256"] != base_sha
                or tuple(config["indices"]) != INDICES
                or config["steps"] != 8
                or config["vc_steps"] != 8
            ):
                raise ValueError("Checkpoint base or schedule mismatch")
            self.iteration, self.identity = state["iteration"], sha(checkpoint)
            for n, w in self.base.items():
                merged = state[n]["merged"]
                if not (
                    merged.dtype == w.dtype
                    and merged.shape == w.shape
                    and torch.isfinite(merged).all()
                    and torch.equal(w.cpu(), state[n]["base"])
                    and torch.equal(self.layers[n].bias.cpu(), state[n]["bias"])
                ):
                    raise ValueError("Invalid policy or different output layer")
                self.merged[n] = merged.to(w.device)
        if self.dest and int(os.environ["RANK"]) == 0:
            heads = {n: dict(weight=w.cpu(), bias=self.layers[n].bias.detach().cpu()) for n, w in self.base.items()}
            torch.save(dict(base_sha256=base_sha, **heads), self.dest / "base.pt")

    @torch.no_grad()
    def install(self, weights):
        for n, layer in self.layers.items():
            layer.weight.copy_(weights[n])

    def sample(self, original, model, condition, *args, **kw):
        request = condition.get("motion_request")
        if self.dest:
            assert request is None and kw["seed"] - 6100 in TRAIN + VALID
        else:
            assert request and request["arm"] in ("motion", "control")
            kw["seed"] = request["seed"]
        seed = kw["seed"]
        enabled = bool(self.merged) and (request is None or request["arm"] == "motion")
        capture = self.dest and int(os.environ["RANK"]) == 0
        trace, features, applied, handles = [], {}, [], []
        k, swapped = -1, False

        def before(module, inputs, kwargs):
            nonlocal k, swapped
            k = kwargs["transformer_options"]["h3_step"]
            if enabled and k in INDICES:
                if not swapped:
                    swapped = True
                    self.install(self.merged)
                applied.append(k)
            elif swapped:
                self.install(self.base)
                swapped = False

        def observe(name):
            def record(module, inputs, out):
                if k in INDICES:
                    x = inputs[0]
                    assert x.ndim == 2 and x.dtype == torch.float32
                    ids = torch.arange(len(x))
                    if name == "video":
                        ids = (
                            torch.randperm(len(x), generator=torch.Generator().manual_seed(seed * 100 + k))[:4096]
                            .sort()
                            .values
                        )
                    features.setdefault(k, {})[name] = dict(
                        ids=ids, x=x.index_select(0, ids.to(x.device)).cpu(), prediction=-out.cpu()[ids]
                    )

            return record

        def record(module, inputs, kwargs, out):
            assert k == len(trace)
            trace.append(
                dict(
                    step=k,
                    video=inputs[0][0].cpu(),
                    audio=inputs[0][1].cpu(),
                    velocity=out[0].cpu(),
                    audio_velocity=out[1].cpu(),
                )
            )
            if k in INDICES:
                for n, y in zip(MODALITIES, out):
                    f = features[k][n]
                    assert torch.equal(rows(y.cpu(), n)[f["ids"]], f["prediction"])

        if enabled or capture:
            handles.append(model.register_forward_pre_hook(before, with_kwargs=True))
        if capture:
            handles.extend(layer.register_forward_hook(observe(n)) for n, layer in self.layers.items())
            handles.append(model.register_forward_hook(record, with_kwargs=True))
        try:
            result = original(model, condition, *args, **kw)
        finally:
            for handle in handles:
                handle.remove()
            if swapped:
                self.install(self.base)
        if applied != (list(INDICES) if enabled else []):
            raise RuntimeError("Wrong policy application count")
        if capture:
            i = seed - 6100
            orig_path = prefix(self.dest.parents[2], 0, i)
            old = load(orig_path)
            assert len(trace) == 8 and condition["prompt"] == old["prompt"] and tuple(features) == INDICES
            for t, s in zip(trace, old["steps"], strict=True):
                for n in ("video", "audio", "velocity", "audio_velocity"):
                    expected = (
                        not enabled or t["step"] < min(INDICES) or (t["step"] == min(INDICES) and n in MODALITIES)
                    )
                    if torch.equal(t[n], s[n]) != expected:
                        raise RuntimeError(f"Unexpected replay equality at {seed=} {n=} step {t['step']}")
            path = orig_path
            if enabled:
                path = self.dest / f"trace-{seed}.pt"
                torch.save(dict(seed=seed, prompt=condition["prompt"], steps=trace, head_sha256=self.identity), path)
            torch.save(
                dict(iteration=self.iteration, trace_sha256=sha(path), features=features, head_sha256=self.identity),
                self.dest / f"examples-{i}.pt",
            )
        if request:
            result["motion"] = dict(
                request=request,
                enabled=enabled,
                iteration=self.iteration if enabled else 0,
                sha256=self.identity if enabled else None,
                applied_indices=applied,
            )
        return result


def main():
    original = layout.sample
    capture = os.environ.get("H3_POLICY_ROLLOUT")
    checkpoint = os.environ.get("H3_POLICY_WEIGHTS")
    active = None

    def sample(model, condition, *args, **kw):
        nonlocal active
        if (
            os.environ["H3_ATTENTION"] != "vc"
            or kw["steps"] != 8
            or condition.get("refs")
            or not hasattr(model, "h3_smd_config")
        ):
            raise ValueError("Only eight-step SMD T2VA with VC8 is supported")
        if active is None:
            active = OutputPolicy(model, checkpoint, capture)
        if "limit_steps" in kw:
            return original(model, condition, *args, **kw)
        return active.sample(original, model, condition, *args, **kw)

    layout.sample = sample
    if capture:
        layout.main()
    else:
        resident.main()


if __name__ == "__main__":
    main()
