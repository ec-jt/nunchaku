"""Measure step and scale sensitivity on the selected fit before benchmark warm-up."""

import time

import torch
import torch.distributed as dist
from hand_detail_loss import FrozenHandDecoder
from policy_common import INDICES, VALID, load, prefix, read, save_json, sha
from rollout_adapter import delta
from rollout_gate import verify
from rollout_objective import score, target
from smd import sigma_grids
from train_rollout import error

ARMS = {
    "zero": (0.0, INDICES),
    "selected": (1.0, INDICES),
    "percent": (0.01, INDICES),
    "basis_point": (0.0001, INDICES),
    "only_four": (1.0, (3,)),
    "only_seven": (1.0, (6,)),
    "only_seven_percent": (0.01, (6,)),
}


@torch.inference_mode()
def probe(study, model, device, adapter):
    root = study.parents[1]
    rank = dist.get_rank()
    start = time.perf_counter()
    vg, ag = sigma_grids(device)
    config = read(study / "training/config.json")
    assert config["gate_sha256"] == sha(study / "gate.json")
    assert adapter.digest == read(study / "training/selection.json")["sha256"]
    data = load(root / "artifacts/hand-detail/conditioning.pt")
    results = []
    if rank == 0:
        pairs = verify(root)
        decoder = FrozenHandDecoder(root, device).eval()
        targets = {k: target(q["student"], q["teacher"], q["track"]) for k, q in pairs.items() if q["index"] in VALID}
        selected = load(study / f"training/validation-{adapter.step}.pt")

    for i in VALID:
        path = prefix(root, 0, i)
        trace = load(path)["steps"]
        c = data[i]
        assert c["split"] == "validation" and not c.get("refs")
        context = model.preprocess_text_embeds(c["context"].to(device, torch.bfloat16))
        payload = dict(text_token_tags=c["tags"].to(device))
        if rank == 0:
            assert sha(path) == config["traces"][str(i)]
            base = load(root / f"artifacts/early-geometry/baseline/sample-{i}-r0.pt")
        for label, (scale, indices) in ARMS.items():
            k0 = indices[0]
            x = trace[k0]["video"].to(device)
            y = trace[k0]["audio"].to(device)
            steps = []
            for k in range(k0, 8):
                if k == k0:
                    v = trace[k]["velocity"].to(device)
                    a = trace[k]["audio_velocity"].to(device)
                else:
                    v, a = model(
                        [x, y],
                        vg[k : k + 1] * 1000,
                        context,
                        transformer_options={"sample_sigmas": vg, "h3_step": k, "h3_steps": 8},
                        minimax_payload=payload,
                    )
                vv = v.float()
                if k in indices:
                    vv = vv + scale * delta(x, v, vg[k], k, adapter.weights)
                x.add_(vv, alpha=float(vg[k + 1] - vg[k]))
                y.add_(a.float(), alpha=float(ag[k + 1] - ag[k]))
                if rank == 0:
                    end = trace[k + 1] if k < 7 else base
                    steps.append(
                        dict(
                            step=k + 1,
                            direct=error(vv, v),
                            incoming=error(v.cpu(), trace[k]["velocity"]),
                            video=error(x.cpu(), end["video"]),
                            audio=error(y.cpu(), end["audio"]),
                        )
                    )
            if rank == 0:
                if label in ("selected", "zero"):
                    expected = base if label == "zero" else selected[i]
                    assert torch.equal(x.cpu(), expected["video"]) and torch.equal(y.cpu(), expected["audio"])
                scores = {}
                for key, ref in targets.items():
                    q = pairs[key]
                    if q["index"] == i:
                        scores[key] = score(decoder(x, q["window"]).cpu(), ref)
                result = dict(index=i, arm=label, history=steps, crops=scores)
                results.append(result)
                print("PROBE", i, label, steps[-1], flush=True)
            dist.barrier()
    if rank == 0:
        save_json(
            study / "sensitivity.json",
            dict(
                iteration=adapter.step,
                sha256=adapter.digest,
                arms=ARMS,
                rows=results,
                seconds=time.perf_counter() - start,
                scope="Validation only. Vary the residual amplitude after tanh. Replay all later joint steps. No changes to selected weights.",
            ),
        )
    dist.barrier()
