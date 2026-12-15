"""Where the 1/10000-scale change spreads in evaluation five. Diagnostic only."""

import os

import torch
import torch.distributed as dist
from policy_common import VALID, load, prefix, read, save_json, sha
from rollout_adapter import Adapter, delta
from smd import sigma_grids


def compare_states(base, live):
    x = base.float()
    diff = x - live.float()
    parts = (diff.square().sum(), x.square().sum(), torch.count_nonzero(diff), torch.count_nonzero(diff.abs().amax(-1)))
    return torch.stack([p.double() for p in parts])


@torch.inference_mode()
def trace_layers(study, model, device):
    root = study.parents[1]
    selection = read(study / "training/selection.json")
    checkpoint = study / f"training/head-{selection['best_trained_iteration']}.pt"
    adapter = Adapter(checkpoint, device)
    assert adapter.digest == selection["sha256"] and len(model.blocks) == 50
    cfg = read(study / "training/config.json")
    vg = sigma_grids(device)[0]
    data = load(root / "artifacts/hand-detail/conditioning.pt")
    probes = read(study / "sensitivity.json")["rows"]
    rows = []
    for i in VALID:
        path = prefix(root, 0, i)
        assert sha(path) == cfg["traces"][str(i)]
        trace = load(path)["steps"]
        t, u = trace[3:5]
        v = t["velocity"].to(device)
        x = t["video"].to(device)
        dv = delta(x, v, vg[3], 3, adapter.weights)
        original = u["video"].to(device)
        edited = torch.add(x, v + 0.0001 * dv, alpha=float(vg[4] - vg[3]))
        assert torch.equal(torch.add(x, v, alpha=float(vg[4] - vg[3])), original)
        assert not torch.equal(original, edited)
        audio = u["audio"].to(device)
        context = model.preprocess_text_embeds(data[i]["context"].to(device, torch.bfloat16))
        payload = dict(text_token_tags=data[i]["tags"].to(device))

        def run(z):
            return model(
                [z, audio],
                vg[4:5] * 1000,
                context,
                transformer_options={"sample_sigmas": vg, "h3_step": 4, "h3_steps": 8},
                minimax_payload=payload,
            )

        for precision in ("int8", "bf16"):
            os.environ["H3_QKV_PACKET_PRECISION"] = precision
            os.environ["H3_RETURN_PACKET_PRECISION"] = precision
            stored, stats = {}, {}

            def record(j, x0, total):
                per_rank = len(x0)
                local = max(0, min(per_rank, total - per_rank * dist.get_rank()))
                x0 = x0[:local]
                if j not in stored:
                    stored[j] = x0.clone()
                else:
                    stats[j] = compare_states(stored.pop(j), x0)

            def before(module, args, kwargs):
                record(0, args[0], kwargs["transformer_options"]["h3_sp_tokens"])

            def hook(module, args, kwargs, out):
                opts = kwargs["transformer_options"]
                j = opts["block_index"]
                record(j + 1, out, opts["h3_sp_tokens"])

            handles = [b.register_forward_hook(hook, with_kwargs=True) for b in model.blocks]
            handles.append(model.blocks[0].register_forward_pre_hook(before, with_kwargs=True))
            try:
                base = run(original)
                assert len(stored) == 51
                changed = run(edited)
            finally:
                for h in handles:
                    h.remove()
            assert not stored and len(stats) == 51
            packed = torch.stack([stats[k] for k in range(51)])
            dist.all_reduce(packed)
            norms = (packed[:, 0] / packed[:, 1]).sqrt().tolist()
            # Repeat the unedited input without instrumentation to rule out
            # a different output from hooks, ordering or cache state.
            replay = run(original)
            assert all(torch.equal(a, b) for a, b in zip(base, replay))
            if precision == "int8":
                assert torch.equal(base[0].cpu(), u["velocity"]) and torch.equal(base[1].cpu(), u["audio_velocity"])
            if dist.get_rank() == 0:
                rel = float((changed[0].cpu() - base[0].cpu()).norm() / base[0].cpu().norm())
                if precision == "int8":
                    ref = next(q for q in probes if q["index"] == i and q["arm"] == "basis_point")
                    assert abs(rel - ref["history"][1]["incoming"]) < 1e-5
                rows.append(
                    dict(
                        index=i,
                        packets=precision,
                        exact_replay=True,
                        input_changes=int(torch.count_nonzero(edited - original)),
                        video_velocity=rel,
                        relative_l2=norms,
                        changed_elements=packed[:, 2].long().tolist(),
                        changed_tokens=packed[:, 3].long().tolist(),
                    )
                )
                print("LAYER", i, precision, rel, norms[:4], flush=True)
            dist.barrier()
    os.environ["H3_QKV_PACKET_PRECISION"] = "int8"
    os.environ["H3_RETURN_PACKET_PRECISION"] = "int8"
    if dist.get_rank() == 0:
        save_json(
            study / "layers.json",
            dict(
                checkpoint=adapter.digest,
                rows=rows,
                scope="Each pair uses identical conditioning, audio and initial video except for the 0.01% edit on step four. Relative L2 and changed counts use real tokens across SP7, before block one then after blocks 1 through 50. Compare against the unedited input with the same packet choice. VC and FP4 unchanged.",
            ),
        )
