"""Secondary intervention test. Equalize the four gradient norms before averaging."""

from statistics import mean

import torch
import torch.distributed as dist
import torch.nn.functional as F
from hand_detail_loss import FrozenHandDecoder
from policy_common import INDICES, TRAIN, VALID, load, prefix, read, save_json, sha
from rollout_adapter import delta
from rollout_gate import verify
from smd import sigma_grids
from ste_objective import objective, target
from train_rollout import error
from train_ste import SCALES, average


def directions(g):
    unit = F.normalize(g.flatten(1))
    raw, balanced = [-F.normalize(a.mean(0), dim=0) for a in (g.flatten(1), unit)]
    return balanced.reshape_as(g[0]), (unit @ raw).tolist(), (unit @ balanced).tolist()


@torch.inference_mode()
def probe(study, model, device):
    root = study.parents[1]
    folder = study / "joint"
    rank = dist.get_rank()
    cfg = read(folder / "config.json")
    gradients = torch.tensor([read(folder / f"gradient-{i}.json")["gradient"] for i in TRAIN])
    d, before, after = directions(gradients)
    assert max(after) < 0
    data = load(root / "artifacts/hand-detail/conditioning.pt")
    vg, ag = sigma_grids(device)
    if rank == 0:
        pairs = verify(root)
        decoder = FrozenHandDecoder(root, device).eval()
        refs = {k: target(q["student"], q["teacher"], q["track"]) for k, q in pairs.items()}
    inputs = {}
    for i in TRAIN + VALID:
        p = prefix(root, 0, i)
        assert sha(p) == cfg["traces"][str(i)]
        t = load(p)["steps"][3]
        inputs[i] = (
            model.preprocess_text_embeds(data[i]["context"].to(device, torch.bfloat16)),
            data[i]["tags"].to(device),
            [t[n].to(device) for n in ("video", "audio", "velocity", "audio_velocity")],
        )
    results = dict(direction=d.tolist(), cosine_unweighted=before, cosine_normalized=after, rows=[])
    for scale in [0.0] + [a for s in SCALES for a in (s, -s)]:
        w = (d * scale).to(device)
        records = []
        for i in TRAIN + VALID:
            context, tags, (video, audio, v, a) = inputs[i]
            for k in range(3, 8):
                if k > 3:
                    v, a = model(
                        [video, audio],
                        vg[k : k + 1] * 1000,
                        context,
                        transformer_options={"sample_sigmas": vg, "h3_step": k, "h3_steps": 8},
                        minimax_payload=dict(text_token_tags=tags),
                    )
                if k in INDICES:
                    v = v.float() + delta(video, v, vg[k], k, w)
                video = torch.add(video, v.float(), alpha=float(vg[k + 1] - vg[k]))
                audio = torch.add(audio, a.float(), alpha=float(ag[k + 1] - ag[k]))
            if rank == 0:
                base = load(folder / f"endpoint-{i}.pt")
                dv, da = error(video.cpu(), base["video"]), error(audio.cpu(), base["audio"])
                if scale == 0:
                    assert dv == da == 0
                scores = {}
                for key, q in pairs.items():
                    if q["index"] == i:
                        rgb = decoder(video, q["window"]).cpu()
                        if scale == 0:
                            assert torch.equal(rgb, q["student"])
                        scores[key] = objective(rgb, refs[key]).item()
                records.append(
                    dict(
                        index=i,
                        video_drift=dv,
                        audio_drift=da,
                        crops=scores,
                        loss=mean(scores.values()) + 0.15 * dv**2 + 0.04 * da**2,
                    )
                )
        if rank == 0:
            row = dict(scale=scale, rows=records, train=average(records, TRAIN), validation=average(records, VALID))
            results["rows"].append(row)
            print("BALANCED", scale, row["train"], row["validation"], flush=True)
            save_json(folder / "balanced.json", results)
        dist.barrier()
