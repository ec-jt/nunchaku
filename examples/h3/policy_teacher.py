"""Query the unadapted native H3 transformer on joint FP4 student states."""

import argparse
import json
import time
from pathlib import Path

import torch
from accelerate import dispatch_model
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)
from policy_common import INDICES, MODALITIES, TRAIN, VALID, load, prefix, query, read, rows, save_json, sha
from recovery_targets import unpack_native
from student_quality_control import digest


def inputs(c, q):
    tags = c["tags"].flatten().cpu()
    p, t, v, a, txt, nv, na = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        tags, 37, 48, 84, 207, (1, 2, 2), 2, 2, 0
    )
    assert nv == na == 0
    ts, idx = MiniMaxH3SetTimestepsStep.build_row_timesteps(
        v, a, 0, 0, txt.numel(), 1 - q["video_sigma"], 1 - q["audio_sigma"], 1.0, 1.0
    )
    x, y = [rows(q[k], k)[None] for k in MODALITIES]
    assert torch.equal(x[0], patchify_video_latents(q["video"], (1, 2, 2)))
    assert all(torch.equal(z, q[k]) for k, z in zip(MODALITIES, unpack_native(x, y)))
    kw = dict(
        hidden_states=x,
        audio_hidden_states=y,
        encoder_hidden_states=c["context"].to(torch.bfloat16),
        timestep=ts,
        timestep_indices=idx,
        position_ids=p,
        token_tags=t,
        video_indices=v,
        audio_indices=a,
        text_indices=txt,
    )
    return kw


def check_trace(root, i, iteration, c):
    path = prefix(root, iteration, i)
    data = load(path)
    trace = data["steps"]
    assert len(trace) == 8 and data["seed"] == 6100 + i and data["prompt"] == c["prompt"]
    assert [s["step"] for s in trace] == list(range(8))
    if iteration == 0:
        receipt = read(root / "artifacts/early-geometry/preview/checks.json")[str(i)]
        assert receipt["exact_baseline"] and receipt["trace_sha256"] == sha(path)
    else:
        assert data["head_sha256"] == sha(root / f"artifacts/on-policy/fit-{iteration}/head.pt")
    base = root / "artifacts/hand-detail" / ("native50-a" if i in (0, 2, 8, 9) else "native50-b")
    receipt = read(base / f"sample-{i}.json")
    assert receipt["arm"] == "native50" and receipt["seed"] == data["seed"] and receipt["executed_steps"] == 50
    proof = inputs(c, query(0, trace[0], 0))
    actual = {k: digest(t) for k, t in proof.items()}
    bad = [
        (k, list(v.shape), str(v.dtype))
        for k, v in proof.items()
        if actual[k] != receipt["first_forward_inputs"].get(k)
    ]
    if bad or actual.keys() != receipt["first_forward_inputs"].keys():
        raise ValueError(f"Native input mismatch at {i}: {bad}")
    return trace, sha(path)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--iteration", type=int, required=True, choices=(0, 1, 2))
    p.add_argument("--worker", type=int, choices=(0, 1), required=True)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = args.root
    iteration = args.iteration
    dest = root / f"artifacts/on-policy/query-{iteration}"
    data = load(root / "artifacts/hand-detail/conditioning.pt")
    review = load(root / "artifacts/bf16-quality/original-conditioning.pt")
    assert not {v["prompt"] for v in data} & {v["prompt"] for v in review}
    indices = (TRAIN + VALID)[args.worker :: 2]
    for i in indices:
        assert data[i]["split"] == ("training" if i in TRAIN else "validation")
        check_trace(root, i, iteration, data[i])
        print("verified native inputs", i, flush=True)
    if args.check_only:
        return
    folder = root / "models/native-diffusers/transformer"
    model = MiniMaxH3Transformer3DModel.from_pretrained(str(folder), torch_dtype=torch.bfloat16, local_files_only=True)
    assert len(model.transformer_blocks) == 50 and model.proj_out.weight.dtype == torch.float32
    mapping = {name: 0 for name, _ in model.named_children() if name != "transformer_blocks"}
    for j in range(50):
        mapping[f"transformer_blocks.{j}"] = j * 4 // 50
    dispatch_model(model, device_map=mapping).eval().requires_grad_(False)
    identity = dict(
        config_sha256=sha(folder / "config.json"),
        index_sha256=sha(folder / "diffusion_pytorch_model.safetensors.index.json"),
        devices=mapping,
        adapter=None,
    )
    save_json(dest / f"identity-{args.worker}.json", identity)
    for i in indices:
        trace, trace_sha = check_trace(root, i, iteration, data[i])
        for k in INDICES:
            path = dest / f"i{i}-k{k}.pt"
            if path.exists():
                old = load(path)
                assert (
                    old["trace_sha256"] == trace_sha and old["identity"] == identity and old["source"] == sha(__file__)
                )
                continue
            point = query(k, trace[k])
            kw = inputs(data[i], point)
            start = time.perf_counter()
            native = model(**{n: t.cuda() for n, t in kw.items()}, attention_kwargs=None, return_dict=False)
            # Native model predicts dx/d(1-sigma). Comfy returns dx/dsigma.
            velocities = {key: -v[0].float().cpu() for key, v in zip(MODALITIES, native, strict=True)}
            seconds = time.perf_counter() - start
            diagnostics = {}
            for name, field in zip(MODALITIES, ("velocity", "audio_velocity")):
                z = velocities[name]
                s = rows(trace[k][field], name).float()
                assert z.shape == s.shape and torch.isfinite(z).all()
                cosine = float(torch.nn.functional.cosine_similarity(z.flatten(), s.flatten(), dim=0))
                diagnostics[name] = dict(cosine=cosine, rel=float((s - z).norm() / z.norm()))
                if cosine <= 0:
                    raise RuntimeError(f"Check velocity sign {diagnostics}")
            entry = dict(
                index=i,
                step=k,
                iteration=iteration,
                split=data[i]["split"],
                trace_sha256=trace_sha,
                source=sha(__file__),
                common=sha(Path(__file__).with_name("policy_common.py")),
                seconds=seconds,
                diagnostics=diagnostics,
                coordinates={n: v for n, v in point.items() if not torch.is_tensor(v)},
            )
            torch.save(dict(**entry, identity=identity, **velocities), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").rename(path)
            print(json.dumps(entry), flush=True)


if __name__ == "__main__":
    main()
