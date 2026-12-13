"""Exact, schedule-specific AdaLN cache. Explicitly restricted to eight-step T2VA."""

import hashlib
import json
import types
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn


class CachedAdaLNLinear(nn.Module):
    def __init__(self, table):
        super().__init__()
        if table.ndim != 2 or table.dtype != torch.bfloat16:
            raise ValueError("Expected a BF16 AdaLN row table")
        self.register_buffer("table", table)
        self.in_features, self.out_features = 1, table.shape[1]

    def forward(self, indices):
        if indices.dtype != torch.long or indices.ndim != 2 or indices.shape[1] != 1:
            raise ValueError("Cached AdaLN accepts exact time-row indices only")
        return self.table.index_select(0, indices[:, 0])


def lookup_time_embedding(self, unique_t, device, dtype):
    try:
        rows = [self._exact_adaln_rows[t] for t in unique_t]
    except KeyError as exc:
        raise ValueError(f"Time label {exc.args[0]} is outside the exact eight-step cache") from exc
    return torch.tensor(rows, device=device, dtype=torch.long)[:, None]


def guard_request(model, args, kwargs):
    options = kwargs.get("transformer_options", args[3] if len(args) > 3 else {})
    payload = kwargs.get("minimax_payload", args[4] if len(args) > 4 else None) or {}
    if any(payload.get(key) for key in ("refs", "keyframes", "cond_video_latents", "cond_audio_latents")):
        raise ValueError("Exact T2VA AdaLN cache cannot be used with either reference route")
    masks = [
        kwargs.get(name, args[position] if len(args) > position else None)
        for position, name in ((5, "denoise_mask"), (6, "audio_denoise_mask"))
    ]
    if any(mask is not None for mask in masks):
        raise ValueError("Masked sampling is outside the exact T2VA schedule")
    if options.get("h3_steps", 8) != 8:
        raise ValueError("Exact AdaLN cache requires eight evaluations")
    if options.get("minimax_h3_sigma_shift_video", 12) != 12 or options.get("minimax_h3_sigma_shift_audio", 3) != 3:
        raise ValueError("Exact AdaLN cache requires shifts 12/3")
    sigmas = options.get("sample_sigmas")
    if sigmas is None or sigmas.shape != model._exact_adaln_sigmas.shape:
        raise ValueError("Exact AdaLN cache requires its complete nine-point sigma grid")
    if not torch.equal(sigmas, model._exact_adaln_sigmas.to(sigmas.device)):
        raise ValueError("Sampling grid does not match the exact AdaLN cache")


def apply_exact_adaln(model, directory):
    student = getattr(model, "h3_smd_config", None) or getattr(model, "pdd_config", {})
    student_kind = "smd" if hasattr(model, "h3_smd_config") else "pdd"
    if not getattr(model, "use_adaln_curves", False) or student.get("nfe") != 8:
        raise ValueError("Exact AdaLN cache requires a declared eight-step T2VA student")
    root = Path(directory)
    metadata = json.loads((root / "manifest.json").read_text())
    if (metadata["version"], metadata["task"], metadata["nfe"], metadata["shifts"]) != (1, "t2va", 8, [12, 3]):
        raise ValueError("Unsupported AdaLN cache metadata")
    if metadata.get("student", "pdd") != student_kind or metadata["adapter_sha256"] != student["adapter_sha256"]:
        raise ValueError("AdaLN table and active student adapter differ")
    if hashlib.sha256((root / "tables.safetensors").read_bytes()).hexdigest() != metadata["tables_sha256"]:
        raise ValueError("AdaLN cache hash does not match its manifest")
    state = load_file(root / "tables.safetensors")
    times = state.pop("times").tolist()
    model._exact_adaln_rows = {t: i for i, t in enumerate(times)}
    model.register_buffer("_exact_adaln_sigmas", state.pop("video_sigmas"))
    state.pop("audio_sigmas")
    for i, block in enumerate(model.blocks):
        if block.adaln_proj.apply_silu:
            raise ValueError("Expected compressed-checkpoint AdaLN without a second activation")
        block.adaln_proj.linear = CachedAdaLNLinear(state.pop(f"blocks.{i}.table"))
    if model.final_layer.adaln_proj.apply_silu:
        raise ValueError("Expected compressed final AdaLN without a second activation")
    model.final_layer.adaln_proj.linear = CachedAdaLNLinear(state.pop("final.table"))
    if state:
        raise ValueError(f"Unused AdaLN table keys: {sorted(state)}")
    model._time_embedding = types.MethodType(lookup_time_embedding, model)
    if hasattr(model, "pdd_time_embedder"):
        del model.pdd_time_embedder
    model.register_forward_pre_hook(guard_request, with_kwargs=True)
    model.h3_exact_adaln_config = {
        key: metadata[key] for key in ("nfe", "task", "tables_sha256", "bytes", "model_revision")
    }
    return model
