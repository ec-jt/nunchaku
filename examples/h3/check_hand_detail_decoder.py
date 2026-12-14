"""Verify real decoder crop geometry, frozen parameters and finite input gradients."""

import argparse
import json
from pathlib import Path

import torch
from hand_detail_loss import FrozenHandDecoder, FrozenPerceptual, decoded_objective, image_terms, windows_for_region


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    torch.set_num_threads(4)
    a.output.mkdir(parents=True, exist_ok=False)
    sample = torch.load(a.root / "artifacts/smd-qat/native50-training-a/sample-0.pt", weights_only=True)
    z = sample["video"].to(a.device).float()
    decoder = FrozenHandDecoder(a.root, a.device)
    perceptual = FrozenPerceptual(a.root, a.device)
    window = windows_for_region(dict(box=[520, 250, 820, 500], frames=[24, 34]))[0]
    with torch.no_grad():
        expected = decoder(z, window)
        x0, y0, x1, y1 = window["latent_box"]
        native_input = decoder.unnormalize(z[..., y0:y1, x0:x1])
        decoder.vae.disable_tiling()
        native = decoder.pixels(decoder.vae.decode(native_input).sample)
        f0, f1 = window["global_frames"]
        cx0, cy0, cx1, cy1 = window["crop_box"]
        full = native[:, :, f0:f1, cy0:cy1, cx0:cx1]
        delta = (expected - full).abs()
        assert expected.shape == full.shape
        assert float(delta.max()) < 2e-5, float(delta.max())
    source = z.detach().requires_grad_(True)
    candidate = decoder(source, window)
    # A known target perturbation must propagate through every decoder layer.
    target = (expected + 0.02 * torch.randn_like(expected)).clamp(0, 1)
    terms = image_terms(candidate, target)
    terms["perceptual"] = perceptual(candidate, target)
    loss = decoded_objective(terms)
    loss.backward()
    assert source.grad is not None and torch.isfinite(source.grad).all() and source.grad.norm() > 0
    assert all(p.grad is None and not p.requires_grad for p in decoder.parameters())
    assert all(p.grad is None and not p.requires_grad for p in perceptual.parameters())
    allowed = torch.zeros_like(source, dtype=torch.bool)
    x0, y0, x1, y1 = window["latent_box"]
    t0 = window["chunk"] * 5
    allowed[:, :, t0 : t0 + 7, y0:y1, x0:x1] = True
    assert not bool(source.grad[~allowed].any())
    receipt = dict(
        window=window,
        shape=list(expected.shape),
        native_temporal_decode_maximum_absolute=float(delta.max()),
        input_gradient_norm=float(source.grad.norm()),
        all_gradients_finite=True,
        frozen_decoder_parameters=True,
        frozen_perceptual_parameters=True,
        gradient_outside_latent_context_zero=True,
        terms={k: float(v.detach()) for k, v in terms.items()},
        peak_allocated_bytes=torch.cuda.max_memory_allocated(a.device),
        decoder="Frozen native mixed-FP16/FP32; serving FP4 decoder unchanged",
    )
    (a.output / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
