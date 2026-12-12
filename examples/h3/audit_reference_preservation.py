"""Reference geometry/route guards, explicitly separate from full-model acceptance."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch
from vc_attention import video_permutation


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comfy", required=True)
    p.add_argument("--vdn-source", required=True)
    p.add_argument("--dedicated-checkpoint", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    sys.path.insert(0, a.comfy)
    from comfy.ldm.minimax.model import PackedLayout

    vdn = Path(a.vdn_source)
    geometry = module_from_file("_h3_vdn_geometry", vdn / "src/models/sequence_layout.py")
    routes = module_from_file("_h3_vdn_routes", vdn / "src/inference/utils/prompt_cache.py")
    torch.set_num_threads(1)
    results = []
    for shapes in [[(16, 16)], [(16, 24), (24, 16)]]:
        refs = [dict(kind="image", latent_h=h, latent_w=w) for h, w in shapes]
        layout = PackedLayout(17, 7, 32, 32, 9, refs=refs)
        start, stop = next((x, y) for x, y, kind in layout.segments if kind == "video")
        reference_rows = torch.cat([torch.arange(x, y) for x, y, kind in layout.segments if kind == "ref_img"])
        target_rows = layout.img_pos[layout.img_update]
        assert torch.equal(target_rows, torch.arange(start, stop))
        assert torch.equal(layout.img_pos[~layout.img_update], reference_rows)
        pos_before = layout.position_ids.clone()
        torch.manual_seed(90 + len(shapes))
        values = torch.randn(1, 2, layout.seq_len, 128, device="cuda", dtype=torch.bfloat16)
        order = video_permutation(values, start, stop, backend="deterministic")
        expected = torch.arange(layout.seq_len, device="cuda").expand_as(order)
        assert torch.equal(order[..., :start], expected[..., :start])
        assert torch.equal(order[..., stop:], expected[..., stop:])
        assert torch.equal(order.sort(-1).values, expected)
        assert torch.equal(layout.position_ids, pos_before)
        vdn_layout = geometry.layout_from_indices(
            target_rows, 7, 256, layout.seq_len, frame_size=(16, 16), text_indices=torch.arange(17)
        )
        globals_ = vdn_layout.global_index("cpu")
        assert torch.isin(reference_rows, globals_).all()
        assert not torch.isin(reference_rows, target_rows).any()
        assert vdn_layout.text_range == (0, 17)
        assert routes.is_reference_request(["ref"] * len(shapes))
        assert routes.conditioning_mode(["ref"] * len(shapes)) == "ref2va"
        assert routes.conditioning_mode(["first", "last"]) == "fl2va"
        results.append(
            dict(
                reference_shapes=shapes,
                reference_rows=len(reference_rows),
                generated_rows=len(target_rows),
                references_excluded_from_permutation=True,
                reference_positions_unchanged=True,
                vdn_references_remain_global=True,
                vdn_references_outside_linear_video_span=True,
            )
        )
    checkpoint = Path(a.dedicated_checkpoint)
    with checkpoint.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if size > 100_000_000:
            raise ValueError("Unexpected safetensors header length")
        header = f.read(size)
    record = dict(
        checks=results,
        dedicated_checkpoint=dict(
            path=str(checkpoint), size=checkpoint.stat().st_size, header_sha256=hashlib.sha256(header).hexdigest()
        ),
        vdn_source_sha256={
            str(p.relative_to(vdn)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [vdn / "src/models/sequence_layout.py", vdn / "src/inference/utils/prompt_cache.py"]
        },
        end_to_end_reference_validated=False,
        vdn_attention_replaced=False,
        dedicated_pdd_adapter_applied=False,
        limitation="Geometry/route checks only. Dedicated Ref2VA and VDN retain their separate weights and supported schedules; full-model reference fidelity and latency remain unmeasured.",
    )
    Path(a.output).write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
