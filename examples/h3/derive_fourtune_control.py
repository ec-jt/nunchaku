"""Remove only trained LoRA factors to create a matched four-step control."""

import argparse
import json
from pathlib import Path

from convert_fp6 import sha256
from safetensors.torch import load_file, save_file

from nunchaku.lora.flux.packer import NunchakuWeightPacker


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trained", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    trained, source, output = map(Path, (args.trained, args.source, args.output))
    manifest = json.loads((trained / "manifest.json").read_text())
    original = json.loads((source / "manifest.json").read_text())
    if manifest.get("student_nfe") != 4 or manifest.get("format") != "h3_fourtune_progressive_pilot_v1":
        raise ValueError("Expected the declared FourTune four-step pilot")
    if manifest["pdd_adapter_sha256"] != original["pdd_adapter_sha256"]:
        raise ValueError("Original adapter differs")
    output.mkdir(parents=True, exist_ok=False)
    packer = NunchakuWeightPacker(4)
    for name, entry in manifest["layers"].items():
        state = load_file(str(trained / entry["file"]))
        rank = original["layers"][name]["rank"]
        if entry["rank"] != rank + 64:
            raise ValueError("Unexpected adapter rank")
        down = packer.unpack_lowrank_weight(state["proj_down"], down=True)
        up = packer.unpack_lowrank_weight(state["proj_up"], down=False)
        state["proj_down"] = packer.pack_lowrank_weight(down[:rank].contiguous(), down=True)
        state["proj_up"] = packer.pack_lowrank_weight(up[:, :rank].contiguous(), down=False)
        save_file(state, str(output / entry["file"]))
        entry.update(rank=rank, sha256=sha256(output / entry["file"]))
    manifest["training_scope"] = (
        "untrained four-step control; trained LoRA removed, identical frozen residual/stabilizer"
    )
    manifest["control_of"] = sha256(trained / "manifest.json")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
