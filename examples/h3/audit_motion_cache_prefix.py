"""Compare completed requests from the two failed BF16 capacity trials."""

import argparse
import json
from pathlib import Path

import torch
from audit_streaming_av import decoded_digest


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    folders = [args.study / f"broader-bf16-outputs-failed-{suffix}" for suffix in ("cap85", "cache1")]
    checks = []
    for index in (0, 1):
        for repeat in (0, 1):
            number = index * 2 + repeat
            samples = [
                torch.load(folder / f"sample-{index}-r{repeat}.pt", weights_only=True, map_location="cpu")
                for folder in folders
            ]
            latent_equal = all(torch.equal(samples[0][key], samples[1][key]) for key in ("video", "audio"))
            assert latent_equal, (index, repeat, "latents")
            del samples
            raw = [
                torch.load(folder / f"decoded-{number}.pt", weights_only=True, map_location="cpu") for folder in folders
            ]
            raw_equal = all(torch.equal(raw[0][key], raw[1][key]) for key in ("video", "audio"))
            assert raw_equal, (index, repeat, "raw media")
            del raw
            encoded_equal = all(
                decoded_digest(folders[0] / f"pipeline-{number}.mp4", kind)
                == decoded_digest(folders[1] / f"pipeline-{number}.mp4", kind)
                for kind in ("video", "audio")
            )
            assert encoded_equal, (index, repeat, "encoded media")
            checks.append(dict(index=index, repeat=repeat, latents_exact=True, raw_exact=True, decoded_mp4_exact=True))
    result = dict(
        completed_prefix_checks=checks,
        limitation="Both serving trials failed on the third prompt. Prefix equality does not establish a capacity fix.",
    )
    (args.study / "cache-prefix-audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
