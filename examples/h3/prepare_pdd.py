"""Download the pinned FL2VA PDD adapter and only its required time embedder."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import requests
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

ADAPTER_REPO = "alibaba-pai/MiniMax-H3-Acc-LoRAs"
ADAPTER_REVISION = "335001fb9e5455d68a0caa18ec2e319072150328"
ADAPTER_FILE = "MiniMax-H3-FL2VA-Acc-8Step.safetensors"
BASE_REPO = "MiniMaxAI/MiniMax-H3"
BASE_REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
BASE_FILE = "FL2VA/transformer/model-00001-of-00013.safetensors"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    hf_hub_download(ADAPTER_REPO, ADAPTER_FILE, revision=ADAPTER_REVISION, local_dir=output)
    url = f"https://huggingface.co/{BASE_REPO}/resolve/{BASE_REVISION}/{BASE_FILE}"

    def fetch(first, last):
        response = requests.get(url, headers={"Range": f"bytes={first}-{last}"}, timeout=120)
        response.raise_for_status()
        if (
            response.status_code != 206
            or len(response.content) != last - first + 1
            or not response.headers.get("Content-Range", "").startswith(f"bytes {first}-{last}/")
        ):
            raise RuntimeError("Server did not honor the requested safetensors byte range")
        return response.content

    size = struct.unpack("<Q", fetch(0, 7))[0]
    if not 0 < size < 100_000_000:
        raise ValueError("Invalid safetensors header length")
    header = json.loads(fetch(8, size + 7))
    state, hashes = {}, {}
    for key, value in header.items():
        if not key.startswith("time_embedder."):
            continue
        first, stop = value["data_offsets"]
        data = fetch(8 + size + first, 8 + size + stop - 1)
        dtype = {"F32": torch.float32, "BF16": torch.bfloat16}[value["dtype"]]
        tensor = torch.frombuffer(bytearray(data), dtype=dtype).reshape(value["shape"]).clone()
        state[key.removeprefix("time_embedder.")] = tensor
        hashes[key] = hashlib.sha256(data).hexdigest()
    if set(state) != {"proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias"}:
        raise ValueError("Incomplete time embedder")
    save_file(state, str(output / "time_embedder.safetensors"))
    manifest = dict(
        adapter_repo=ADAPTER_REPO,
        adapter_revision=ADAPTER_REVISION,
        adapter_file=ADAPTER_FILE,
        base_repo=BASE_REPO,
        base_revision=BASE_REVISION,
        base_file=BASE_FILE,
        time_tensor_sha256=hashes,
    )
    (output / "sources.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
