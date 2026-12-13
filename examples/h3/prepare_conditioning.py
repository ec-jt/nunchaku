"""Cache identical H3 conditioning for calibration and held-out evaluation."""

import argparse
import json
import sys
from pathlib import Path

import torch

PROMPTS = [
    (
        "calibration",
        "A golden retriever runs along a sandy beach at sunrise. Gentle waves break on the shore and seabirds call overhead. The camera tracks the dog smoothly.",
    ),
    (
        "calibration",
        'A woman in a red jacket stands in a quiet kitchen, looks at the camera and says, "The coffee is ready." She sets a ceramic cup on the wooden counter with a soft clink.',
    ),
    (
        "calibration",
        "A busy city street at dusk in the rain. A yellow tram passes close to the camera, its wheels rumbling and bell ringing. Reflections shimmer in puddles.",
    ),
    (
        "heldout",
        "A violinist in a blue dress plays a lively melody in a sunlit courtyard. Her bow moves quickly across the strings while the camera slowly circles her. Leaves rustle in a light breeze.",
    ),
    (
        "heldout",
        'A man in a green sweater opens a small wooden box, smiles and says, "Look what I found." Close-up of his hands revealing a silver pocket watch; its ticking is audible.',
    ),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompts", help="Optional JSON list of held-out prompt strings")
    args = parser.parse_args()
    sys.path.insert(0, args.comfy)
    import comfy.sd

    torch.set_num_threads(8)
    clip = comfy.sd.load_clip(
        [args.encoder],
        clip_type=comfy.sd.CLIPType.MINIMAX,
        model_options={"load_device": torch.device("cuda:0"), "offload_device": torch.device("cpu")},
    )
    result = []
    with torch.inference_mode():
        prompts = [("heldout", p) for p in json.loads(Path(args.prompts).read_text())] if args.prompts else PROMPTS
        for index, (split, prompt) in enumerate(prompts):
            encoded = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
            # T2VA has a single conditioning segment, no images or time ranges.
            assert len(encoded) == 1
            context, extras = encoded[0]
            row = {
                "index": index,
                "split": split,
                "prompt": prompt,
                "context": context.cpu(),
                "tags": extras["minimax_token_tags"].cpu(),
            }
            result.append(row)
            print(json.dumps({"index": index, "split": split, "shape": list(context.shape)}), flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, args.output)


if __name__ == "__main__":
    main()
