"""Annotate one warm full-clip run without changing the benchmark's math.

Use benchmark_layout's arguments, with one index, a full warmup and two repeats.
Repeat zero is an untraced control; repeat one is captured on rank zero with
Nsight Systems --capture-range=cudaProfilerApi --capture-range-end=stop.
Other ranks run normally, avoiding eight simultaneous trace collectors.
"""

import functools
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import benchmark_layout as benchmark
import torch
import torch.distributed as dist


@contextmanager
def nvtx(name):
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def annotate(owner, name, label, restores):
    original = getattr(owner, name)

    @functools.wraps(original)
    def call(*args, **kwargs):
        with nvtx(label):
            return original(*args, **kwargs)

    setattr(owner, name, call)
    restores.append((owner, name, original))


def instrument(model):
    import attention
    import comfy.ldm.minimax.model as h3
    import sequence_parallel

    restores = []
    for name, module in model.named_modules():
        annotate(module, "forward", f"module:{name or 'model'}:{type(module).__name__}", restores)
    for name in ("preprocess_text_embeds", "_embed_and_pack", "_time_embedding", "_run_blocks"):
        annotate(model, name, name, restores)
    for name in ("_mod_scale_shift", "_mod_gate", "_pdd_head"):
        annotate(h3, name, name, restores)
    annotate(sequence_parallel, "exchange_tokens", "transport:pack_exchange_unpack", restores)
    if os.environ.get("H3_ATTENTION_PIPELINE", "off") != "off":
        import attention_pipeline

        for name in ("pack_int8", "pack_padded", "unpack_int8"):
            annotate(attention_pipeline, name, "transport:pack_exchange_unpack", restores)
        annotate(attention_pipeline.HeadPipeline, "copy_chunk", "collective:ipc_peer_exchange", restores)
    if os.environ.get("H3_MLP_FUSION") == "native":
        import native_mlp_fusion

        annotate(native_mlp_fusion, "forward", "projection:native_swiglu", restores)
    if os.environ.get("H3_QKV_FUSION") == "native":
        import native_qkv_packet

        annotate(native_qkv_packet, "project", "projection:native_qkv_packet", restores)
    if any(getattr(block.attn, "h3_transport", "").startswith("int8_ipc") for block in model.blocks):
        import ipc_transport

        annotate(ipc_transport.PullExchange, "__call__", "collective:ipc_peer_exchange", restores)
    annotate(attention, "attention_kernel", "attention:kernel_and_preprocessing", restores)
    for name in ("all_to_all_single", "all_gather_into_tensor", "barrier"):
        annotate(dist, name, f"collective:{name}", restores)
    return restores


def main():
    rank = int(os.environ.get("RANK", 0))
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    output.mkdir(parents=True, exist_ok=True)
    original_load, original_sample = benchmark.load_model, benchmark.sample
    records = {"rank": rank, "samples": []}

    def load(*args, **kwargs):
        started = time.perf_counter()
        model = original_load(*args, **kwargs)
        torch.cuda.synchronize()
        records["model_load_seconds"] = time.perf_counter() - started
        records["resident_allocated_bytes"] = torch.cuda.memory_allocated()
        return model

    def sample(model, *args, **kwargs):
        number = len(records["samples"])
        capture = number == 2 and rank == 0
        restores = instrument(model) if capture else []
        if dist.is_initialized():
            dist.barrier()
        if capture:
            torch.cuda.cudart().cudaProfilerStart()
            torch.cuda.nvtx.range_push("sample:traced_full_clip")
        started = time.perf_counter()
        try:
            result = original_sample(model, *args, **kwargs)
            torch.cuda.synchronize()
        finally:
            elapsed = time.perf_counter() - started
            if capture:
                torch.cuda.nvtx.range_pop()
                torch.cuda.cudart().cudaProfilerStop()
            for owner, name, original in reversed(restores):
                setattr(owner, name, original)
        records["samples"].append(
            {
                "number": number,
                "captured": capture,
                "sample_wall_seconds": elapsed,
                "denoise_seconds": result["denoise_seconds"],
            }
        )
        (output / f"profile-rank{rank}.json").write_text(json.dumps(records, indent=2))
        return result

    benchmark.load_model, benchmark.sample = load, sample
    benchmark.main()


if __name__ == "__main__":
    main()
