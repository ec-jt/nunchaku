"""Exact-byte concurrent GPU pulls from already-mapped same-host IPC buffers."""

import triton
import triton.language as tl


@triton.jit
def _pull(POINTERS, OUTPUT, WORDS: tl.constexpr, WORLD: tl.constexpr, RANK: tl.constexpr, BLOCK: tl.constexpr):
    source = (tl.program_id(0) + RANK) % WORLD
    pos = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    pointer = tl.load(POINTERS + source).to(tl.pointer_type(tl.int32))
    # Bypass per-SM L1 for buffers updated by a different GPU each generation.
    value = tl.load(pointer + pos, pos < WORDS, 0, cache_modifier=".cg")
    tl.store(OUTPUT.to(tl.pointer_type(tl.int32)) + source * WORDS + pos, value, pos < WORDS)


def pull_packets(pointers, output, rank, block=1024):
    world, size = output.shape
    if size % 4 or block not in (256, 512, 1024, 2048, 4096):
        raise ValueError("Peer packets require word alignment and a supported block size")
    _pull[(world, triton.cdiv(size // 4, block))](pointers, output, size // 4, world, rank, block, num_warps=4)
