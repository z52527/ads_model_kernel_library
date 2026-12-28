"""Select the number of Q spans on the host and order samples on the GPU."""

import triton
import triton.language as tl


def choose_splits(batch: int) -> int:
    """B200 heuristic for jagged Q with Qmax 3000 or 5000 and KV length 128."""
    if batch < 1:
        raise ValueError("Expected a positive batch size")
    if batch <= 32:
        return 8
    if batch <= 64:
        return 4
    if batch <= 256:
        return 2
    return 1


@triton.jit
def _order_q_tiles(offsets, order, B: tl.constexpr, BLOCK: tl.constexpr):
    # One program per tile-count bucket. Within a bucket preserve sample order.
    group = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    start = tl.load(offsets + idx, idx < B, other=0)
    end = tl.load(offsets + idx + 1, idx < B, other=0)
    tile_group = tl.maximum(end - start - 1, 0) // 64
    member = (idx < B) & (tile_group == group)
    before = tl.sum(((idx < B) & (tile_group > group)).to(tl.int32), 0)
    rank = tl.cumsum(member.to(tl.int32), 0) - 1
    tl.store(order + before + rank, idx, member)


def sort_samples(offsets, order, max_q_len):
    """Write the descending Q-tile permutation. Empty samples share bucket zero."""
    batch = order.numel()
    _order_q_tiles[(triton.cdiv(max_q_len, 64),)](
        offsets, order, batch, triton.next_power_of_2(batch), num_warps=4
    )
