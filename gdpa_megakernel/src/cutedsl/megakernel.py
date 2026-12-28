"""BF16 GDPA forward on SM100a with two heads, D=128 and 128 KV rows.

Each two-CTA cluster works on one contiguous span of a sample. One CTA
per head computes the same Q rows. Cluster launch control (CLC) broadcasts
the next task to both CTAs. All five roles advance their tile counters
across tasks so the phase of each circular buffer remains consistent.
"""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Float32, Int32, Int64, cute
from cutlass.cute import arch
from cutlass.cute.nvgpu import tcgen05

from . import sm100_ops as sm

# Byte offsets in dynamic SMEM. Q, K/V, output and normalized Q have
# respectively 3, 3 (combined), 2 and 2 stages. Match the TLX slab order.
KV = 0
RAW = 98304
OUT = 147456
NORM = 180224
STATS = 212992
# Within STATS, offsets are FP32 elements. Two copies of the exchange area.
LN_STATS = 0  # [2 phases, sum/square, sender, 64 rows]
RMS_STATS = 512  # [2 phases, 64 rows] remote square sum
RMS_LOCAL = 640  # [2 warp groups, 64 rows]
MAP_SCRATCH = 216064
TMEM_PTR = 216192
CLC_RESULT = 216208
BARRIERS = 216224
SHARED_BYTES = 216576

# Index in an array of 64-bit mbarriers. Distinct lifetimes for raw Q and Q̂.
RAW_FULL, RAW_FREE, NORM_FULL = 0, 3, 6
KV_FULL, KV_FREE = 9, 12
NORM_FREE, SEED_FULL = 15, 17
SCORE_FULL, P_FULL = 19, 20
ACC_FREE, ACC_FULL = 21, 23
OUT_FULL, OUT_FREE = 25, 27
LN_PEER, RMS_PEER = 29, 31
CLC_READY, CLC_FREE = 33, 34

# Each of the four TMEM partitions holds 16 rows of scores in lanes 0..15
# and 16 rows of P/O in lanes 16..31. P and O occupy disjoint columns.
P_TMEM = 16 << 16
O_TMEM = P_TMEM + 64
PV_K16 = (0, 2)
ACT, LN, MMA, LOAD, STORE = 0, 1, 2, 3, 4


@cute.jit
def raw_addr(base, row, col):
    # SW64
    offset = (col // 32) * 4096 + row * 64 + (col % 32) * 2
    return base + (offset ^ ((offset >> 3) & 48))


@cute.jit
def wide_addr(base, row, col):
    # SW128, two slabs of 64 BF16 columns.
    offset = (col // 64) * 8192 + row * 128 + (col % 64) * 2
    return base + (offset ^ ((offset >> 3) & 112))


@cute.jit
def out_addr(base, row, col):
    offset = (col // 16) * 2048 + row * 32 + (col % 16) * 2
    return base + (offset ^ ((offset >> 3) & 16))


@cute.jit
def layer_norm(smem, bar, stats, moments, tm, head, tile, row0, end):
    tid = arch.thread_idx()[0] - 256
    lane = tid % 32
    warp = tid // 32
    row = warp * 16 + lane % 16
    half = lane // 16
    raw_slot = tile % 3
    slot = tile % 2
    phase = (tile // 2) & 1
    raw = smem + RAW + raw_slot * 16384
    normalized = smem + NORM + slot * 16384
    acc = tm + O_TMEM + slot * 128 + (warp << 21)
    arch.mbarrier_wait(bar + RAW_FULL + raw_slot, (tile // 3) & 1)

    # Keep expanded FP32 fragments 1, 2, 3, 5 and 7 for the second pass.
    total = Float32(0)
    square = Float32(0)
    kept = ()
    ahead = (sm.load_bf16x8(raw_addr(raw, row, half * 8)),)
    for part in cutlass.range_constexpr(8):
        words = ahead[part]
        if cutlass.const_expr(part + 1 < 8):
            ahead = ahead + (sm.load_bf16x8(raw_addr(raw, row, (part + 1) * 16 + half * 8)),)
        values = sm.expand_bf16x8(words)
        if cutlass.const_expr((0x57 >> part) & 1):
            kept = kept + (values,)

        part_sum = values[0]
        part_sq = values[0] * values[0]
        for j in cutlass.range_constexpr(1, 8):
            part_sum = part_sum + values[j]
            part_sq = part_sq + values[j] * values[j]
        total = total + (part_sum + arch.shuffle_sync_bfly(part_sum, 16))
        square = square + (part_sq + arch.shuffle_sync_bfly(part_sq, 16))

    # Each pair of lanes owns one row. One writer sends both FP32 statistics.
    exchange = bar + LN_PEER + slot
    if tid == 0:
        arch.mbarrier_arrive_and_expect_tx(exchange, 512)
    start = LN_STATS + slot * 256
    pos = start + head * 64 + row
    if half == 0:
        stats[pos] = total
        stats[pos + 128] = square
        arch.store_async_dsmem(stats.iterator + pos, total.bitcast(Int32), exchange, 1 - head)
        arch.store_async_dsmem(
            stats.iterator + pos + 128, square.bitcast(Int32), exchange, 1 - head
        )
    arch.barrier(barrier_id=2, number_of_threads=128)
    arch.mbarrier_wait(exchange, phase)
    mean = (stats[start + row] + stats[start + 64 + row]) * (1.0 / 256)
    ex2 = (stats[start + 128 + row] + stats[start + 192 + row]) * (1.0 / 256)
    # The reference SASS uses two rounding paths for the same expression.
    # SMEM (QK) sees an FFMA2. TMEM (PV seed) and saved inv see FMUL2+FADD2.
    inv = sm.rsqrt((ex2 - sm.mul_rn(mean, mean)) + 1e-5)
    qk_inv = sm.rsqrt(sm.qk_variance(ex2, mean) + 1e-5)

    arch.mbarrier_wait(bar + OUT_FREE + slot, phase ^ 1)
    res_dst = smem + OUT + slot * 16384
    arch.mbarrier_wait(bar + NORM_FREE + slot, phase ^ 1)
    arch.mbarrier_wait(bar + ACC_FREE + slot, phase ^ 1)
    # OUT temporarily holds the original Q. Publish its input slot as free
    # once both the BF16 QK operand and the FP32 PV seed have been written.
    # Wait and barrier masks below index the write step, not the fragment.
    for step in cutlass.range_constexpr(8):
        part = cutlass.const_expr((0, 3, 2, 1, 4, 5, 6, 7)[step])
        col = part * 16 + half * 8
        if cutlass.const_expr((0x57 >> part) & 1):
            values = kept[(0, 1, 2, 0, 3, 0, 4, 0)[part]]
        else:
            words = sm.load_bf16x8(raw_addr(raw, row, col))
            values = sm.expand_bf16x8(words)
        norm = sm.norm8(values, mean, inv)
        sm.store_bf16x8(raw_addr(res_dst, row, col), values)
        sm.store_bf16x8(wide_addr(normalized, row, col), sm.norm8(values, mean, qk_inv))
        if cutlass.const_expr((0xB2 >> step) & 1):
            sm.tmem_store(acc + part * 16, norm)
        else:
            sm.deferred_store(acc + part * 16, norm)
        if cutlass.const_expr((0xF1 >> step) & 1):
            arch.barrier(barrier_id=2, number_of_threads=128)
    arch.fence_view_async_shared()
    arch.barrier(barrier_id=2, number_of_threads=128)
    if tid == 0:
        arch.mbarrier_arrive(bar + RAW_FREE + raw_slot)
        arch.mbarrier_arrive(bar + NORM_FULL + raw_slot)
        arch.mbarrier_arrive(bar + SEED_FULL + slot)
    if (half == 0) & (head == 0) & (row0 + row < end):
        moments[0, row0 + row] = mean
        moments[1, row0 + row] = inv


@cute.jit
def activate(smem, bar, stats, moments, tm, head, tile, row0, end):
    tid = arch.thread_idx()[0]
    lane = tid % 32
    warp = tid // 32
    row = (warp % 4) * 16 + lane % 16
    group = warp // 4
    col = group * 64 + (lane // 16) * 32
    partition = (warp % 4) << 21
    slot = tile % 2
    phase = (tile // 2) & 1
    arch.mbarrier_wait(bar + SCORE_FULL, tile & 1)
    scores = sm.tmem_load(tm + partition + group * 64)
    packed = sm.fast_gelu_group(scores)
    sm.tmem_store(tm + P_TMEM + partition + group * 32, packed)
    arch.barrier(barrier_id=1, number_of_threads=256)
    if tid == 0:
        arch.mbarrier_arrive(bar + P_FULL)

    arch.mbarrier_wait(bar + ACC_FULL + slot, phase)
    values = sm.tmem_load(tm + O_TMEM + slot * 128 + partition + group * 64)

    # Two half-warps, then two warp groups, then the other CTA.
    part_sq = sm.sum_squares(values)
    part_sq = part_sq + arch.shuffle_sync_bfly(part_sq, 16)
    if lane < 16:
        stats[RMS_LOCAL + group * 64 + row] = part_sq
    arch.barrier(barrier_id=1, number_of_threads=256)
    if tid == 0:
        arch.mbarrier_arrive(bar + ACC_FREE + slot)
    local_sq = stats[RMS_LOCAL + row] + stats[RMS_LOCAL + 64 + row]
    exchange = bar + RMS_PEER + slot
    if tid == 0:
        arch.mbarrier_arrive_and_expect_tx(exchange, 256)
    pos = RMS_STATS + slot * 64 + row
    if (group == 0) & (lane < 16):
        arch.store_async_dsmem(stats.iterator + pos, local_sq.bitcast(Int32), exchange, 1 - head)
    arch.mbarrier_wait(exchange, phase)
    rrms = sm.rsqrt((local_sq + stats[pos]) * (1.0 / 256) + 1e-5)
    if (group == 0) & (lane < 16) & (head == 0) & (row0 + row < end):
        moments[2, row0 + row] = rrms

    # All ACT warps must read the residual before any warp overwrites OUT.
    raw = smem + OUT + slot * 16384
    residual = ()
    for i in cutlass.range_constexpr(4):
        residual = residual + (sm.load_bf16x8(raw_addr(raw, row, col + i * 8)),)
    arch.barrier(barrier_id=1, number_of_threads=256)
    out = smem + OUT + slot * 16384
    for i in cutlass.range_constexpr(4):
        raw_values = sm.expand_bf16x8(residual[i])
        # Preserve the rounding between multiply and add in the TLX epilogue.
        result = ()
        for j in cutlass.range_constexpr(8):
            result = result + (sm.mul_rn(values[i * 8 + j], rrms) + raw_values[j],)
        sm.store_bf16x8(out_addr(out, row, col + i * 8), result)
    arch.fence_view_async_shared()
    arch.barrier(barrier_id=1, number_of_threads=256)
    if tid == 0:
        arch.mbarrier_arrive(bar + OUT_FULL + slot)


@cute.jit
def matrix_multiply(smem, bar, tm, tile, kv_count, first: cutlass.Constexpr):
    k = kv_count % 3
    v = (kv_count + 1) % 3
    slot = tile % 2
    phase = (tile // 2) & 1
    if cutlass.const_expr(first):
        arch.mbarrier_wait(bar + KV_FULL + k, (kv_count // 3) & 1)
    arch.mbarrier_wait(bar + NORM_FULL + tile % 3, (tile // 3) & 1)
    arch.fence_view_async_shared()
    with arch.elect_one():
        sm.qk(smem + NORM + slot * 16384, smem + KV + k * 32768, tm)
        tcgen05.commit(bar + SCORE_FULL)
        tcgen05.commit(bar + NORM_FREE + slot)
    if cutlass.const_expr(first):
        arch.mbarrier_wait(bar + KV_FULL + v, ((kv_count + 1) // 3) & 1)
    arch.mbarrier_wait(bar + SEED_FULL + slot, phase)
    arch.mbarrier_wait(bar + P_FULL, tile & 1)
    acc = tm + O_TMEM + slot * 128
    # Submit eight K16 operations in two groups. ACC_FULL expects two arrivals.
    with arch.elect_one():
        for group in cutlass.range_constexpr(2):
            sm.pv_group(tm + P_TMEM, smem + KV + v * 32768, acc, PV_K16[group], (2, 6)[group])
            tcgen05.commit(bar + ACC_FULL + slot)


@cute.jit
def load_tile(smem, bar, maps, tile, sample, row0, col, kv_count, first: cutlass.Constexpr):
    slot = tile % 3
    arch.mbarrier_wait(bar + RAW_FREE + slot, ((tile // 3) & 1) ^ 1)
    q_ready = bar + RAW_FULL + slot
    with arch.elect_one():
        arch.mbarrier_arrive_and_expect_tx(q_ready, 16384)
        sm.tma_load(maps, smem + RAW + slot * 16384, q_ready, row0, col, 64, 64)
    if cutlass.const_expr(first):
        for i in cutlass.range_constexpr(2):
            stage = (kv_count + i) % 3
            arch.mbarrier_wait(bar + KV_FREE + stage, (((kv_count + i) // 3) & 1) ^ 1)
            kv_ready = bar + KV_FULL + stage
            with arch.elect_one():
                arch.mbarrier_arrive_and_expect_tx(kv_ready, 32768)
                sm.tma_load(
                    maps + (i + 1) * 128,
                    smem + KV + stage * 32768,
                    kv_ready,
                    sample * 128,
                    col,
                    128,
                    128,
                )


@cute.jit
def write_tile(smem, bar, tile, output_map, row0, col):
    slot = tile % 2
    arch.mbarrier_wait(bar + OUT_FULL + slot, (tile // 2) & 1)
    with arch.elect_one():
        sm.store_output(output_map, smem + OUT + slot * 16384, row0, col)
        arch.mbarrier_arrive(bar + OUT_FREE + slot)


@cute.jit
def run_role(
    role: cutlass.Constexpr,
    base,
    bar,
    stats,
    moments,
    tm,
    offsets,
    order,
    maps,
    splits: cutlass.Constexpr,
):
    block = arch.block_idx()[0]
    head = block % 2
    tid = arch.thread_idx()[0]
    clc = base + CLC_RESULT
    work = block // 2
    tile = Int32(0)
    kv_count = Int32(0)
    work_phase = Int32(0)
    while work >= 0:
        if cutlass.const_expr(role == STORE):
            # A single multicast CLC request for both heads. Do not overwrite
            # its response until all five groups in each CTA have read it.
            if head == 0:
                arch.mbarrier_wait(bar + CLC_FREE, work_phase ^ 1)
            with arch.elect_one():
                arch.mbarrier_arrive_and_expect_tx(bar + CLC_READY, 16)
                if head == 0:
                    arch.issue_clc_query(bar + CLC_READY, clc, multicast=True)
        # Apply the same mapping to the initial block and subsequent CLC tasks.
        # Keep the one-split specialization free of extra indexing arithmetic.
        if cutlass.const_expr(splits == 1):
            sample = order[work]
            begin = offsets[sample]
            end = offsets[sample + 1]
        else:
            sample = order[work // splits]
            part = work % splits
            origin = offsets[sample]
            end = offsets[sample + 1]
            total = (end - origin + 63) // 64
            first = (total * part) // splits
            stop = (total * (part + 1)) // splits
            begin = origin + first * 64
            count = stop - first
            # Empty spans skip both Q and KV loads. Only the final nonempty
            # span may end in a partial tile. Clip it at the real sample end.
        if cutlass.const_expr(role == STORE):
            # Private output descriptor per physical CTA. Never write past
            # the current jagged interval, even when the next sample runs first.
            output_map = maps.toint() + 512 + block * 128
            scratch = cute.make_tensor(
                cute.recast_ptr(base + MAP_SCRATCH, dtype=Int32), cute.make_layout(32)
            )
            template = cute.make_tensor(
                cute.recast_ptr(maps + 384, dtype=Int32), cute.make_layout(32)
            )
            lane = arch.lane_idx()
            scratch[lane] = template[lane]
            arch.sync_warp()
            sm.publish_output_map(base.toint() + MAP_SCRATCH, output_map, end + Int32(end == 0))

        if cutlass.const_expr(splits == 1):
            count = (end - begin + 63) // 64
        # Peel the first Q tile of each nonempty span for LOAD and MMA.
        # The steady-state loop never waits for K/V a second time.
        if cutlass.const_expr(role == LOAD or role == MMA):
            if count > 0:
                if cutlass.const_expr(role == LOAD):
                    load_tile(
                        base.toint(),
                        bar,
                        maps.toint(),
                        tile,
                        sample,
                        begin,
                        head * 128,
                        kv_count,
                        True,
                    )
                else:
                    matrix_multiply(base.toint(), bar, tm, tile, kv_count, True)
        for i in cutlass.range(1 if role in (LOAD, MMA) else 0, count, unroll=1):
            row0 = begin + i * 64
            if cutlass.const_expr(role == LOAD):
                load_tile(
                    base.toint(),
                    bar,
                    maps.toint(),
                    tile + i,
                    sample,
                    row0,
                    head * 128,
                    kv_count,
                    False,
                )
            elif cutlass.const_expr(role == LN):
                layer_norm(base.toint(), bar, stats, moments, tm, head, tile + i, row0, end)
            elif cutlass.const_expr(role == MMA):
                matrix_multiply(base.toint(), bar, tm, tile + i, kv_count, False)
            elif cutlass.const_expr(role == ACT):
                activate(base.toint(), bar, stats, moments, tm, head, tile + i, row0, end)
            else:
                write_tile(base.toint(), bar, tile + i, output_map, row0, head * 128)
        if cutlass.const_expr(role == MMA):
            if count > 0:
                with arch.elect_one():
                    tcgen05.commit(bar + KV_FREE + kv_count % 3)
                    tcgen05.commit(bar + KV_FREE + (kv_count + 1) % 3)
        if count > 0:
            kv_count = kv_count + 2
        tile = tile + count

        arch.mbarrier_wait(bar + CLC_READY, work_phase)
        next_block, _, _, valid = arch.clc_response(clc)
        work = Int32(-1)
        if valid:
            work = next_block // 2
        if cutlass.const_expr(role == ACT):
            arch.barrier(barrier_id=1, number_of_threads=256)
        elif cutlass.const_expr(role == LN):
            arch.barrier(barrier_id=2, number_of_threads=128)
        else:
            arch.sync_warp()
        if tid == (0, 256, 384, 416, 448)[role]:
            arch.mbarrier_arrive(bar + CLC_FREE, peer_cta_rank_in_cluster=0)
        work_phase = work_phase ^ 1


@cute.kernel
def fused_forward(
    q_offsets: cute.Pointer,
    seq_order: cute.Pointer,
    maps: cute.Pointer,
    moment_ptr: cute.Pointer,
    nrows: Int32,
    batches: Int32,
    splits: cutlass.Constexpr,
):
    offsets = cute.make_tensor(q_offsets, cute.make_layout(batches + 1))
    order = cute.make_tensor(seq_order, cute.make_layout(batches))
    moments = cute.make_tensor(moment_ptr, cute.make_layout((3, nrows), stride=(nrows, 1)))
    base = arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
    bar = cute.recast_ptr(base + BARRIERS, dtype=Int64)
    stats = cute.make_tensor(cute.recast_ptr(base + STATS, dtype=Float32), cute.make_layout(768))
    taddr = cute.recast_ptr(base + TMEM_PTR, dtype=Int32)
    warp = arch.make_warp_uniform(arch.warp_idx())
    if warp == 0:
        with arch.elect_one():
            for i in cutlass.range_constexpr(35):
                arrivals = 1
                if cutlass.const_expr(i == CLC_FREE):
                    arrivals = 10
                if cutlass.const_expr(i == ACC_FULL or i == ACC_FULL + 1):
                    arrivals = 2
                arch.mbarrier_init(bar + i, arrivals)
            arch.mbarrier_init_fence()
        arch.alloc_tmem(512, taddr, is_two_cta=False)
        arch.relinquish_tmem_alloc_permit(is_two_cta=False)
    arch.cluster_arrive()
    arch.cluster_wait()
    tm_ptr = arch.retrieve_tmem_ptr(Float32, 16, taddr)
    tm = tm_ptr.toint()

    # Per-thread register budgets for ACT, LayerNorm and the control warp group.
    if warp < 8:
        arch.setmaxregister_increase(152)
        run_role(ACT, base, bar, stats, moments, tm, offsets, order, maps, splits)
    elif warp < 12:
        arch.setmaxregister_decrease(104)
        run_role(LN, base, bar, stats, moments, tm, offsets, order, maps, splits)
    else:
        arch.setmaxregister_decrease(88)
        if warp == 12:
            run_role(MMA, base, bar, stats, moments, tm, offsets, order, maps, splits)
        elif warp == 13:
            run_role(LOAD, base, bar, stats, moments, tm, offsets, order, maps, splits)
        elif warp == 14:
            run_role(STORE, base, bar, stats, moments, tm, offsets, order, maps, splits)
        # Warp 15 only participates in the cluster rendezvous.
    arch.cluster_arrive()
    arch.cluster_wait()
    if warp == 0:
        arch.dealloc_tmem(tm_ptr, 512, is_two_cta=False)


@cute.jit
def launch(
    q_offsets: cute.Pointer,
    seq_order: cute.Pointer,
    maps: cute.Pointer,
    moments: cute.Pointer,
    nrows: Int32,
    batches: Int32,
    stream: cuda.CUstream,
    splits: cutlass.Constexpr,
):
    fused_forward(q_offsets, seq_order, maps, moments, nrows, batches, splits).launch(
        grid=(batches * splits * 2, 1, 1),
        block=(512, 1, 1),
        cluster=(2, 1, 1),
        smem=SHARED_BYTES,
        min_blocks_per_mp=1,
        stream=stream,
    )
