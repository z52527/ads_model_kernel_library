"""SM100a primitives used inside the 64x128 CuTe kernel. Shared addresses are bytes."""

from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


def _asm(code, args, outputs, *, effects=True, loc=None, ip=None):
    """Use register tuples for instructions that transfer a whole fragment per lane."""
    kinds = {"r": (Int32, T.i32), "l": (Int64, T.i64), "f": (Float32, T.f32)}
    types = [kinds[k][1]() for k in outputs]
    result_type = None
    if types:
        result_type = types[0] if len(types) == 1 else llvm.StructType.get_literal(types)
    constraints = ["=" + k for k in outputs] + [k for k, _ in args]
    operands = [kinds[k][0](value).ir_value(loc=loc, ip=ip) for k, value in args]
    op = llvm.inline_asm(
        result_type,
        operands,
        "{\n" + code + "\n}",
        ",".join(constraints),
        has_side_effects=effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if len(types) == 1:
        return kinds[outputs][0](op)
    return tuple(
        kinds[k][0](llvm.extractvalue(types[i], op, [i], loc=loc, ip=ip))
        for i, k in enumerate(outputs)
    )


def _registers(first, count):
    return "{" + ", ".join("$" + str(i) for i in range(first, first + count)) + "}"


@dsl_user_op
def load_bf16x8(addr, *, loc=None, ip=None):
    return _asm("ld.shared.v4.b32 {$0,$1,$2,$3}, [$4];", [("r", addr)], "rrrr", loc=loc, ip=ip)


@dsl_user_op
def expand_bf16x8(words, *, loc=None, ip=None):
    code = [".reg .b16 lo, hi;"]
    for i in range(4):
        code.append(f"mov.b32 {{lo,hi}}, ${i + 8};")
        code.append(f"cvt.f32.bf16 ${2 * i}, lo; cvt.f32.bf16 ${2 * i + 1}, hi;")
    return _asm("\n".join(code), [("r", w) for w in words], "f" * 8, effects=False, loc=loc, ip=ip)


@dsl_user_op
def store_bf16x8(addr, vals, *, loc=None, ip=None):
    code = [".reg .b32 w<4>;"]
    for i in range(4):
        code.append(f"cvt.rn.bf16x2.f32 w{i}, ${2 * i + 2}, ${2 * i + 1};")
    code.append("st.shared.v4.b32 [$0], {w0,w1,w2,w3};")
    _asm("\n".join(code), [("r", addr)] + [("f", x) for x in vals], "", loc=loc, ip=ip)


@dsl_user_op
def tmem_store(addr, values, *, loc=None, ip=None):
    # Two half-warps cover the same 16 rows, with adjacent column groups.
    n = len(values)
    assert n in (8, 16)
    kind = "f" if n == 8 else "r"
    code = (
        f"tcgen05.st.sync.aligned.16x32bx2.x{n}.b32 [$0], {n}, {_registers(1, n)};\n"
        "tcgen05.wait::st.sync.aligned;"
    )
    _asm(code, [("r", addr)] + [(kind, x) for x in values], "", loc=loc, ip=ip)


@dsl_user_op
def tmem_load(addr, *, loc=None, ip=None):
    code = f"tcgen05.ld.sync.aligned.16x32bx2.x32.b32 {_registers(0, 32)}, [$32], 32;"
    return _asm(code + "\ntcgen05.wait::ld.sync.aligned;", [("r", addr)], "f" * 32, loc=loc, ip=ip)


@dsl_user_op
def fast_gelu_group(x, *, loc=None, ip=None):
    """Packed fast GELU with the TLX coefficients and one final BF16 rounding."""
    code = [
        ".reg .b64 x<16>, t<16>, alpha, beta, halfv;",
        ".reg .f32 lo<16>, hi<16>;",
        "mov.b64 alpha, 0x3f4c422a3f4c422a;",
        "mov.b64 beta, 0x3d1222793d122279;",
        "mov.b64 halfv, 0x3f0000003f000000;",
    ]
    for i in range(16):
        code.append(f"mov.b64 x{i}, {{${16 + 2 * i}, ${17 + 2 * i}}};")
    for insn in (
        "mul.f32x2 t{0}, x{0}, x{0};",
        "fma.rn.f32x2 t{0}, beta, t{0}, alpha;",
        "mul.f32x2 t{0}, t{0}, x{0};",
        "mov.b64 {{lo{0}, hi{0}}}, t{0};",
        "tanh.approx.f32 lo{0}, lo{0};",
        "tanh.approx.f32 hi{0}, hi{0};",
        "mov.b64 t{0}, {{lo{0}, hi{0}}};",
        "fma.rn.f32x2 t{0}, x{0}, t{0}, x{0};",
        "mul.f32x2 t{0}, t{0}, halfv;",
        "mov.b64 {{lo{0}, hi{0}}}, t{0};",
        "cvt.rn.bf16x2.f32 ${0}, hi{0}, lo{0};",
    ):
        code.extend(insn.format(i) for i in (0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15, 10, 5))
    return _asm(
        "\n".join(code), [("f", v) for v in x], "rrrrrrrrrrrrrrrr", effects=False, loc=loc, ip=ip
    )


@dsl_user_op
def rsqrt(x, *, loc=None, ip=None):
    return _asm("rsqrt.approx.ftz.f32 $0, $1;", [("f", x)], "f", effects=False, loc=loc, ip=ip)


@dsl_user_op
def qk(q_addr, k_addr, score, *, loc=None, ip=None):
    # M64 N128 K16, BF16 x BF16 -> FP32. SMEM descriptors use 16-byte units.
    # Q and K both use 128 B swizzles (64 BF16 columns per slab).
    code = [
        ".reg .b64 qa, kb, da, db;",
        ".reg .b32 id, a, b;",
        ".reg .pred accumulate;",
        "mov.u32 id, 0x04200490;",
        "setp.ne.u32 accumulate, 0, 0;",
        "bfe.u32 a, $1, 4, 14;",
        "bfe.u32 b, $2, 4, 14;",
        "cvt.u64.u32 qa, a;",
        "cvt.u64.u32 kb, b;",
        "or.b64 qa, qa, 0x4000404000000000;",
        "or.b64 kb, kb, 0x4000404000000000;",
    ]
    for i in range(8):
        code.extend(
            [
                f"add.u64 da, qa, {512 * (i // 4) + 2 * (i % 4)};",
                f"add.u64 db, kb, {1024 * (i // 4) + 2 * (i % 4)};",
                "tcgen05.mma.cta_group::1.kind::f16 [$0], da, db, id, accumulate;",
            ]
        )
        if i == 0:
            code.append("setp.eq.u32 accumulate, 0, 0;")
    _asm("\n".join(code), [("r", score), ("r", q_addr), ("r", k_addr)], "", loc=loc, ip=ip)


@dsl_user_op
def pv_group(p, v_addr, acc, start, count, *, loc=None, ip=None):
    # P lives in the high 16 lanes of each TMEM partition. V is MN-major.
    code = [
        ".reg .b64 v, desc;",
        ".reg .b32 id, base;",
        ".reg .pred accumulate;",
        # Never carry the cluster rank bit into the leading dimension.
        "bfe.u32 base, $1, 4, 14;",
        "cvt.u64.u32 v, base;",
        "or.b64 v, v, 0x4000404004000000;",
        "mov.u32 id, 0x04210490;",
        "setp.eq.u32 accumulate, 0, 0;",
    ]
    for i in range(start, start + count):
        code.extend(
            [
                f"add.u64 desc, v, {128 * i};",
                f"tcgen05.mma.cta_group::1.kind::f16 [$0], [$2+{8 * i}], desc, id, accumulate;",
            ]
        )
    _asm("\n".join(code), [("r", acc), ("r", v_addr), ("r", p)], "", loc=loc, ip=ip)


@dsl_user_op
def tma_load(desc, dest, bar, row, col, rows, width, *, loc=None, ip=None):
    # Tensor map box width is the swizzle span in bytes. Each request covers one slab.
    code = [".reg .b32 x, dst;"]
    for slab in range(256 // width):
        code.extend(
            [
                f"add.s32 x, $3, {slab * width // 2};",
                f"add.s32 dst, $1, {slab * rows * width};",
                (
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                    "[dst], [$0, {x,$2}], [$4];"
                ),
            ]
        )
    _asm(
        "\n".join(code),
        [("l", desc), ("r", dest), ("r", row), ("r", col), ("r", bar.toint())],
        "",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def publish_output_map(scratch, gmap, end, *, loc=None, ip=None):
    # A warp has copied the template to SMEM. Cap the last row at this sample's end.
    code = """
    .reg .pred leader;
    .reg .b32 lane;
    mov.u32 lane, %laneid;
    setp.eq.u32 leader, lane, 0;
    @leader tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [$0], 1, $2;
    bar.warp.sync 0xffffffff;
    tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [$1], [$0], 128;
    fence.proxy.tensormap::generic.acquire.gpu [$1], 128;
    """
    _asm(code, [("r", scratch), ("l", gmap), ("r", end)], "", loc=loc, ip=ip)


@dsl_user_op
def store_output(desc, addr, row, col, *, loc=None, ip=None):
    code = """
    .reg .b32 x, src;
    cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {$3,$2}], [$1];
    add.s32 x, $3, 16;
    add.s32 src, $1, 2048;
    cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {x,$2}], [src];
    add.s32 x, $3, 32;
    add.s32 src, $1, 4096;
    cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {x,$2}], [src];
    add.s32 x, $3, 48;
    add.s32 src, $1, 6144;
    cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {x,$2}], [src];
    add.s32 x, $3, 64;
    add.s32 src, $1, 8192;
    cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {x,$2}], [src];
    add.s32 x, $3, 80;
    add.s32 src, $1, 10240;
    cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {x,$2}], [src];
    add.s32 x, $3, 96;
    add.s32 src, $1, 12288;
    cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {x,$2}], [src];
    add.s32 x, $3, 112;
    add.s32 src, $1, 14336;
    cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {x,$2}], [src];


    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;
    """
    _asm(code, [("l", desc), ("r", addr), ("r", row), ("r", col)], "", loc=loc, ip=ip)


@dsl_user_op
def qk_variance(ex2, mean, *, loc=None, ip=None):
    # Match the fused multiply-add used only for the QK operand.
    return _asm(
        ".reg .f32 m; neg.f32 m, $1; fma.rn.f32 $0, m, $1, $2;",
        [("f", mean), ("f", ex2)],
        "f",
        effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mul_rn(x, y, *, loc=None, ip=None):
    return _asm("mul.rn.f32 $0, $1, $2;", [("f", x), ("f", y)], "f", effects=False, loc=loc, ip=ip)


@dsl_user_op
def sum_squares(x, *, loc=None, ip=None):
    # TLX reduces 32 elements in lane order. The even square is fused into
    # the accumulator, the odd square is rounded before the add.
    code = [".reg .f32 s, sq<16>;"]
    for j in range(16):
        code.append(f"mul.rn.f32 sq{j}, ${2 * j + 2}, ${2 * j + 2};")
    code.append("fma.rn.f32 s, $1, $1, sq0;")
    for j in range(1, 16):
        code.append(f"fma.rn.f32 s, ${2 * j + 1}, ${2 * j + 1}, s; add.rn.f32 s, s, sq{j};")
    code.append("mov.f32 $0, s;")
    return _asm("\n".join(code), [("f", v) for v in x], "f", effects=False, loc=loc, ip=ip)


@dsl_user_op
def norm8(values, mean, inv, *, loc=None, ip=None):
    code = [".reg .b64 x<4>, mu, scale;", "mov.b64 mu, {$16,$16}; mov.b64 scale, {$17,$17};"]
    for i in range(4):
        code.append(f"mov.b64 x{i}, {{${8 + 2 * i},${9 + 2 * i}}};")
    for i in range(4):
        code.append(f"sub.f32x2 x{i}, x{i}, mu; mul.f32x2 x{i}, x{i}, scale;")
        code.append(f"mov.b64 {{${2 * i},${2 * i + 1}}}, x{i};")
    return _asm(
        "\n".join(code),
        [("f", v) for v in (*values, mean, inv)],
        "f" * 8,
        effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def deferred_store(addr, values, *, loc=None, ip=None):
    # Two half-warps cover the same 16 rows, with adjacent column groups.
    n = len(values)
    assert n in (8, 16)
    kind = "f" if n == 8 else "r"
    code = f"tcgen05.st.sync.aligned.16x32bx2.x{n}.b32 [$0], {n}, {_registers(1, n)};\n"
    _asm(code, [("r", addr)] + [(kind, x) for x in values], "", loc=loc, ip=ip)
