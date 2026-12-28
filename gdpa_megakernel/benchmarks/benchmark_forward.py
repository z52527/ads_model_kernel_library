"""Measure complete packed GDPA forwards, including optional live Q-tile sorting."""

import argparse
import csv
import os
import random
import sys
from pathlib import Path
from statistics import median

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cutedsl import FusedForward, choose_splits


def make_inputs(batch, qmax, seed):
    """Same length distribution as generate_jagged_data at sparsity=0.5."""
    torch.manual_seed(seed)
    lengths = torch.randint(1, qmax + 1, (batch,), device="cuda")
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0))).int()
    rows = int(offsets[-1])
    q, k, v = (
        torch.randn((n, 2, 128), device="cuda", dtype=torch.bfloat16)
        for n in (rows, batch * 128, batch * 128)
    )
    return q, k, v, offsets


def capture(fn):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn()
    graph.replay()
    return graph, result


def timed_us(graph, replays):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    graph.replay()
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / replays


def tlx_plan(inputs, qmax):
    # Use the repository's fixed short-KV configuration by default.
    os.environ.setdefault("ADS_MKL_DISABLE_AUTOTUNE", "1")
    os.environ.setdefault("TRITON_ALLOW_NON_CONSTEXPR_GLOBALS", "1")
    from tlx_gdpa_megakernel import tlx_gdpa_megakernel

    q, k, v, offsets = inputs
    kv_offsets = torch.arange(len(offsets), dtype=torch.int32, device=q.device) * 128

    def forward():
        return tlx_gdpa_megakernel(
            query=q,
            key=k,
            value=v,
            query_offset=offsets,
            key_offset=kv_offsets,
            output_offset=offsets,
            max_seq_len_q=qmax,
            max_seq_len_kv=128,
            qk_scale=1.0,
            activation="fast_gelu",
            enable_tma=True,
            enable_ws=True,
            fused_layernorm=True,
            fused_q_residual_add=True,
            fused_rms_norm=True,
            fused_residual_add=True,
            residual=q,
        )

    return forward


def benchmark(args, batch, qmax, seed, writer):
    inputs = make_inputs(batch, qmax, seed)
    live = {"on": [True], "off": [False], "both": [False, True]}[args.sort]
    plans = {}
    for s in args.splits:
        splits = None if s == "auto" else int(s)
        for sort in live:
            plan = FusedForward(*inputs, splits=splits, sort=sort, max_q_len=qmax)
            plans[("cutedsl", plan.splits, int(sort))] = plan
    if args.include_tlx:
        plans[("tlx", 1, 0)] = tlx_plan(inputs, qmax)

    # Hold on to all plans, graph outputs and descriptors through the last replay.
    captured = {key: capture(fn) for key, fn in plans.items()}
    ref_plan = FusedForward(*inputs, splits=1, sort=False)
    ref = ref_plan()
    for result in ref:
        if not torch.isfinite(result).all():
            raise ValueError("Non-finite one-split reference")
    for key, (graph, result) in captured.items():
        graph.replay()
        if key[0] == "tlx":
            torch.testing.assert_close(result, ref[0], atol=0.032, rtol=0.016)
        else:
            for x, y in zip(result, ref):
                if not torch.equal(x.view(torch.uint8), y.view(torch.uint8)):
                    raise AssertionError(f"{key} failed one-split validation")

    rng = random.Random(seed)
    # Rotate the start position and reverse each ordering to balance clock drift.
    cases = list(plans)
    rounds = []
    while len(rounds) < args.rounds:
        rng.shuffle(cases)
        for i in range(len(cases)):
            order = cases[i:] + cases[:i]
            rounds.extend((order, order[::-1]))
    rounds = rounds[: args.rounds]
    rng.shuffle(rounds)
    times = [{key: timed_us(captured[key][0], args.replays) for key in order} for order in rounds]
    for provider, splits, sort in plans:
        key = (provider, splits, sort)
        base = ("cutedsl", 1, sort)
        gain = ""
        if provider == "cutedsl" and base in captured:
            gain = round(median(100 * (1 - r[key] / r[base]) for r in times), 4)
        writer.writerow(
            [
                batch,
                qmax,
                seed,
                len(inputs[0]),
                provider,
                splits,
                sort,
                provider == "cutedsl" and splits == choose_splits(batch),
                round(median(r[key] for r in times), 4),
                gain,
            ]
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batches", type=int, nargs="+", default=[16, 64, 128, 256, 768])
    p.add_argument("--qmax", type=int, nargs="+", default=[3000, 5000])
    p.add_argument("--seeds", type=int, nargs="+", default=[2025])
    p.add_argument(
        "--splits", nargs="+", choices=("auto", "1", "2", "4", "8"), default=["1", "2", "4", "8"]
    )
    p.add_argument("--sort", choices=("on", "off", "both"), default="both")
    p.add_argument("--include-tlx", action="store_true")
    p.add_argument("--rounds", type=int, default=32)
    p.add_argument("--replays", type=int, default=32)
    args = p.parse_args()
    if min(*args.batches, *args.qmax, args.rounds, args.replays) < 1:
        p.error("Batch sizes, Qmax, rounds and replays must be positive")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "batch",
            "qmax",
            "seed",
            "q_rows",
            "provider",
            "splits",
            "live_sort",
            "policy_splits",
            "median_us",
            "vs_same_sort_one_split_pct",
        ]
    )
    with torch.inference_mode(), torch.cuda.stream(stream):
        for qmax in args.qmax:
            for batch in args.batches:
                for seed in args.seeds:
                    benchmark(args, batch, qmax, seed, writer)
                    sys.stdout.flush()
    stream.synchronize()


if __name__ == "__main__":
    main()
