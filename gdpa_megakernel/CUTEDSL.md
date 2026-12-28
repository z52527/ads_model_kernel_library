# CuTe DSL GDPA fused forward on SM100

[Kernel](src/cutedsl/megakernel.py) · [SM100 inline PTX](src/cutedsl/sm100_ops.py) ·
[Python interface](src/cutedsl/forward.py) · [Scheduling](src/cutedsl/scheduler.py) ·
[Tests](tests/test_cutedsl_megakernel.py) · [Benchmark](benchmarks/benchmark_forward.py)

This path targets BF16 cross-attention on B200 with two heads, head dimension
128 and exactly 128 K/V rows per sample. Q lengths may differ across samples.
The forward pass uses unit QK scale, fast GELU, two residual additions and
normalization across both heads (256 features per row, epsilon `1e-5`).
It supports dense attention without masks or affine parameters. Backward
and autograd are outside this implementation.

```python
qn = layer_norm(q)
p = gelu(qn @ k.T, approximate="tanh")  # per sample and head
out = rms_norm(p @ v + qn) + q
```

## Run a forward pass

From `gdpa_megakernel/`, start with the [project environment](README.md#run).
The tested environment used Python 3.12, PyTorch 2.10.0 and fbtriton 3.6.1.
Install the optional CuTe DSL dependencies and set the GPU target.

```bash
python -m pip install nvidia-cutlass-dsl==4.6.2 cuda-python==12.9.4
export CUTE_DSL_ARCH=sm_100a
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
```

```python
import torch
from cutedsl import FusedForward

# Two samples with 129 and 65 Q rows. Offsets count rows, before splitting heads.
offsets = torch.tensor([0, 129, 194], device="cuda", dtype=torch.int32)
q = torch.randn(194, 2, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(2 * 128, 2, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn_like(k)

forward = FusedForward(q, k, v, offsets, splits=2)
out, moments = forward()
assert out.shape == q.shape and moments.shape == (3, 194)
```

Pass contiguous, 16-byte aligned tensors on one SM100 device. Q has shape
`[sum(lengths), 2, 128]` and K and V each have shape `[B * 128, 2, 128]`.
Int32 Q offsets start at zero, never decrease and end at the total Q row
count. Individual samples may be empty. At least one row is required overall.

Construct and warm up the plan before CUDA Graph capture. Construction reads
offsets on the host and prepares TMA descriptors. Keep the plan alive and use
one stream at a time. Update Q, K and V in place and recreate the plan for new
offsets or buffer addresses. Each call reuses the BF16 output and three FP32
rows of statistics (mean, inverse standard deviation and inverse RMS).
Clone them to retain results across calls.

## Split-Q and sorting

A task assigns a contiguous span of 64-row Q tiles to a cluster of two CTAs,
one per head. The heads exchange normalization statistics. With `splits=2`,
a sample with five tiles gives tiles 0–1 to one task and 2–4 to the other.
Each nonempty task loads its own K/V once. The tasks write disjoint output
rows in the original order, so no partial outputs need to be combined.
Extra tasks help fill the GPU at small batch sizes and repeat K/V loads.

Omit `splits` for a host heuristic calibrated on B200 for jagged Q with
Qmax 3000 and 5000. Override it with `1` (unsplit), `2`, `4` or `8` to measure
other workloads. The heuristic uses the batch size alone.

| Batch size | Up to 32 | 33–64 | 65–256 | Above 256 |
| --- | ---: | ---: | ---: | ---: |
| Tasks per sample | 8 | 4 | 2 | 1 |

By default a Triton kernel sorts samples by descending Q tile count at each
call. Equal counts preserve input order and empty samples share the first
bucket with one-tile samples. Set `sort=False` to keep input order. The
optional `max_q_len` bounds the sorting grid and must cover every sample.

## Validate and benchmark

```bash
export TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1 ADS_MKL_DISABLE_AUTOTUNE=1
python -m unittest discover -s tests -p 'test_*.py' -v

# Compare the batch policy, unsplit CuTe DSL and the repository TLX implementation.
python benchmarks/benchmark_forward.py --include-tlx --batches 768 16 \
  --qmax 3000 5000 --seeds 2025 2031 --sort on --splits 1 auto --rounds 24 --replays 24

# Sweep 14 batch sizes, both Qmax values and all split and sorting choices.
python benchmarks/benchmark_forward.py \
  --batches 16 32 64 128 160 192 224 256 288 320 384 448 512 768 \
  --seeds 4101 4102 4103 --rounds 16 --replays 16 > grid.csv
```

The tests compare against a PyTorch reference and cover tail tiles, empty
spans, both heads and replay with updated inputs. The benchmark samples Q
lengths uniformly from 1 through Qmax. Before timing it checks each CuTe DSL
output and all three statistics bitwise against unsplit input order. With
`--include-tlx` it also checks the TLX output within BF16 tolerance.

CUDA events measure a group of graph replays per round, including live sorting
when enabled. Input generation, compilation, plan construction and graph
capture are excluded. The CSV reports the median per-forward latency in
microseconds across rounds. The last column is the median paired percentage
latency reduction against one split with the same sorting option. Positive
values mean lower latency. The TLX run above uses the repository's fixed
configuration with autotuning disabled.
