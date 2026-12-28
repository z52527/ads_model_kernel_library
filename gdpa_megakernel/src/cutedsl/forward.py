"""Bind a fixed set of packed Torch tensors for eager execution or CUDA Graph capture."""

import ctypes
from itertools import pairwise

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import cute
from cutlass.cute.runtime import make_ptr

from .megakernel import launch
from .scheduler import choose_splits, sort_samples


def _tensor_map(tensor, rows, width):
    swizzle = {
        32: cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B,
        64: cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
        128: cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
    }
    status, desc = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2,
        tensor.data_ptr(),
        [cuda.cuuint64_t(256), cuda.cuuint64_t(tensor.shape[0])],
        [cuda.cuuint64_t(512)],
        [cuda.cuuint32_t(width // 2), cuda.cuuint32_t(rows)],
        [cuda.cuuint32_t(1), cuda.cuuint32_t(1)],
        cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle[width],
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {status}")
    return ctypes.string_at(desc.getPtr(), 128)


def _pointer(buffer, dtype):
    return make_ptr(dtype, buffer.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


# Packed addresses and dimensions are runtime parameters. Only the split
# count specializes the code on a given device. Never cache tensor buffers.
_kernels = {}


class FusedForward:
    """Bind a packed BF16 input and reusable output buffers on one CUDA stream.

    Use Q [total_rows, 2, 128], K/V [batch * 128, 2, 128], and int32
    offsets [batch + 1]. Construction validates lengths and compiles the kernel.
    Update Q/K/V in place between calls. Recreate the plan for different offsets.
    Keep the plan alive during CUDA Graph replay. This is a forward-only API.
    """

    def __init__(self, q, k, v, offsets, *, splits=None, sort=True, max_q_len=None):
        if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (10, 0):
            raise ValueError("Expected an SM100 GPU")
        if any(
            t.device != q.device or not t.is_contiguous() or t.data_ptr() % 16
            for t in (q, k, v, offsets)
        ):
            raise ValueError("Expected 16-byte aligned contiguous tensors on the same GPU")
        if offsets.ndim != 1 or offsets.dtype != torch.int32 or offsets.numel() < 2:
            raise ValueError("Expected int32 offsets of shape [batch + 1]")
        batch = offsets.numel() - 1
        if (
            q.ndim != 3
            or q.shape[1:] != (2, 128)
            or k.shape != (batch * 128, 2, 128)
            or v.shape != k.shape
            or any(t.dtype != torch.bfloat16 for t in (q, k, v))
        ):
            raise ValueError("Expected packed BF16 Q/K/V with H=2, D=128 and KV length 128")
        rows = q.shape[0]
        if not 0 < rows <= 2**31 - 64:
            raise ValueError("Expected a nonempty packed Q with int32 tile indices")
        self.splits = choose_splits(batch) if splits is None else splits
        if type(self.splits) is not int or self.splits not in (1, 2, 4, 8):
            raise ValueError("splits must be 1, 2, 4, 8 or None")
        if not isinstance(sort, bool):
            raise TypeError("sort must be a boolean")
        bounds = offsets.tolist()
        lengths = [b - a for a, b in pairwise(bounds)]
        if bounds[0] != 0 or bounds[-1] != rows or min(lengths) < 0:
            raise ValueError("Offsets must partition all Q rows")
        self.max_q_len = max(lengths) if max_q_len is None else max_q_len
        if type(self.max_q_len) is not int or self.max_q_len < max(lengths):
            raise ValueError("max_q_len must cover the longest sample")
        self.sort = sort
        self.inputs = (q, k, v)
        with torch.cuda.device(q.device):
            self.offsets = offsets.clone()
            self.order = torch.arange(batch, device=q.device, dtype=torch.int32)
            self.out = torch.empty_like(q)
            self.moments = torch.empty((3, rows), dtype=torch.float32, device=q.device)
            encoded = b"".join(
                (
                    _tensor_map(q, 64, 64),
                    _tensor_map(k, 128, 128),
                    _tensor_map(v, 128, 128),
                    _tensor_map(self.out, 64, 32),
                )
            )
            # Four descriptor templates followed by one mutable output map per CTA.
            self.maps = torch.empty(
                512 + batch * self.splits * 2 * 128, dtype=torch.uint8, device=q.device
            )
            self.maps[:512].copy_(torch.frombuffer(bytearray(encoded), dtype=torch.uint8))
            self.args = (
                _pointer(self.offsets, cutlass.Int32),
                _pointer(self.order, cutlass.Int32),
                _pointer(self.maps, cutlass.Uint8),
                _pointer(self.moments, cutlass.Float32),
                cutlass.Int32(rows),
                cutlass.Int32(batch),
            )
            key = (q.device, self.splits)
            if key not in _kernels:
                _kernels[key] = cute.compile(launch, *self.args, self._stream(), self.splits)
            self.kernel = _kernels[key]

    def _stream(self):
        return cuda.CUstream(torch.cuda.current_stream(self.out.device).cuda_stream)

    def __call__(self):
        """Run optional live sorting and fused forward, returning output and FP32 stats."""
        with torch.cuda.device(self.out.device):
            if self.sort:
                sort_samples(self.offsets, self.order, self.max_q_len)
            self.kernel(*self.args, self._stream())
        return self.out, self.moments
