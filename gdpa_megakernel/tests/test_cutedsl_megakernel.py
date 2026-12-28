"""Regression tests for packed two-head CuTe DSL GDPA forward."""

import unittest
from importlib.util import find_spec
from itertools import accumulate

from oss_test_utils import torch

if find_spec("cutlass") is None or find_spec("triton") is None:
    raise unittest.SkipTest("CuTe DSL and Triton are required")

from cutedsl import FusedForward, choose_splits


def reference(q, k, v, offsets):
    x = q.float().flatten(1)
    mean = x.mean(-1)
    inv = (x.var(-1, correction=0) + 1e-5).rsqrt()
    normalized = ((x - mean[:, None]) * inv[:, None]).view_as(q)
    pieces = []
    for sample, (a, b) in enumerate(zip(offsets, offsets[1:])):
        keys = k[sample * 128 : (sample + 1) * 128].transpose(0, 1).float()
        vals = v[sample * 128 : (sample + 1) * 128].transpose(0, 1).float()
        query = normalized[a:b].transpose(0, 1).bfloat16().float()
        logits = query @ keys.transpose(1, 2)
        p = torch.nn.functional.gelu(logits, approximate="tanh").bfloat16()
        pieces.append((p.float() @ vals).transpose(0, 1))
    residual = normalized + torch.cat(pieces)
    rrms = (residual.square().mean((1, 2)) + 1e-5).rsqrt()
    out = (residual * rrms[:, None, None] + q.float()).bfloat16()
    return out, torch.stack((mean, inv, rrms))


def inputs(lengths):
    offsets = torch.tensor([0, *accumulate(lengths)], device="cuda", dtype=torch.int32)
    rows = len(lengths) * 128
    q, k, v = [
        torch.randn((n, 2, 128), device="cuda", dtype=torch.bfloat16)
        for n in (sum(lengths), rows, rows)
    ]
    return q, k, v, offsets


class ScheduleTest(unittest.TestCase):
    def test_policy(self):
        for batch, splits in [
            (1, 8),
            (32, 8),
            (33, 4),
            (64, 4),
            (65, 2),
            (256, 2),
            (257, 1),
            (768, 1),
        ]:
            self.assertEqual(choose_splits(batch), splits)
        with self.assertRaises(ValueError):
            choose_splits(0)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 0),
    "Requires SM100",
)
class CuTeForwardTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2025)
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", old)

    def test_packed_inputs_and_empty_spans(self):
        # Exercise both partial tiles and empty tasks when there are fewer tiles
        # than splits. A large grid also exercises reassignment through CLC.
        for lengths in (
            [64],
            [0, 1, 63, 64, 65, 127, 128, 129, 257, 3000, 0],
            [65, 191, 1, 256] * 64,
        ):
            q, k, v, offsets = inputs(lengths)
            ref, stats = reference(q, k, v, offsets.tolist())
            expected = torch.argsort(
                (offsets.diff() - 1).clamp_min(0) // 64, descending=True, stable=True
            ).int()
            baseline = None
            for splits in (1, 2, 4, 8):
                for sort in (False, True):
                    with self.subTest(batch=len(lengths), splits=splits, sort=sort):
                        f = FusedForward(q, k, v, offsets, splits=splits, sort=sort)
                        for _ in range(3):
                            f.out.fill_(float("nan"))
                            f.moments.fill_(float("nan"))
                            out, moments = f()
                            if baseline is None:
                                torch.testing.assert_close(
                                    moments[:2], stats[:2], atol=2e-5, rtol=2e-5
                                )
                                torch.testing.assert_close(
                                    moments[2], stats[2], atol=3e-5, rtol=0.01
                                )
                                torch.testing.assert_close(out, ref, atol=0.032, rtol=0.016)
                                baseline = (out.clone(), moments.clone())
                            for value, original in zip((out, moments), baseline):
                                self.assertTrue(
                                    torch.equal(value.view(torch.uint8), original.view(torch.uint8))
                                )
                        order = (
                            expected
                            if sort
                            else torch.arange(len(lengths), dtype=torch.int32, device=q.device)
                        )
                        self.assertTrue(torch.equal(f.order, order))

    def test_heads_and_v_descriptor(self):
        q, k, v, offsets = inputs([64])
        q.fill_(1)
        q[:, :, 64:].fill_(-1)
        k.zero_()
        k[0, :, 0] = 8
        v.copy_(torch.arange(1, 129, device=v.device, dtype=v.dtype)[:, None, None])
        out, _ = FusedForward(q, k, v, offsets)()
        torch.testing.assert_close(out, reference(q, k, v, [0, 64])[0], rtol=0, atol=0)
        self.assertTrue(torch.equal(out[:, 0], out[:, 1]))

    def test_graph_replay_and_in_place_updates(self):
        args = inputs([1, 65, 129, 3000] * 4)
        plan = FusedForward(*args)
        self.assertEqual(plan.splits, 8)
        control = FusedForward(*args, splits=1, sort=False)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            plan()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                plan()
            for _ in range(4):
                args[0].normal_()
                ref = control()
                plan.order.fill_(-1)
                graph.replay()
                for x, y in zip((plan.out, plan.moments), ref):
                    self.assertTrue(torch.equal(x, y))
        torch.cuda.current_stream().wait_stream(stream)

    def test_reject_bad_inputs(self):
        q, k, v, offsets = inputs([1, 65])
        for splits in (0, 3, 16, True):
            with self.assertRaises(ValueError):
                FusedForward(q, k, v, offsets, splits=splits)
        for bad in (offsets.long(), offsets + 1, offsets.flip(0)):
            with self.assertRaises(ValueError):
                FusedForward(q, k, v, bad)
        with self.assertRaises(ValueError):
            FusedForward(q, k, v, offsets, max_q_len=64)
        with self.assertRaises(ValueError):
            FusedForward(q, k[:-1], v, offsets)
        with self.assertRaises(ValueError):
            FusedForward(q.float(), k, v, offsets)


if __name__ == "__main__":
    unittest.main()
