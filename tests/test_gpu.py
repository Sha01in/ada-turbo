"""Run with Python on an Ada GPU. No model downloads."""
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from ada_turbo.cuda import W4A16  # noqa: E402


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(4631)
        cls.op = W4A16(ROOT / "cuda/w4a16.cu")

    @classmethod
    def tearDownClass(cls):
        cls.op.close()

    def test_compiler_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "invalid.cu"
            source.write_text("#error invalid_projection_source\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "invalid_projection_source"):
                W4A16(source)

    def test_reference(self):
        # Generate signed weights first. The CPU oracle never unpacks the GPU buffer.
        for rows, cols in [(1, 128), (3, 256), (5, 384), (17, 1024), (129, 4096)]:
            with self.subTest(rows=rows, cols=cols):
                q = torch.randint(-8, 8, (rows, cols), dtype=torch.int16)
                packed = ((q[:, 0::2] + 8) | ((q[:, 1::2] + 8) << 4)).byte().cuda()
                for dtype, tolerance in [(torch.float16, 0.0006), (torch.bfloat16, 0.004)]:
                    scales = (torch.rand(rows, cols // 128) / 32).to(dtype)
                    x = torch.randn(cols).to(dtype)
                    expected = ((q.double().view(rows, -1, 128) * scales.double().unsqueeze(-1))
                                .view(rows, cols) @ x.double())
                    out = torch.empty(rows, device="cuda", dtype=dtype)
                    actual = self.op(packed, scales.cuda(), x.cuda(), out)
                    torch.testing.assert_close(actual.cpu().double(), expected, atol=2e-5, rtol=tolerance)

    def test_nibble_order_and_scale(self):
        packed = torch.full((1, 128), 0xf0, dtype=torch.uint8, device="cuda")
        scales = torch.tensor([[1.0, 0.5]], dtype=torch.float16, device="cuda")
        x = torch.zeros(256, dtype=torch.float16, device="cuda")
        x[0], x[129] = 1.0, 2.0
        out = torch.empty(1, dtype=torch.float16, device="cuda")
        self.assertEqual(self.op(packed, scales, x, out).item(), -1.0)

    def test_matrix_layout(self):
        # An identity projection reveals every nibble, row and scale directly.
        q = (torch.arange(17 * 256).view(17, 256) * 7 + torch.arange(17)[:, None]) % 16
        packed = (q[:, ::2] | (q[:, 1::2] << 4)).byte().cuda()
        for dtype in (torch.float16, torch.bfloat16):
            scales = torch.tensor([[1.0, 0.5]], dtype=dtype).repeat(17, 1)
            x = torch.eye(256, device="cuda", dtype=dtype)
            out = torch.empty(256, 17, dtype=dtype, device="cuda")
            self.assertIs(self.op(packed, scales.cuda(), x, out), out)
            expected = (q - 8) * scales.repeat_interleave(128, dim=1)
            self.assertTrue(torch.equal(out.cpu(), expected.T))

    def test_matrix_reference_and_batch_invariance(self):
        rng = torch.Generator().manual_seed(771)
        # Span partial row tiles, incomplete warp groups and multiple grid tiles.
        cases = [(1, 1), (2, 2), (3, 3), (7, 4), (8, 5), (9, 6), (15, 7), (16, 8),
                 (17, 9), (23, 11), (31, 15), (32, 16), (33, 17), (129, 32), (512, 64), (4096, 32)]
        for dtype, tolerance in [(torch.float16, 0.001), (torch.bfloat16, 0.005)]:
            for rows, groups in cases:
                cols = groups * 128
                q = torch.randint(-8, 8, (rows, cols), dtype=torch.int16, generator=rng)
                packed = ((q[:, ::2] + 8) | ((q[:, 1::2] + 8) << 4)).byte().cuda()
                x = torch.randn(53, cols, generator=rng).to(dtype)
                scales = (torch.rand(rows, groups, generator=rng) / 32).to(dtype)
                dense = (q.double().view(rows, groups, 128) * scales.double().unsqueeze(-1))
                expected = x.double() @ dense.view(rows, cols).T
                x, scales = x.cuda(), scales.cuda()
                single = torch.empty(53, rows, device="cuda", dtype=dtype)
                for i in range(53):
                    self.op(packed, scales, x[i:i+1], single[i:i+1])
                buffer = torch.empty(53 * rows + 16, device="cuda", dtype=dtype)
                for n in [*range(1, 26), 27, 31, 32, 33, 47, 48, 49, 53]:
                    with self.subTest(dtype=dtype, rows=rows, groups=groups, positions=n):
                        buffer.fill_(-13)
                        out = buffer[8:8+n*rows].view(n, rows)
                        self.op(packed, scales, x[:n], out)
                        self.assertTrue(buffer[:8].eq(-13).all() and buffer[8+n*rows:].eq(-13).all())
                        self.assertTrue(torch.equal(out, single[:n]))
                        error = (out.cpu().double() - expected[:n]).norm()
                        self.assertLess(error.item(), tolerance * expected[:n].norm().item())

    def test_graph_on_nondefault_stream(self):
        w = torch.full((7, 64), 0x99, device="cuda", dtype=torch.uint8)
        s = torch.ones(7, 1, device="cuda", dtype=torch.float16)
        for shape in [(), (1,), (7,), (16,), (17,), (25,)]:
            x = torch.ones(*shape, 128, device="cuda", dtype=torch.float16)
            out = torch.empty(*shape, 7, device="cuda", dtype=torch.float16)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                with torch.cuda.graph(graph, stream=stream):
                    self.op(w, s, x, out)
                x.fill_(0.5)
                graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
            self.assertTrue(out.eq(64).all())

    def test_invalid_input(self):
        w = torch.zeros(8, 64, device="cuda", dtype=torch.uint8)
        s = torch.ones(8, 1, device="cuda", dtype=torch.float16)
        x = torch.ones(128, device="cuda", dtype=torch.float16)
        out = torch.empty(8, device="cuda", dtype=torch.float16)
        misaligned_w = torch.zeros(w.numel() + 2, device="cuda", dtype=w.dtype)[2:].view_as(w)
        misaligned_x = torch.zeros(132, device="cuda", dtype=x.dtype)[4:].view(1, 128)
        for args in [(w, s, x[:127], out), (w, s, x.cpu(), out), (w, s, x.float(), out),
                     (w, s, x, x[:8]), (w, s[1:], x, out), (w, s, x, out[1:]),
                     (w, s, x.repeat(2)[::2], out), (w, s, x.repeat(2)[1:129], out),
                     (w[:0], s[:0], x, out[:0]), (w, s, x.detach().requires_grad_(), out),
                     (w, s.bfloat16(), x, out), (w, s, x[None], out), (w, s, x[None, None], out),
                     (w, s, x.view(2, 64), out), (w, s, x[None, :0], out[None]),
                     (w, s, x[None][:0], out[None][:0]), (w, s, x[None], x[None, :8]),
                     (misaligned_w, s, x[None], out[None]), (w, s, misaligned_x, out[None])]:
            with self.assertRaises(ValueError):
                self.op(*args)
        # The original vector kernel still accepts 2- and 8-byte alignment.
        self.op(misaligned_w, s, misaligned_x[0], out)


if __name__ == "__main__":
    unittest.main()
