"""Run with PYTHONPATH=python on an Ada GPU. No model downloads."""
from pathlib import Path
import unittest

import torch

from ada_turbo.cuda import W4A16


class GemvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(4631)
        cls.op = W4A16(Path(__file__).resolve().parents[1] / "cuda/w4a16.cu")

    @classmethod
    def tearDownClass(cls):
        cls.op.close()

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

    def test_graph_on_nondefault_stream(self):
        w = torch.full((7, 64), 0x99, device="cuda", dtype=torch.uint8)
        s = torch.ones(7, 1, device="cuda", dtype=torch.float16)
        x = torch.ones(128, device="cuda", dtype=torch.float16)
        out = torch.empty(7, device="cuda", dtype=torch.float16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                self.op(w, s, x, out)
            x.fill_(0.5)
            graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        self.assertEqual(out.tolist(), [64.0] * 7)

    def test_invalid_input(self):
        w = torch.zeros(8, 64, device="cuda", dtype=torch.uint8)
        s = torch.ones(8, 1, device="cuda", dtype=torch.float16)
        x = torch.ones(128, device="cuda", dtype=torch.float16)
        out = torch.empty(8, device="cuda", dtype=torch.float16)
        for args in [(w, s, x[:127], out), (w, s, x.cpu(), out), (w, s, x.float(), out),
                     (w, s, x, x[:8]), (w, s[1:], x, out), (w, s, x, out[1:]),
                     (w, s, x.repeat(2)[::2], out), (w, s, x.repeat(2)[1:129], out),
                     (w[:0], s[:0], x, out[:0]), (w, s, x.detach().requires_grad_(), out),
                     (w, s.bfloat16(), x, out)]:
            with self.assertRaises(ValueError):
                self.op(*args)


if __name__ == "__main__":
    unittest.main()
