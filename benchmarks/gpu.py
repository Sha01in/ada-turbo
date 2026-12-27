"""Model-free batch-one CUDA graphs for packed INT4 and dense GEMV."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import statistics
import time

import torch

from ada_turbo.cuda import W4A16


def sample(rows, cols, dtype):
    # Exact multiples of 1/256 keep even the dense BF16 materialization exact.
    packed = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, device="cuda")
    scales = torch.randint(1, 16, (rows, cols // 128), device="cuda").to(dtype) / 256
    dense = torch.empty((rows, cols), device="cuda", dtype=dtype)
    dense[:, ::2].copy_(packed & 15)
    dense[:, 1::2].copy_(packed >> 4)
    dense.sub_(8).view(rows, -1, 128).mul_(scales.unsqueeze(-1))
    other = None
    if dtype == torch.bfloat16:
        # ATen takes the high nibble first and interleaved [scale, zero].
        swapped = (packed << 4) | (packed >> 4)
        converted = torch._convert_weight_to_int4pack(swapped, 8)
        params = torch.stack((scales.T, torch.zeros_like(scales.T)), dim=-1)
        other = (converted, params)
    return packed, scales, dense, other


def capture(callback, stream):
    for _ in range(3):
        callback()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        callback()
    return graph


def measure(graphs, count, rounds):
    # Cycle the starting arm and reverse every cycle to balance ordering.
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = {key: [] for key in graphs}
    for i in range(-6, rounds):
        order = list(graphs)
        offset = i % len(order)
        order = order[offset:] + order[:offset]
        if (i // len(order)) % 2:
            order.reverse()
        for key in order:
            start.record()
            graphs[key].replay()
            end.record()
            end.synchronize()
            if i >= 0:
                samples[key].append(start.elapsed_time(end) * 1000 / count)
    return samples


def benchmark(op, rows, cols, dtype, l2, rounds):
    packed_bytes = rows * (cols // 2 + (cols // 128) * 2)
    copies = math.ceil(2.5 * l2 / packed_bytes)
    matrices = [sample(rows, cols, dtype) for _ in range(copies)]
    x = torch.randn(cols, device="cuda", dtype=dtype)
    actual = torch.empty(rows, device="cuda", dtype=dtype)
    dense_result = torch.empty_like(actual)
    errors = {"packed": [], "dense": []}
    if dtype == torch.bfloat16:
        errors["aten_int4"] = []

    def aten_int4(other):
        weights, params = other
        return torch._weight_int4pack_mm(x[None], weights, 128, params).view(-1)

    def relative_error(output, reference):
        return (output.float() - reference).norm() / reference.norm()

    for packed, scale, dense, other in matrices:
        op(packed, scale, x, actual)
        reference = torch.mv(dense.float(), x.float())
        errors["packed"].append(relative_error(actual, reference))
        errors["dense"].append(relative_error(torch.mv(dense, x), reference))
        if other is not None:
            errors["aten_int4"].append(relative_error(aten_int4(other), reference))
    worst = {key: torch.stack(values).max().item() for key, values in errors.items()}
    tolerance = 0.005 if dtype == torch.bfloat16 else 0.001
    if not all(err < tolerance for err in worst.values()):
        raise AssertionError(f"Reference error exceeds {tolerance}: {worst}")
    result = {"rows": rows, "cols": cols, "dtype": str(dtype), "max_relative_l2_error": worst,
              "packed_bytes_per_matrix": packed_bytes, "dense_bytes_per_matrix": dense.nbytes, "cases": {}}
    for mode in ("reused", "rotating"):
        batch = matrices if mode == "rotating" else [matrices[0]] * copies

        def run_packed():
            for w, s, _, _ in batch:
                op(w, s, x, actual)

        def run_dense():
            for _, _, d, _ in batch:
                torch.mv(d, x, out=dense_result)

        outputs = {"packed": actual, "dense": dense_result}

        def run_aten():
            for _, _, _, other in batch:
                outputs["aten_int4"] = aten_int4(other)

        stream = torch.cuda.current_stream()
        graphs = {"packed": capture(run_packed, stream), "dense": capture(run_dense, stream)}
        if dtype == torch.bfloat16:
            graphs["aten_int4"] = capture(run_aten, stream)
        timings = measure(graphs, copies, rounds)
        # Confirm that replay writes outputs and that both arms use the same final matrix.
        final = torch.mv(batch[-1][2].float(), x.float())
        for key, out in outputs.items():
            out.fill_(float("nan"))
            graphs[key].replay()
            if not relative_error(out, final).item() < tolerance:
                raise AssertionError(f"Invalid graph output for {key}")
        medians = {k: statistics.median(v) for k, v in timings.items()}
        result["cases"][mode] = {
            "distinct_matrices": copies if mode == "rotating" else 1, "launches_per_graph": copies,
            "median_us": medians, "dense_over_packed": medians["dense"] / medians["packed"],
            "samples_us": timings,
        }
        if "aten_int4" in medians:
            result["cases"][mode]["aten_over_packed"] = medians["aten_int4"] / medians["packed"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=60)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    torch.manual_seed(771)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.cuda.get_device_properties(0)
    source = Path(__file__).resolve().parents[1] / "cuda/w4a16.cu"
    report = {"device": dev.name, "sm_count": dev.multi_processor_count,
              "compute_capability": [dev.major, dev.minor], "l2_bytes": dev.L2_cache_size,
              "torch": torch.__version__, "cuda": torch.version.cuda, "rounds": args.rounds,
              "kernel_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "runs": []}
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with W4A16(source) as op:
        report["module_init_ms"] = 1000 * (time.perf_counter() - started)
        with torch.cuda.stream(torch.cuda.Stream()):
            for dtype in (torch.float16, torch.bfloat16):
                for rows, cols in [(4096, 4096), (8192, 4096), (4096, 8192)]:
                    report["runs"].append(benchmark(op, rows, cols, dtype, dev.L2_cache_size, args.rounds))
    report["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report["benchmark_wall_s"] = time.perf_counter() - wall_start
    report["benchmark_cpu_s"] = time.process_time() - cpu_start
    report["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
