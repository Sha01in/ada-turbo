"""Time equal numbers of greedy tokens with and without a supplied draft on Ada."""
import argparse
import hashlib
import json
import sys
import time

import torch

from gpu import ROOT, W4A16, capture, device_info, measure
from ada_turbo.verify import verify_greedy

# The bonus prediction puts widths 7/8 and 15/16 on opposite sides of a tile boundary.
WIDTHS = (4, 7, 8, 15, 16)
STARTS = (0, 1, 2, 3)
SEED = 771
SOURCES = ("benchmarks/crossover.py", "benchmarks/gpu.py", "cuda/w4a16.cu",
           "python/ada_turbo/cuda.py", "python/ada_turbo/verify.py")


def benchmark(op, rows, dtype, rounds):
    cols = 4096
    torch.manual_seed(SEED)
    packed = torch.randint(0, 256, (rows, cols // 2), device="cuda", dtype=torch.uint8)
    scales = torch.randint(1, 16, (rows, cols // 128), device="cuda", dtype=torch.int8).to(dtype).div_(256)
    # Small integer multiples of 1/8 keep the dot products exact in FP32
    # before the final FP16/BF16 rounding, even with different reduction orders.
    embeddings = torch.randint(-16, 16, (rows, cols), device="cuda", dtype=torch.int8).to(dtype).div_(8)

    def scores(ids, vector=False):
        x = torch.index_select(embeddings, 0, ids)
        logits = x.new_empty((ids.numel(), rows))
        if vector:
            op(packed, scales, x[0], logits[0])
        else:
            op(packed, scales, x, logits)
        return logits

    # Generate an untimed reference by advancing all starting tokens together.
    steps = [torch.tensor(STARTS, device="cuda")]
    for _ in range(max(WIDTHS) + 1):
        steps.append(scores(steps[-1]).argmax(1))
    reference = torch.stack(steps, dim=1)
    candidates = reference[:, :-1].clone()
    stream = torch.cuda.current_stream()

    def serial_graph(count, vector):
        chains = reference.new_empty((len(STARTS), count + 1))
        chains[:, 0].copy_(reference[:, 0])

        def run():
            for chain in chains:
                for i in range(count):
                    # Each step consumes the actual preceding argmax on the GPU.
                    torch.argmax(scores(chain[i:i+1], vector), dim=1, out=chain[i+1:i+2])

        graph = capture(run, stream)
        return graph, chains

    def verification_graph(width):
        outputs = []

        def run():
            outputs.clear()
            for tokens in candidates[:, :width+1]:
                outputs.append(verify_greedy(tokens[1:], scores(tokens)))

        graph = capture(run, stream)
        return graph, outputs

    verification = {w: verification_graph(w) for w in WIDTHS}
    cases = []
    for accepted in range(max(WIDTHS) + 1):
        count = accepted + 1
        candidates.copy_(reference[:, :-1])
        if accepted < max(WIDTHS):
            candidates[:, count].add_(1).remainder_(rows)
        serial = {name: serial_graph(count, vector) for name, vector in (("gemv", True), ("matrix", False))}
        graphs = {key: graph for key, (graph, _) in serial.items()}
        active = {w: pair for w, pair in verification.items() if w >= accepted}
        graphs.update({f"verify_{w}": graph for w, (graph, _) in active.items()})
        timings = measure(graphs, len(STARTS), rounds)

        # Poison every output, then check a fresh replay of the timed graphs.
        expected = reference[:, 1:count+1]
        for key, (graph, chains) in serial.items():
            chains[:, 1:].fill_(-2)
            graph.replay()
            if not torch.equal(chains[:, 1:], expected):
                raise AssertionError(f"{key} diverged from greedy reference at length {count}")
        for width, (graph, outputs) in active.items():
            for ids, length in outputs:
                ids.fill_(-2)
                length.fill_(-2)
            graph.replay()
            for target, (ids, length) in zip(expected, outputs, strict=True):
                if length.item() != count or ids.tolist() != target.tolist() + [-1] * (width - accepted):
                    raise AssertionError(f"Incorrect verification at width {width}, accepted {accepted}")
        cases.append({"accepted": accepted, "samples_us": timings})

    return {"dtype": str(dtype), "rows": rows, "cols": cols, "packed_bytes": packed.nbytes + scales.nbytes,
            "reference_sha256": hashlib.sha256(json.dumps(reference.tolist()).encode()).hexdigest(),
            "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=60)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if not sys.platform.startswith("linux"):
        parser.error("Use Linux or WSL2 for the CUDA benchmark")
    import resource
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    dev = torch.cuda.get_device_properties(torch.cuda.current_device())
    report = {**device_info(dev), "rounds": args.rounds,
              "seed": SEED, "starts": STARTS, "widths": WIDTHS,
              "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in SOURCES},
              "runs": []}
    torch.cuda.reset_peak_memory_stats()
    with W4A16(ROOT / "cuda/w4a16.cu") as op, torch.cuda.stream(torch.cuda.Stream()):
        for dtype in (torch.float16, torch.bfloat16):
            for rows in (4096, 32768):
                report["runs"].append(benchmark(op, rows, dtype, args.rounds))
    report["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report["benchmark_wall_s"] = time.perf_counter() - wall_start
    report["benchmark_cpu_s"] = time.process_time() - cpu_start
    report["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
