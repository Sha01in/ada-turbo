"""Combine independent benchmark reports. No CUDA or model dependencies."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def select(record, fields):
    return {key: record[key] for key in fields.split()}


def common(records, fields):
    shared = select(records[0], fields)
    for record in records[1:]:
        for key, value in shared.items():
            if record[key] != value:
                raise ValueError(f"Cannot combine runs with different {key}")
    return shared


def gpu_summary(reports):
    """Reproduce the vector or matrix measurements in the published reports."""
    info = common(reports, "device sm_count compute_capability l2_bytes torch cuda rounds kernel_sha256")
    if not reports[0]["runs"]:
        raise ValueError("Expected at least one projection")
    matrix = "positions" in reports[0]["runs"][0]
    process_fields = "benchmark_wall_s benchmark_cpu_s max_rss_kib peak_torch_allocated_bytes module_init_ms"
    if matrix:
        info["processes"] = [select(r, process_fields) for r in reports]
        info["worst_relative_l2_error"] = {}
        info["shapes"] = []
    else:
        info["rounds_per_run"] = info.pop("rounds")
        for key in process_fields.split():
            info[key.removeprefix("benchmark_")] = [r[key] for r in reports]
        info["cases"] = []

    for group in zip(*(report["runs"] for report in reports), strict=True):
        if any(("positions" in run) != matrix for run in group):
            raise ValueError("Do not mix vector and matrix measurements")
        shape = common(group, "dtype rows cols positions" if matrix else "dtype rows cols")
        errors = {name: max(run["max_relative_l2_error"][name] for run in group)
                  for name in group[0]["max_relative_l2_error"]}
        for mode in (("rotating",) if matrix else ("reused", "rotating")):
            cases = [run["cases"][mode] for run in group]
            count = common(cases, "distinct_matrices")["distinct_matrices"]
            times = {}
            names = cases[0]["samples_us"].keys()
            if any(case["samples_us"].keys() != names for case in cases[1:]):
                raise ValueError("Cannot combine runs with different implementations")
            for name in names:
                values = []
                for case in cases:
                    samples = case["samples_us"][name]
                    if len(samples) != reports[0]["rounds"] or not all(0 < x < math.inf for x in samples):
                        raise ValueError(f"Invalid timing samples for {name}")
                    values.append(median(samples))
                times[name] = values
            if not matrix:
                launches = common(cases, "launches_per_graph")["launches_per_graph"]
                info["cases"].append({
                    **shape, "mode": mode, "distinct": count, "launches_per_graph": launches,
                    "median_us_by_process": {k: [round(x, 5) for x in v] for k, v in times.items()},
                    "max_relative_l2_error": errors,
                })
                continue
            if common(cases, "matrices_per_graph")["matrices_per_graph"] != count:
                raise ValueError("Rotating graphs must use distinct matrices")
            worst = info["worst_relative_l2_error"]
            dtype = shape["dtype"]
            worst[dtype] = max(worst.get(dtype, 0), errors["packed"])
            entry = {**shape, "matrices": count}
            for key, values in times.items():
                entry[key + "_us"] = [round(x, 5) for x in values]
            if "aten_int4" in times:
                # Pair within each process before rounding or combining processes.
                ratios = [a / b for a, b in zip(times["aten_int4"], times["packed"], strict=True)]
                entry["median_paired_aten_over_packed"] = round(median(ratios), 6)
            info["shapes"].append(entry)
    return info


def inkling_summary(reports):
    """Keep paired edits comparable and preserve different generation lengths."""
    fields = "model sha256 bytes build context reasoning_effort replay_executable"
    if any("harness_sha256" in r for r in reports):
        fields += " harness_sha256"
    info = common(reports, fields)
    info.update(modes={}, tasks={})
    task_order = [row["task"] for row in reports[0]["runs"]]
    if not task_order:
        raise ValueError("Expected at least one completed edit")
    for report in reports:
        mode = "ngram" if report["ngram_simple"] else "stock"
        if mode in info["modes"]:
            raise ValueError(f"Duplicate Inkling mode: {mode}")
        if task_order != [row["task"] for row in report["runs"]]:
            raise ValueError("Expected the same edits in the same order")
        rows = [report["warmup"], *report["runs"]]
        if not all(r["match"] and r["finish"] == "stop" and r["timings"]["cache_n"] == 0 for r in rows):
            raise ValueError("Only combine correct, naturally stopped, uncached requests")
        info["modes"][mode] = {"server_start_s": report["load_s"], "warmup_passed": True,
                               "coding_checks_passed": len(rows) - 1, "natural_stops_including_warmup": len(rows)}
        for task in dict.fromkeys(task_order):
            runs = [r for r in report["runs"] if r["task"] == task]
            for row in runs:
                shared = {"visible_sha256": row["visible_sha256"], "prompt_tokens": row["usage"]["prompt_tokens"]}
                if report["replay_executable"]:
                    shared["visible_replay"] = {k: select(v, "tokens steps accepted proposed")
                                                for k, v in row["replay"].items()}
                target = info["tasks"].setdefault(task, dict(shared))
                if any(target[key] != value for key, value in shared.items()):
                    raise ValueError(f"Visible answer, prompt or replay changed for {task}")
            timings = [r["timings"] for r in runs]
            counts = "predicted_n" + (" draft_n draft_n_accepted" if mode == "ngram" else "")
            target[mode] = {**common(timings, counts), "wall_s": [r["wall_s"] for r in runs],
                            "decode_tokens_per_second": [round(t["predicted_per_second"], 4) for t in timings],
                            "prompt_ms": [t["prompt_ms"] for t in timings]}
    return info


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("gpu", "inkling"))
    cli.add_argument("reports", nargs="+", type=Path)
    args = cli.parse_args()
    if len({p.resolve() for p in args.reports}) != len(args.reports):
        cli.error("Provide separate report files")
    try:
        reports = [json.loads(p.read_text(encoding="utf-8-sig")) for p in args.reports]
        summary = gpu_summary(reports) if args.kind == "gpu" else inkling_summary(reports)
        print(json.dumps(summary, indent=2, allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        cli.error(f"Cannot summarize {args.kind} reports: {exc}")


if __name__ == "__main__":
    main()
