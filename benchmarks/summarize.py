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


def timing_medians(cases, rounds):
    """Return one median per implementation per process, in report order."""
    names = cases[0]["samples_us"].keys()
    if any(case["samples_us"].keys() != names for case in cases[1:]):
        raise ValueError("Cannot combine runs with different implementations")
    times = {}
    for name in names:
        values = []
        for case in cases:
            samples = case["samples_us"][name]
            if len(samples) != rounds or not all(0 < x < math.inf for x in samples):
                raise ValueError(f"Invalid timing samples for {name}")
            values.append(median(samples))
        times[name] = values
    return times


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
            times = timing_medians(cases, reports[0]["rounds"])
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


def crossover_summary(reports):
    """Find the first prefix that wins in every process from there through full acceptance."""
    info = common(reports, "device sm_count compute_capability l2_bytes torch cuda rounds "
                           "seed starts widths source_sha256")
    widths = info["widths"]
    if not widths or any(type(w) is not int or w < 1 for w in widths) or widths != sorted(set(widths)):
        raise ValueError("Expected distinct positive draft widths in ascending order")
    if not reports[0]["runs"]:
        raise ValueError("Expected at least one output head")
    fields = "benchmark_wall_s benchmark_cpu_s max_rss_kib peak_torch_allocated_bytes"
    info["processes"] = [select(r, fields) for r in reports]
    info["shapes"] = []
    for group in zip(*(report["runs"] for report in reports), strict=True):
        shape = common(group, "dtype rows cols packed_bytes reference_sha256")
        by_process = [{} for _ in group]
        ratios = {w: [] for w in widths}
        for accepted, *cases in zip(range(widths[-1] + 1), *(r["cases"] for r in group), strict=True):
            if common(cases, "accepted")["accepted"] != accepted:
                raise ValueError("Expected every accepted prefix in order")
            active = [w for w in widths if w >= accepted]
            times = timing_medians(cases, info["rounds"])
            if times.keys() != {"gemv", "matrix", *(f"verify_{w}" for w in active)}:
                raise ValueError(f"Missing or unexpected implementation at prefix {accepted}")
            for key, medians in times.items():
                for process, us in zip(by_process, medians, strict=True):
                    process.setdefault(key, []).append(round(us, 5))
            serial = [min(a, b) for a, b in zip(times["gemv"], times["matrix"], strict=True)]
            for w in active:
                ratios[w].append([s / v for s, v in zip(serial, times[f"verify_{w}"], strict=True)])

        shape["median_us_by_process"] = by_process
        shape["drafts"] = []
        for width, paired in ratios.items():
            # Ignore isolated wins followed by a loss. Ties are not wins.
            last_loss = max((i for i, row in enumerate(paired) if min(row) <= 1), default=-1)
            shape["drafts"].append({
                "width": width, "first_consistent_win": last_loss + 1 if last_loss < width else None,
                "median_serial_over_verify": [round(median(row), 6) for row in paired],
                "min_serial_over_verify": [round(min(row), 6) for row in paired],
                "max_serial_over_verify": [round(max(row), 6) for row in paired],
            })
        info["shapes"].append(shape)
    return info


def inkling_summary(reports):
    """Keep paired edits comparable and preserve different generation lengths."""
    fields = "model sha256 bytes build context reasoning_effort replay_executable"
    for digest in ("harness_sha256", "shared_sha256"):
        if any(digest in r for r in reports):
            fields += " " + digest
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
    summaries = {"gpu": gpu_summary, "crossover": crossover_summary, "inkling": inkling_summary}
    cli.add_argument("kind", choices=summaries)
    cli.add_argument("reports", nargs="+", type=Path)
    args = cli.parse_args()
    if len({p.resolve() for p in args.reports}) != len(args.reports):
        cli.error("Provide separate report files")
    try:
        reports = [json.loads(p.read_text(encoding="utf-8-sig")) for p in args.reports]
        summary = summaries[args.kind](reports)
        print(json.dumps(summary, indent=2, allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        cli.error(f"Cannot summarize {args.kind} reports: {exc}")


if __name__ == "__main__":
    main()
