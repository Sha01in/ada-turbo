"""Compare the same generated edit traces across native compilers, without a model."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

try:
    import resource
except ImportError:  # Native Windows Python has no getrusage.
    resource = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ada_turbo import renderings, write_ids, write_views  # noqa: E402


def traces():
    lines = [f'    {n}: ("region/{n % 71:02d}", "item-{n:05d}", {n * 11}),\n' for n in range(1400)]
    body = "products = {\n" + "".join(lines) + "}\n"
    patch = "".join(lines[590:830])
    changed = patch.replace('"item-00631"', '"item-00631-fixed"')
    # Build the expected output independently of the native search and rendering helpers.
    edit = json.dumps({"old": patch, "new": changed}, ensure_ascii=False)
    diff = "@@ -592,240 +592,240 @@\n" + "".join(
        ("-" + line + "+" + changed_line) if line != changed_line else " " + line
        for line, changed_line in zip(patch.splitlines(True), changed.splitlines(True))
    )
    fresh = "".join(f"def double_{i}(x):\n    return x * {i+2}\n\n" for i in range(360))
    return body, {"rewrite": changed, "json": edit, "diff": diff, "fresh": fresh}


def run(binary, inputs):
    start = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_CHILDREN) if resource else None
    proc = subprocess.run([binary, *inputs], text=True, capture_output=True, timeout=90)
    after = resource.getrusage(resource.RUSAGE_CHILDREN) if resource else None
    if proc.returncode:
        raise RuntimeError(f"{binary} failed ({proc.returncode}): {proc.stderr}")
    row = json.loads(proc.stdout)
    row["process_wall_ms"] = round((time.perf_counter() - start) * 1000, 3)
    row["process_cpu_ms"] = None
    if before and after:
        cpu_s = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
        row["process_cpu_ms"] = round(cpu_s * 1000, 3)
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binaries", type=Path, nargs="+")
    args = cli.parse_args()
    if len({b.name for b in args.binaries}) != len(args.binaries):
        cli.error("Binaries must have distinct filenames")
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    source, tasks = traces()
    report = {
        "system": platform.platform(), "encoding": "UTF-8 bytes as token IDs",
        "prompt_bytes": len(source.encode()), "draft_width": 16,
        "binaries": {b.name: hashlib.sha256(b.read_bytes()).hexdigest() for b in args.binaries},
        "runs": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        indexes = write_views(folder, source, str.encode)
        for task_index, (name, answer) in enumerate(tasks.items()):
            target = folder / "target.ids"
            write_ids(target, answer.encode())
            modes = ("raw", name, "all") if name in ("json", "diff") else ("raw", "all")
            for mode_index, mode in enumerate(modes):
                views = [indexes[key] for key in renderings(source, mode)]
                expected = None
                order = args.binaries if (task_index + mode_index) % 2 == 0 else reversed(args.binaries)
                for binary in order:
                    row = run(binary.resolve(), [target, *views])
                    facts = tuple(row[key] for key in ("tokens", "steps", "proposed", "accepted"))
                    if expected is not None and facts != expected:
                        raise RuntimeError(f"Compiler mismatch for {name} {mode}: {facts} vs {expected}")
                    expected = facts
                    # A fully accepted last draft can consume the final token
                    # without a bonus token from the verifier.
                    if (not 0 <= row["accepted"] <= row["proposed"] or
                            row["tokens"] != len(answer.encode()) or
                            row["steps"] + row["accepted"] - row["tokens"] not in (0, 1)):
                        raise RuntimeError("Invalid replay accounting")
                    report["runs"].append(dict(binary=binary.name, task=name, mode=mode, **row))
    report["benchmark_wall_s"] = time.perf_counter() - wall_start
    report["benchmark_cpu_s"] = report["max_child_rss_kib"] = None
    if resource:
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        report["benchmark_cpu_s"] = time.process_time() - cpu_start + usage.ru_utime + usage.ru_stime
        report["max_child_rss_kib"] = usage.ru_maxrss // 1024 if sys.platform == "darwin" else usage.ru_maxrss
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
