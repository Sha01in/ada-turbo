"""Offline llama.cpp coding checks with optional native replay on visible answer tokens."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from llama_bench import NGRAM_OPTIONS, local_server, sha256_file, tasks, validate_paths

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ada_turbo import write_ids, write_views  # noqa: E402


def offline_replay(binary, request, source, content):
    """Retokenizing visible text can differ from the sampled token sequence."""
    def encode(text):
        return request("/tokenize", {"content": text, "add_special": False, "parse_special": False})["tokens"]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        views = write_views(root, source, encode, "json")
        answer = root / "answer.ids"
        write_ids(answer, encode(content))
        return {
            mode: json.loads(subprocess.check_output([binary, answer, *inputs], timeout=30))
            for mode, inputs in [("raw", [views["raw"]]), ("raw_json", list(views.values()))]
        }


def run_task(request, binary, name, source, instruction, expected):
    payload = {"model": "local-test", "messages": [{"role": "user", "content": instruction + source}],
               "temperature": 0, "seed": 771, "max_tokens": 1024, "cache_prompt": False, "stream": False}
    start = time.perf_counter()
    result = request("/v1/chat/completions", payload)
    elapsed = time.perf_counter() - start
    choice = result["choices"][0]
    content = choice["message"].get("content") or ""
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = None
    row = {"task": name, "match": parsed == expected, "finish": choice["finish_reason"],
           "wall_s": round(elapsed, 4), "timings": result["timings"], "usage": result["usage"],
           "visible_sha256": hashlib.sha256(content.encode()).hexdigest()}
    if binary and source and content:
        row["replay"] = offline_replay(binary, request, source, content)
    print(f'{name}: match={row["match"]}, finish={row["finish"]}, {elapsed:.2f} s', file=sys.stderr)
    return row


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path, help="Local llama-server executable")
    parser.add_argument("--model", required=True, type=Path, help="Path to an existing local GGUF file")
    parser.add_argument("--replay", type=Path, help="Optional native ada-ftlc or ada-gcc executable")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--ngram", action="store_true", help="Enable llama.cpp's own ngram-simple proposer")
    parser.add_argument("--output", type=Path, help="Write JSON to this file instead of stdout")
    args = parser.parse_args(argv)
    validate_paths(parser, args, checkpoints=("model",), programs=("server", "replay"))
    return args


def main():
    args = parse_args()
    report = {"model": args.model.name, "sha256": sha256_file(args.model), "bytes": args.model.stat().st_size,
              "harness_sha256": sha256_file(Path(__file__)),
              "shared_sha256": sha256_file(Path(__file__).with_name("llama_bench.py")),
              "context": 4096, "reasoning_effort": "minimal", "ngram_simple": args.ngram,
              "replay_executable": args.replay.name if args.replay else None, "runs": []}
    options = ["--reasoning-effort", "minimal", "--reasoning-format", "deepseek"]
    if args.ngram:
        options.extend(["--spec-type", "ngram-simple", *NGRAM_OPTIONS])
    with local_server(args.server, args.model, options) as (request, load_s):
        report["load_s"] = round(load_s, 4)
        report["build"] = request("/props").get("build_info")
        control = 'Return exactly one JSON object without markdown or prose. Use the key "sum" with the integer value of 19 + 23.'
        report["warmup"] = run_task(request, None, "control", "", control, {"sum": 42})
        for _ in range(args.rounds):
            for task in tasks():
                report["runs"].append(run_task(request, args.replay, *task))
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)
    if not all(row["match"] and row["finish"] == "stop" for row in [report["warmup"], *report["runs"]]):
        raise SystemExit("One or more answers failed the exact JSON or natural stop check")


if __name__ == "__main__":
    main()
