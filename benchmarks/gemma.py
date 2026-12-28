"""Compare greedy Gemma edits with llama.cpp and live speculative drafters."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import time

from llama_bench import BATCH_SIZE, NGRAM_OPTIONS, local_server, sha256_file, tasks, validate_paths

MTP_WIDTH = 3
SERVER_OPTIONS = ("--reasoning", "off", "--jinja", "--swa-full", "-lv", "4")


def edits():
    instructions = {
        "loop": "Fix the loop boundary. Include the last item. Return only the old and corrected loop header lines.",
        "item": ("Edit only the line beginning with four spaces followed by 83:. Change item-0083 to "
                 "item-0083-fixed and keep the region unchanged. Return only that old line and its replacement. "
                 "Do not include any other dictionary entries."),
        "rewrite": ('Change only the save route to "/v2/save". Return both the entire original function and '
                    'the entire modified function, including all lines and indentation.'),
    }
    output = ('Use a single JSON object with keys "old" and "new". Preserve indentation and punctuation. '
              'Omit trailing newlines. Output the JSON only, no prose or Markdown.')
    for name, source, _, expected in tasks():
        yield name, source + "\n\n" + instructions[name] + " " + output, expected


def tokenize(request, text):
    prompt = request("/apply-template", {
        "messages": [{"role": "user", "content": text}],
        "chat_template_kwargs": {"enable_thinking": False},
    })["prompt"]
    return request("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]


def complete(request, ids, *, slot=None):
    payload = {"prompt": ids, "return_tokens": True, "temperature": 0, "seed": 771, "n_predict": 300,
               "stream": False, "cache_prompt": False}
    if slot is not None:
        payload["id_slot"] = slot
    start = time.perf_counter()
    result = request("/completion", payload)
    return result, (time.perf_counter() - start) * 1000


def id_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def measure(request, mode, name, ids, expected, references):
    result, wall_ms = complete(request, ids)
    active = set(result["generation_settings"]["speculative.types"].split(",")) - {"none"}
    if active != set(mode.split(",")) - {"none"}:
        raise ValueError(f"{mode}/{name}: unexpected speculative configuration {active}")
    timings = result["timings"]
    tokens = result["tokens"]
    if (not tokens or len(tokens) != result["tokens_predicted"] or len(tokens) != timings["predicted_n"]
            or any(type(token) is not int or token < 0 for token in tokens)):
        raise ValueError(f"{mode}/{name}: missing or incomplete sampled token IDs")
    if timings["cache_n"] or timings["prompt_n"] != len(ids):
        raise ValueError(f"{mode}/{name}: expected a full, uncached prompt")
    drafted = timings.get("draft_n", 0)
    accepted = timings.get("draft_n_accepted", 0)
    if not 0 <= accepted <= drafted or (mode == "none" and drafted):
        raise ValueError(f"{mode}/{name}: inconsistent draft counts")
    try:
        match = json.loads(result["content"]) == expected
    except json.JSONDecodeError:
        match = False
    if mode == "none":
        references.setdefault(name, tokens)
    reference = references[name]
    row = {"task": name, "wall_ms": round(wall_ms, 3), "timings": timings, "match": match,
           "stop": result["stop_type"], "truncated": result["truncated"],
           "token_match": tokens == reference, "tokens_sha256": id_digest(tokens)}
    if not row["token_match"]:
        row["first_mismatch"] = next((i for i, (a, b) in enumerate(zip(reference, tokens)) if a != b),
                                     min(len(reference), len(tokens)))
    return row


def passed(row):
    return row["match"] and row["token_match"] and row["stop"] == "eos" and not row["truncated"]


def summarize(runs):
    summary = {}
    for name in dict.fromkeys(row["task"] for row in runs):
        rows = [row for row in runs if row["task"] == name]
        accepted = sum(row["timings"].get("draft_n_accepted", 0) for row in rows)
        drafted = sum(row["timings"].get("draft_n", 0) for row in rows)
        summary[name] = {
            "median_wall_ms": median(row["wall_ms"] for row in rows),
            "median_decode_tps": median(row["timings"]["predicted_per_second"] for row in rows),
            "accepted": accepted, "drafted": drafted,
            "acceptance": accepted / drafted if drafted else None,
        }
    return summary


def benchmark(args):
    def checkpoint(path):
        return {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}

    neural = ["-md", args.assistant, "--spec-draft-n-max", str(MTP_WIDTH)]
    prompt_copy = ["--spec-ada-n-max", str(args.ada_width)]
    modes = {"none": [], "ngram-simple": NGRAM_OPTIONS, "draft-mtp": neural, "ada-turbo": prompt_copy}
    if args.hybrid:
        modes["ada-turbo,draft-mtp"] = [*prompt_copy, *neural]
    here = Path(__file__).resolve().parent
    integration = here.parent / "integrations/llama.cpp"
    sources = (here / "gemma.py", here / "llama_bench.py", here.parent / "include/ada_turbo/prompt_index.hpp",
               integration / "ada-draft.hpp", integration / "register.patch", integration / "CMakeLists.txt")
    report = {"model": checkpoint(args.model), "assistant": checkpoint(args.assistant),
              "source_sha256": {p.name: sha256_file(p) for p in sources},
              "rounds": args.rounds, "ada_width": args.ada_width, "mtp_width": MTP_WIDTH,
              "ngram_options": NGRAM_OPTIONS,
              "context": 4096, "prompts": {}, "modes": {}}
    prompts = {}
    references = {}
    for mode, flags in modes.items():
        server = args.stock_server if mode == "none" and args.stock_server else args.server
        options = list(SERVER_OPTIONS)
        if mode != "none":
            options.extend(["--spec-type", mode, *flags])
        with local_server(server, args.model, options) as (request, load_s):
            entry = {"build": request("/props")["build_info"], "load_s": round(load_s, 3),
                     "warmup": [], "runs": []}
            report["modes"][mode] = entry
            if mode == "none":
                for name, text, expected in edits():
                    ids = tokenize(request, text)
                    prompts[name] = (ids, expected)
                    report["prompts"][name] = {"length": len(ids), "sha256": id_digest(ids)}
            names = list(prompts)
            for round_id in range(args.rounds + 1):
                rows = entry["runs"] if round_id else entry["warmup"]
                offset = round_id % len(names)
                for name in names[offset:] + names[:offset]:
                    row = measure(request, mode, name, *prompts[name], references)
                    rows.append(row)
                    print(f'{mode} {round_id}/{args.rounds} {name} '
                          f'{"ok" if passed(row) else "FAILED"} {row["wall_ms"]:.1f} ms', file=sys.stderr)
            entry["summary"] = summarize(entry["runs"])
            entry["verified"] = (all(passed(row) for row in entry["warmup"] + entry["runs"])
                                 and (mode == "none" or any(s["drafted"] for s in entry["summary"].values())))
    report["verified"] = all(entry["verified"] for entry in report["modes"].values())
    return report


def add_server_arguments(parser):
    parser.add_argument("--server", type=Path, required=True, help="Local llama-server built with Ada Turbo")
    parser.add_argument("--model", type=Path, required=True, help="Local Gemma 4 E4B IT GGUF")
    parser.add_argument("--assistant", type=Path, required=True, help="Matching local Gemma MTP assistant GGUF")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_server_arguments(parser)
    parser.add_argument("--stock-server", type=Path, help="Optional unmodified binary for the no-draft baseline")
    parser.add_argument("--ada-width", type=int, default=16)
    parser.add_argument("--hybrid", action="store_true", help="Also try Ada Turbo with MTP fallback on a miss")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path, help="Save JSON here instead of stdout")
    args = parser.parse_args(argv)
    if not 1 <= args.ada_width < BATCH_SIZE:
        parser.error(f"--ada-width must be between 1 and {BATCH_SIZE - 1} to fit the benchmark batch")
    validate_paths(parser, args, checkpoints=("model", "assistant"), programs=("server", "stock_server"))
    if args.model.samefile(args.assistant):
        parser.error("--assistant must differ from --model")
    return args


def main():
    args = parse_args()
    report = benchmark(args)
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)
    if not report["verified"]:
        raise SystemExit("Check JSON correctness, stop reason, token equality and draft activity in the report")


if __name__ == "__main__":
    main()
