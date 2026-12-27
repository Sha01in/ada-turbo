"""Offline llama.cpp coding checks with optional native replay on visible answer tokens."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ada_turbo import write_ids, write_views  # noqa: E402


def tasks():
    loop = ("def total(items):\n    result = 0\n    for i in range(len(items) - 1):\n"
            "        result += items[i]\n    return result\n")
    loop_prompt = ('You are editing a Python function. Return only a JSON object with two keys, "old" and "new". '
                   'Each value is the complete original or corrected line including its four leading spaces, '
                   'with no trailing newline. Fix the off-by-one bug so the last item is included. '
                   'Change only the loop header.\n\n')
    yield "loop", loop, loop_prompt, {"old": loop.splitlines()[2], "new": "    for i in range(len(items)):"}

    items = "items = {\n" + "".join(
        f'    {i}: ("region-{i%11:02}", "item-{i:04}"),\n' for i in range(1, 105)
    ) + "}\n"
    item_prompt = ('In the following Python dictionary, rename the item with key 83 to "item-0083-fixed". '
                   'Do not change the region. Return only a JSON object with keys "old" and "new" whose values '
                   'are the entire old and new lines including indentation and trailing comma, without newline. '
                   'No markdown.\n')
    old = items.splitlines()[83]
    yield "item", items, item_prompt, {"old": old, "new": old.replace("item-0083", "item-0083-fixed")}

    block = ('def route(kind):\n'
             '    paths = {\n'
             '        "open": "/v1/open",\n'
             '        "save": "/v1/save",\n'
             '        "close": "/v1/close",\n'
             '    }\n'
             '    return paths.get(kind, "/v1/home")')
    block_prompt = ('Change only the save route to "/v2/save". Return exactly one JSON object with two keys, '
                    '"old" and "new". Each value must be the entire Python function including all lines and '
                    'indentation, without a trailing newline. No markdown.\n\n')
    yield "rewrite", block, block_prompt, {"old": block, "new": block.replace("/v1/save", "/v2/save")}


@contextmanager
def local_server(args):
    """One private, text-only local server. Always stop the process we launched."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    key = secrets.token_hex(24)
    base = "http://127.0.0.1:" + port
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, payload=None, timeout=240):
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
        with http.open(urllib.request.Request(base + path, data, headers), timeout=timeout) as response:
            return json.load(response)

    cmd = [args.server, "-m", args.model, "--offline", "--no-mmproj", "--no-ui", "--host", "127.0.0.1",
           "--port", port, "-np", "1", "-ngl", "99", "-c", "4096", "-b", "512", "-ub", "256", "-fa", "on",
           "--fit", "off", "--cache-ram", "0", "--load-mode", "none", "--reasoning-effort", "minimal",
           "--reasoning-format", "deepseek", "--no-context-shift", "--alias", "local-test"]
    if args.ngram:
        cmd += ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4",
                "--spec-ngram-simple-size-m", "16"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    env["LLAMA_API_KEY"] = key
    start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=sys.stderr, env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        while proc.poll() is None:
            if time.perf_counter() - start > 240:
                raise TimeoutError("Timed out waiting for llama-server")
            try:
                if request("/health", timeout=2).get("status") == "ok":
                    break
            except OSError:
                time.sleep(0.25)
        else:
            raise RuntimeError(f"llama-server exited during startup with code {proc.returncode}")
        yield request, time.perf_counter() - start
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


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
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    for option in ("model", "server", "replay"):
        path = getattr(args, option)
        if path is not None:
            if not path.is_file():
                parser.error(f"--{option} must point to an existing file: {path}")
            # A cached GGUF may be a named symlink to a blob with no extension.
            # Keep the caller's filename for llama.cpp and the benchmark report.
            setattr(args, option, path.absolute())
    if args.model.suffix.lower() != ".gguf":
        parser.error("--model must be a GGUF file")
    if args.output:
        if args.output.suffix.lower() != ".json":
            parser.error("--output must end in .json")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    return args


def main():
    args = parse_args()
    digest = hashlib.sha256()
    with args.model.open("rb") as model:
        for chunk in iter(lambda: model.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    report = {"model": args.model.name, "sha256": digest.hexdigest(), "bytes": args.model.stat().st_size,
              "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "context": 4096, "reasoning_effort": "minimal", "ngram_simple": args.ngram,
              "replay_executable": args.replay.name if args.replay else None, "runs": []}
    with local_server(args) as (request, load_s):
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
