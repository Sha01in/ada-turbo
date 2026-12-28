"""Generated edit tasks and the private llama.cpp process shared by the model benchmarks."""
from contextlib import contextmanager
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.request

NGRAM_OPTIONS = ("--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", "16")
CONTEXT_SIZE = 4096
BATCH_SIZE = 512
UBATCH_SIZE = 256


def validate_paths(parser, args, *, checkpoints, programs):
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    for option in (*checkpoints, *programs):
        path = getattr(args, option)
        if path is None:
            continue
        flag = "--" + option.replace("_", "-")
        if not path.is_file():
            parser.error(f"{flag} must point to an existing file: {path}")
        if option in checkpoints and path.suffix.lower() != ".gguf":
            parser.error(f"{flag} must be a GGUF file")
        # A cached GGUF may be a named symlink to a blob with no extension.
        setattr(args, option, path.absolute())
    if args.output:
        if args.output.suffix.lower() != ".json" or args.output.is_dir():
            parser.error("--output must be a .json file")


def write_report(report, path):
    output = json.dumps(report, indent=2) + "\n"
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
def local_server(server, model, options, *, slots=1, batch=BATCH_SIZE, log=None):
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

    cmd = [server, "-m", model, "--offline", "--no-mmproj", "--no-ui", "--host", "127.0.0.1",
           "--port", port, "-np", str(slots), "-ngl", "99", "-c", str(CONTEXT_SIZE * slots),
           "-b", str(batch), "-ub", str(min(batch, UBATCH_SIZE)), "-fa", "on",
           "--fit", "off", "--cache-ram", "0", "--load-mode", "none", "--no-context-shift",
           "--alias", "local-test", *options]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("LLAMA_ARG_") and k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env["LLAMA_API_KEY"] = key
    start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log if log is not None else sys.stderr,
                            stderr=log, env=env,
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
