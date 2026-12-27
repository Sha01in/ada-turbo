"""Compare a raw prompt with its JSON rendering using the native proposer."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ada_turbo import write_ids, write_views  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="Path to the compiled replay tool")
    binary = parser.parse_args().binary.resolve()
    if not binary.is_file():
        parser.error("Build the CPU tool first and pass the executable path")

    # For this example only, each UTF-8 byte is one ID. The answer has
    # already copied the first line inside a JSON string.
    source = 'print("hello")\nnext_line()\n'
    prefix = b'print(\\"hello\\")\\n'
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        views = write_views(root, source, str.encode, "json")
        history = root / "prefix.ids"
        write_ids(history, prefix)
        for label, inputs in [("Raw", [views["raw"]]), ("Raw + JSON", list(views.values()))]:
            output = subprocess.check_output([binary, "--predict", history, *inputs], timeout=10)
            proposal = json.loads(output)
            text = bytes(proposal["draft"]).decode()
            print(f'{label:12} {proposal["matched"]:2} matched IDs   {text!r}')


if __name__ == "__main__":
    main()
