"""Build independent, tokenizer-specific prompt views for the native index."""
from array import array
from collections.abc import Callable, Iterable
from io import StringIO
import json
from pathlib import Path
import sys


def renderings(source: str, mode: str = "all") -> dict[str, str]:
    """Always keep raw text. Build additional views only for the requested format."""
    if mode not in {"raw", "json", "diff", "all"}:
        raise ValueError(f"Unknown prompt view mode {mode!r}")
    views = {"raw": source}
    if mode in {"json", "all"}:
        views["json"] = json.dumps(source, ensure_ascii=False)[1:-1]
    if mode in {"diff", "all"}:
        # Unified diffs split at LF. Preserve CRs, form feeds and U+2028 as data.
        lines = StringIO(source, newline="\n").readlines()
        for name, prefix in (("context", " "), ("delete", "-"), ("add", "+")):
            views[name] = "".join(prefix + line for line in lines)
    return views


def write_ids(path: Path, tokens: Iterable[int]) -> None:
    """Store uint32 IDs in the native tool's little-endian interchange format."""
    # Treat a bytes encoder's output as one ID per byte, never packed uint32s.
    ids = array("I", iter(tokens))
    if ids.itemsize != 4:
        raise RuntimeError("Expected a 32-bit unsigned int")
    if sys.byteorder == "big":
        ids.byteswap()
    path.write_bytes(ids.tobytes())


def write_views(directory: Path, source: str, encode: Callable[[str], Iterable[int]],
                mode: str = "all") -> dict[str, Path]:
    """Supply an encoder without special tokens. Views never share token boundaries."""
    directory.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, text in renderings(source, mode).items():
        path = directory / (name + ".ids")
        write_ids(path, encode(text))
        result[name] = path
    return result
