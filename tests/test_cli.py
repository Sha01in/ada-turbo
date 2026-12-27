"""Exercise the actual token-file boundary and the two native CLI modes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ada_turbo import renderings, write_ids, write_views  # noqa: E402


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.history = self.dir / "answer.ids"
        self.views = write_views(self.dir, 'x = "π"\r\ny = 12\n', str.encode)

    def call(self, *args):
        return subprocess.run([binary, *args], text=True, capture_output=True, timeout=10)

    def ask(self, history, *views):
        write_ids(self.history, history)
        proc = self.call("--predict", self.history, *views)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_formatting(self):
        rendered = renderings('🟠\n"\\\t')
        self.assertEqual(rendered["json"], '🟠\\n\\"\\\\\\t')
        self.assertEqual(rendered["delete"], '-🟠\n-"\\\t')
        self.assertEqual(renderings("")["add"], "")
        self.assertEqual(renderings("a\r\nb\n")["context"], " a\r\n b\n")

    def test_requested_views_only(self):
        self.assertEqual(list(renderings("s", "raw")), ["raw"])
        self.assertEqual(list(renderings("s", "json")), ["raw", "json"])
        self.assertEqual(list(renderings("s", "diff")), ["raw", "context", "delete", "add"])
        with self.assertRaises(ValueError):
            renderings("s", "typo")

    def test_predict_json(self):
        prefix = 'x = \\"π\\"\\r\\n'.encode()
        self.assertEqual(self.ask(prefix, self.views["raw"])["draft"], [])
        proposal = self.ask(prefix, *self.views.values())
        self.assertEqual(proposal["view"], 1)
        self.assertEqual(bytes(proposal["draft"]), b"y = 12\\n")

    def test_diff_line_boundary(self):
        result = self.ask('-x = "π"\r\n'.encode(), *self.views.values())
        self.assertEqual(bytes(result["draft"]), b"-y = 12\n")
        self.assertEqual(result["view"], 3)

    def test_replay(self):
        write_ids(self.history, b"abcdeXg")
        write_ids(self.views["raw"], b"abcdefg")
        proc = self.call(self.history, self.views["raw"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout)
        self.assertEqual([result[k] for k in ("accepted", "proposed", "steps")], [1, 3, 6])

    def test_malformed_input(self):
        self.history.write_bytes(b"\x01\x02")
        self.assertNotEqual(self.call(self.history, self.views["raw"]).returncode, 0)
        write_ids(self.history, [])
        self.assertNotEqual(self.call(self.history, self.dir / "missing").returncode, 0)

    def test_full_token_range(self):
        values = [0, 2**32 - 1, 2**24, 7]
        write_ids(self.views["raw"], [*values, 2**31 + 5])
        self.assertEqual(self.ask(values, self.views["raw"])["draft"], [2**31 + 5])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("binary", type=Path)
    binary = cli.parse_args().binary.resolve()
    unittest.main(argv=[sys.argv[0]])
