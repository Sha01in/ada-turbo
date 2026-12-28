"""Live Gemma 4 E4B regressions for fixed-context and multi-slot draft limits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import gemma  # noqa: E402
from llama_bench import local_server  # noqa: E402


class GemmaLimits(unittest.TestCase):
    args = None

    @classmethod
    def server(cls, *, ada=0, mtp=0, context=None, **kwargs):
        flags = list(gemma.SERVER_OPTIONS)
        if context is not None:
            flags.extend(["--kv-unified-per-slot", str(context)])
        if ada:
            mode = "ada-turbo,draft-mtp" if mtp else "ada-turbo"
            flags.extend(["--spec-type", mode, "--spec-ada-n-max", str(ada)])
        if mtp:
            flags.extend(["-md", cls.args.assistant, "--spec-draft-n-max", str(mtp)])
        return local_server(cls.args.server, cls.args.model, flags, **kwargs)

    @classmethod
    def setUpClass(cls):
        if cls.args is None:
            raise unittest.SkipTest("Run test_gemma_limits.py with a local server and both Gemma GGUFs")
        cls.references = {}
        with cls.server() as (request, _):
            for name, text, _ in gemma.edits():
                if name in ("loop", "rewrite"):
                    prompt = gemma.tokenize(request, text)
                    result, _ = gemma.complete(request, prompt)
                    if result["stop_type"] != "eos" or result["truncated"]:
                        raise ValueError(f"{name}: incomplete greedy reference")
                    cls.references[name] = prompt, result["tokens"]

    def test_fixed_context_emits_the_entire_verified_prefix(self):
        # The cap falls inside an accepted block on the loop edit.
        prompt, expected = self.references["loop"]
        limit = 12
        self.assertGreater(len(expected), limit)
        for mtp in (0, gemma.MTP_WIDTH):
            with self.subTest(mtp=mtp), self.server(ada=16, mtp=mtp, context=len(prompt) + limit) as (request, _):
                result, _ = gemma.complete(request, prompt)
                self.assertEqual(result["stop_type"], "limit")
                self.assertTrue(result["truncated"])
                self.assertGreater(result["timings"].get("draft_n_accepted", 0), 0)
                self.assertEqual(result["tokens"], expected[:limit])

    def test_batch_must_hold_the_widest_drafter_in_both_slots(self):
        for ada, mtp in ((16, 0), (8, 16)):
            with self.subTest(ada=ada, mtp=mtp), tempfile.TemporaryFile() as log:
                with self.assertRaisesRegex(RuntimeError, "exited during startup"):
                    with self.server(ada=ada, mtp=mtp, slots=2, batch=33, log=log):
                        self.fail("undersized batch was accepted")
                log.seek(0)
                self.assertIn(b"ada-turbo needs a batch of at least 34 tokens for 2 slots, got 33", log.read())

    def test_exact_batch_capacity(self):
        prompt, expected = self.references["rewrite"]
        with self.server(ada=16, mtp=gemma.MTP_WIDTH, slots=2, batch=34) as (request, _):
            with ThreadPoolExecutor(max_workers=2) as workers:
                futures = [workers.submit(gemma.complete, request, prompt, slot=i) for i in range(2)]
                for slot, future in enumerate(futures):
                    result, _ = future.result()
                    self.assertEqual(result["id_slot"], slot)
                    self.assertEqual(result["stop_type"], "eos")
                    self.assertGreater(result["timings"].get("draft_n_accepted", 0), 0)
                    self.assertEqual(result["tokens"], expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    gemma.add_server_arguments(parser)
    GemmaLimits.args = parser.parse_args()
    unittest.main(argv=[sys.argv[0]], verbosity=2)
