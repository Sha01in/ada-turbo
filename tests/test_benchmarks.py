"""Exercise the offline benchmark contract without a checkpoint or a GPU."""
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import inkling  # noqa: E402
from summarize import crossover_summary, gpu_summary, inkling_summary  # noqa: E402


class InklingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.model = Path(temp.name) / "local model.gguf"
        self.model.touch()
        self.argv = ["--server", sys.executable, "--model", str(self.model)]

    def test_explicit_model_and_invalid_inputs(self):
        args = inkling.parse_args(self.argv)
        self.assertEqual(args.model, self.model.absolute())
        self.assertFalse(args.ngram)
        self.assertIsNone(args.replay)
        for extra in (["--rounds", "0"], ["--output", str(self.model)],
                      ["--model", sys.executable], ["--replay", str(self.model.parent)]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                inkling.parse_args(self.argv + extra)
        self.model.unlink()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            inkling.parse_args(self.argv)

    def test_named_gguf_link_to_cache_blob(self):
        blob = self.model.with_name("extensionless-blob")
        self.model.rename(blob)
        try:
            self.model.symlink_to(blob.name)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                self.skipTest("Creating symlinks requires Windows developer mode or a privilege")
            raise
        args = inkling.parse_args(self.argv)
        self.assertEqual(args.model.name, self.model.name)
        self.assertTrue(args.model.samefile(blob))

    def test_private_server_cleanup_after_failed_request(self):
        args = inkling.parse_args(self.argv + ["--ngram"])
        cache = str(self.model.parent / "cache")
        with (patch.dict(os.environ, LLAMA_CACHE=cache, LLAMA_ARG_HOST="0.0.0.0"),
              patch.object(inkling.subprocess, "Popen") as launch,
              patch.object(inkling.urllib.request, "build_opener") as opener):
            server = launch.return_value
            server.poll.return_value = None
            http = opener.return_value
            http.open.side_effect = [io.BytesIO(b'{"status":"ok"}'), TimeoutError("inference")]
            with self.assertRaisesRegex(TimeoutError, "inference"):
                with inkling.local_server(args) as (request, _):
                    request("/v1/chat/completions", {})
            server.terminate.assert_called_once()
            server.wait.assert_called_once()
            cmd = launch.call_args.args[0]
            env = launch.call_args.kwargs["env"]
            self.assertIn("--offline", cmd)
            self.assertIn("--no-ui", cmd)
            self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
            self.assertEqual(cmd[cmd.index("-m") + 1], args.model)
            self.assertEqual(cmd[cmd.index("--spec-type") + 1], "ngram-simple")
            self.assertNotIn("LLAMA_ARG_HOST", env)
            self.assertEqual(env["LLAMA_CACHE"], cache)
            self.assertTrue(env["LLAMA_API_KEY"])
            self.assertNotIn(env["LLAMA_API_KEY"], cmd)
            for call in http.open.call_args_list:
                req = call.args[0]
                self.assertEqual(req.host, "127.0.0.1:" + cmd[cmd.index("--port") + 1])
                self.assertEqual(req.get_header("Authorization"), "Bearer " + env["LLAMA_API_KEY"])

    def test_task_results_exclude_response_text(self):
        for task in inkling.tasks():
            name, source, instruction, expected = task
            for answer, match in [(json.dumps(expected), True), ("{}", False), ("malformed", False)]:
                def request(path, payload):
                    self.assertEqual(path, "/v1/chat/completions")
                    self.assertEqual(payload["messages"][0]["content"], instruction + source)
                    self.assertFalse(payload["cache_prompt"])
                    msg = {"content": answer, "reasoning_content": "internal-test-string"}
                    return {"choices": [{"finish_reason": "stop", "message": msg}], "timings": {}, "usage": {}}

                with self.subTest(task=name, answer=answer), redirect_stderr(io.StringIO()):
                    result = inkling.run_task(request, None, *task)
                    self.assertEqual(result["match"], match)
                    self.assertNotIn("internal-test-string", json.dumps(result))
                    self.assertNotIn("content", result)
                    self.assertNotIn("replay", result)


class SummaryTests(unittest.TestCase):
    @staticmethod
    def projection(packed, aten):
        case = {"distinct_matrices": 8, "matrices_per_graph": 8,
                "samples_us": {"packed": [packed], "aten_int4": [aten]}}
        shape = {"dtype": "torch.bfloat16", "rows": 4096, "cols": 4096, "positions": 17,
                 "max_relative_l2_error": {"packed": 0.001}, "cases": {"rotating": case}}
        return {"device": "test", "sm_count": 60, "compute_capability": [8, 9], "l2_bytes": 100,
                "torch": "test", "cuda": "test", "rounds": 1, "kernel_sha256": "test",
                "benchmark_wall_s": 1, "benchmark_cpu_s": 1, "max_rss_kib": 1,
                "peak_torch_allocated_bytes": 1, "module_init_ms": 1, "runs": [shape]}

    def test_ratios_pair_within_each_process(self):
        runs = [self.projection(1, 5), self.projection(2, 2), self.projection(4, 8)]
        entry = gpu_summary(runs)["shapes"][0]
        self.assertEqual(entry["packed_us"], [1, 2, 4])
        self.assertEqual(entry["median_paired_aten_over_packed"], 2)
        runs[-1]["kernel_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "kernel_sha256"):
            gpu_summary(runs)

    def test_mismatched_shape_and_incomplete_samples(self):
        first, second = self.projection(1, 2), self.projection(2, 3)
        second["runs"][0]["positions"] = 16
        with self.assertRaisesRegex(ValueError, "positions"):
            gpu_summary([first, second])
        first["rounds"] = 2
        with self.assertRaisesRegex(ValueError, "samples"):
            gpu_summary([first])

    @staticmethod
    def crossover(gemv, matrix, verify):
        report = SummaryTests.projection(1, 1)
        cases = []
        for i, us in enumerate(verify):
            samples = {"gemv": [gemv], "matrix": [matrix], "verify_3": [us]}
            if i <= 1:
                samples["verify_1"] = [gemv]
            cases.append({"accepted": i, "samples_us": samples})
        head = {"dtype": "torch.float16", "rows": 4096, "cols": 4096, "packed_bytes": 8650752,
                "reference_sha256": "a", "cases": cases}
        return dict(report, seed=771, starts=[0, 1], widths=[1, 3], source_sha256={"kernel": "a"}, runs=[head])

    def test_crossover_pairs_faster_serial_path_and_requires_sustained_wins(self):
        # The faster serial path changes across processes. A win at zero
        # followed by a tie at one in just one process moves the cutoff to two.
        reports = [self.crossover(2, 9, [1, 2, 1, 1]), self.crossover(9, 4, [1, 2, 2, 2]),
                   self.crossover(8, 9, [1, 2, 1, 2])]
        shape = crossover_summary(reports)["shapes"][0]
        short, long = shape["drafts"]
        self.assertIsNone(short["first_consistent_win"])
        self.assertEqual(long["first_consistent_win"], 2)
        self.assertEqual(long["median_serial_over_verify"], [4, 2, 2, 2])
        self.assertEqual(long["min_serial_over_verify"], [2, 1, 2, 2])
        self.assertEqual(long["max_serial_over_verify"], [8, 4, 8, 4])
        self.assertEqual(shape["median_us_by_process"][1]["verify_1"], [9, 9])
        self.assertEqual(crossover_summary(reports[1:])["shapes"][0]["drafts"][1]["first_consistent_win"], 0)

    def test_crossover_rejects_invalid_sweeps(self):
        report = self.crossover(1, 2, [1, 2, 3, 4])
        for field, value in (("source_sha256", {}), ("seed", 1), ("widths", [3]), ("starts", [1])):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                crossover_summary([report, dict(report, **{field: value})])
        changed = dict(report["runs"][0], reference_sha256="b")
        with self.assertRaisesRegex(ValueError, "reference_sha256"):
            crossover_summary([report, dict(report, runs=[changed])])
        cases = report["runs"][0]["cases"]
        cases[0]["samples_us"]["gemv"] = [float("nan")]
        with self.assertRaisesRegex(ValueError, "samples"):
            crossover_summary([report])
        cases[0]["samples_us"]["gemv"] = [1]
        cases[1]["accepted"] = 2
        with self.assertRaisesRegex(ValueError, "prefix"):
            crossover_summary([report])
        cases[1]["accepted"] = 1
        del cases[1]["samples_us"]["verify_1"]
        with self.assertRaisesRegex(ValueError, "implementation"):
            crossover_summary([report])
        with self.assertRaises(ValueError):
            crossover_summary([self.crossover(1, 2, [1, 2, 3])])

    def test_answer_identity_and_uncached_natural_stops(self):
        timings = {"predicted_n": 20, "predicted_per_second": 10, "prompt_ms": 100, "cache_n": 0}
        row = {"task": "edit", "match": True, "finish": "stop", "wall_s": 1, "usage": {"prompt_tokens": 9},
               "visible_sha256": "one", "timings": timings}
        report = {"model": "test", "sha256": "test", "bytes": 1, "build": "test", "context": 4096,
                  "reasoning_effort": "minimal", "replay_executable": None, "load_s": 1,
                  "ngram_simple": False, "warmup": row, "runs": [row]}
        ngram = dict(report, ngram_simple=True, runs=[
            dict(row, timings=dict(timings, predicted_n=17, draft_n=7, draft_n_accepted=4))])
        tasks = inkling_summary([report, ngram])["tasks"]
        self.assertEqual(tasks["edit"]["ngram"]["predicted_n"], 17)
        for change in ({"match": False}, {"finish": "length"}, {"visible_sha256": "two"},
                       {"timings": dict(timings, cache_n=1)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                inkling_summary([report, dict(ngram, runs=[dict(ngram["runs"][0], **change)])])


if __name__ == "__main__":
    unittest.main()
