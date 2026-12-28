"""Exercise the offline benchmark contract without a checkpoint or a GPU."""
from contextlib import contextmanager, redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import gemma  # noqa: E402
import inkling  # noqa: E402
import llama_bench  # noqa: E402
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
              patch.object(llama_bench.subprocess, "Popen") as launch,
              patch.object(llama_bench.urllib.request, "build_opener") as opener):
            server = launch.return_value
            server.poll.return_value = None
            http = opener.return_value
            http.open.side_effect = [io.BytesIO(b'{"status":"ok"}'), TimeoutError("inference")]
            with self.assertRaisesRegex(TimeoutError, "inference"):
                flags = ["--spec-type", "ngram-simple", *llama_bench.NGRAM_OPTIONS]
                with llama_bench.local_server(args.server, args.model, flags) as (request, _):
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


class GemmaTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.model = Path(temp.name) / "target.gguf"
        self.assistant = Path(temp.name) / "assistant.gguf"
        self.model.touch()
        self.assistant.touch()
        self.argv = ["--server", sys.executable, "--model", str(self.model),
                     "--assistant", str(self.assistant), "--rounds", "2"]

    def test_distinct_checkpoints_and_width(self):
        width = llama_bench.BATCH_SIZE - 1
        self.assertEqual(gemma.parse_args(self.argv + ["--ada-width", str(width)]).ada_width, width)
        for extra in (["--assistant", str(self.model)], ["--assistant", sys.executable],
                      ["--ada-width", "0"], ["--ada-width", str(llama_bench.BATCH_SIZE)],
                      ["--stock-server", str(self.model.parent)]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                gemma.parse_args(self.argv + extra)

    @staticmethod
    def completion(mode="none"):
        return {"generation_settings": {"speculative.types": mode}, "tokens": [27, 106],
                "tokens_predicted": 2, "content": '{"answer": 42}', "stop_type": "eos", "truncated": False,
                "timings": {"prompt_n": 3, "cache_n": 0, "predicted_n": 2, "predicted_per_second": 100}}

    def test_token_equality_includes_stop_and_is_independent_of_content(self):
        response = self.completion()
        refs = {}

        def measure():
            return gemma.measure(lambda *_: response, "none", "test", [2, 6, 8], {"answer": 42}, refs)

        self.assertTrue(gemma.passed(measure()))
        response["tokens"] = [27, 1]
        row = measure()
        self.assertTrue(row["match"])
        self.assertFalse(gemma.passed(row))
        self.assertEqual(row["first_mismatch"], 1)
        response["tokens"] = [27, 106]
        for field, value in (("stop_type", "limit"), ("truncated", True), ("content", "malformed")):
            with self.subTest(field=field), patch.dict(response, {field: value}):
                row = measure()
                self.assertTrue(row["token_match"])
                self.assertFalse(gemma.passed(row))

    def test_reject_incomplete_samples_and_unexpected_mode(self):
        for change in ({"tokens": []}, {"tokens_predicted": 1},
                       {"generation_settings": {"speculative.types": "none,draft-mtp"}},
                       {"timings": dict(self.completion()["timings"], cache_n=2)},
                       {"timings": dict(self.completion()["timings"], draft_n_accepted=2)}):
            response = dict(self.completion(), **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                gemma.measure(lambda *_: response, "none", "test", [2, 6, 8], {}, {})

    def test_modes_reuse_prompt_ids_and_exclude_warmups(self):
        cases = list(gemma.edits())
        prompts = []
        modes = []

        @contextmanager
        def launch(server, model, flags):
            mode = flags[flags.index("--spec-type") + 1] if "--spec-type" in flags else "none"
            modes.append(mode)
            self.assertEqual(model, self.model)
            self.assertEqual(self.assistant in flags, "draft-mtp" in mode)
            if "ada-turbo" in mode:
                self.assertEqual(flags[flags.index("--spec-ada-n-max") + 1], "12")
            if "draft-mtp" in mode:
                self.assertEqual(flags[flags.index("--spec-draft-n-max") + 1], "3")
            calls = []

            def request(path, payload=None):
                if path == "/props":
                    return {"build_info": "test"}
                if path == "/apply-template":
                    self.assertEqual(mode, "none")
                    return {"prompt": payload["messages"][0]["content"]}
                if path == "/tokenize":
                    self.assertTrue(payload["add_special"] and payload["parse_special"])
                    prompts.append(payload["content"])
                    return {"tokens": [2, 105, len(prompts) - 1]}
                self.assertEqual(path, "/completion")
                self.assertEqual(payload["temperature"], 0)
                self.assertTrue(payload["return_tokens"])
                self.assertFalse(payload["cache_prompt"])
                index = payload["prompt"][-1]
                self.assertEqual(payload["prompt"], [2, 105, index])
                calls.append(index)
                result = self.completion("none," + mode)
                result["content"] = json.dumps(cases[index][2])
                if mode != "none" and (mode != "ada-turbo" or len(calls) <= 3):
                    result["timings"].update(draft_n=3, draft_n_accepted=1)
                return result

            yield request, 0.5
            self.assertEqual(sorted(calls), sorted([0, 1, 2] * 3))

        with patch.object(gemma, "local_server", launch), redirect_stderr(io.StringIO()):
            report = gemma.benchmark(gemma.parse_args(self.argv + ["--hybrid", "--ada-width", "12"]))
        self.assertEqual(modes, ["none", "ngram-simple", "draft-mtp", "ada-turbo", "ada-turbo,draft-mtp"])
        self.assertEqual(prompts, [text for _, text, _ in cases])
        self.assertTrue(report["modes"]["draft-mtp"]["verified"])
        self.assertEqual(report["modes"]["draft-mtp"]["summary"]["loop"]["drafted"], 6)
        # The Ada test double only drafted during warmup.
        self.assertFalse(report["modes"]["ada-turbo"]["verified"])
        self.assertFalse(report["verified"])
        self.assertNotIn("def route", json.dumps(report))
        self.assertNotIn(str(self.model.parent), json.dumps(report))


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
        with self.assertRaisesRegex(ValueError, "shared_sha256"):
            inkling_summary([dict(report, shared_sha256="one"), dict(ngram, shared_sha256="two")])
        for change in ({"match": False}, {"finish": "length"}, {"visible_sha256": "two"},
                       {"timings": dict(timings, cache_n=1)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                inkling_summary([report, dict(ngram, runs=[dict(ngram["runs"][0], **change)])])


if __name__ == "__main__":
    unittest.main()
