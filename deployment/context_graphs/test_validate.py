"""CPU-only tests for token comparison and graph-evidence classification."""
import json
from pathlib import Path
import re
import tempfile
import unittest

from deployment.context_graphs import validate


class ComparisonTests(unittest.TestCase):
    def result(self, ids, prompt_hash="abc", status="complete"):
        return {"runs": [{"key": "one", "requested_batch_size": 1, "status": status,
                           "requests": [{"request_index": 0, "prompt_sha256": prompt_hash,
                                         "output_token_ids": ids}]}]}

    def test_full_tokens_and_length_are_compared(self):
        expected = self.result([10, 11, 12])
        self.assertEqual(validate.compare(expected, self.result([10, 11, 12]))["status"], "pass")
        diff = validate.compare(expected, self.result([10, 11]))
        self.assertEqual(diff["status"], "fail")
        row = diff["cases"][0]["requests"][0]
        self.assertEqual(row["first_mismatch"], 2)
        self.assertEqual(row["expected_token"], 12)
        self.assertIsNone(row["actual_token"])

    def test_other_prompt_is_unproven(self):
        result = validate.compare(self.result([10]), self.result([10], prompt_hash="different"))
        self.assertEqual(result["cases"][0]["status"], "unproven")

    def test_failed_request_cannot_pass_equal_tokens(self):
        result = validate.compare(self.result([10]), self.result([10], status="failed"))
        self.assertEqual(result["status"], "fail")

    def test_request_order_does_not_change_correspondence(self):
        baseline = {"runs": [{"key": "b2", "requested_batch_size": 2, "status": "complete", "requests": [
            {"request_index": 0, "prompt_sha256": "a", "output_token_ids": [1]},
            {"request_index": 1, "prompt_sha256": "b", "output_token_ids": [2]}]}]}
        candidate = json.loads(json.dumps(baseline))
        candidate["runs"][0]["requests"].reverse()
        self.assertEqual(validate.compare(baseline, candidate)["status"], "pass")


class PlanTests(unittest.TestCase):
    def test_mixed_context_and_budget(self):
        with tempfile.TemporaryDirectory() as root:
            reference = Path(root) / "reference.json"
            reference.write_text(json.dumps({"prompts": [[1, 2, 3], [4, 5, 6]]}))
            plan = validate.make_plan(reference, [1], [1], 8,
                                      [{"key": "mixed", "lengths": [2, 32769]}])
        case = plan["cases"][0]
        self.assertEqual(case["prompts"][0], [1, 2])
        self.assertEqual(case["prompts"][1][-3:], [4, 5, 6])
        self.assertEqual(case["expected_padded_batch"], 2)
        self.assertEqual(case["allowed_domains"], ["generic_1m"])
        self.assertEqual(plan["budget"], {"cases": 1, "requests": 2, "input_tokens": 32771, "output_tokens": 16})

    def test_stale_reference_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            reference = Path(root) / "reference.json"
            reference.write_text(json.dumps({"prompts": [[1, 2]], "prompt_sha256": ["wrong"]}))
            with self.assertRaisesRegex(ValueError, "hashes"):
                validate.make_plan(reference, [1], [2], 8)


class DispatchTests(unittest.TestCase):
    def line(self, rank, reqs=3, mode="FULL", domain="generic_1m", padded=4):
        return (f"2026-12-12T00:00:00.000Z (Worker_TP{rank} pid=126) INFO "
                f"QWEN4_CG_SELECT reqs={reqs} tokens={reqs} uniform=1 domain={domain} "
                f"need_eager=False reuse_eager=False mode={mode} desc_tokens={padded}")

    def test_padded_batch_full_and_eager_are_distinguished(self):
        case = {"batch": 3, "allowed_domains": ["generic_1m"]}
        good = validate.dispatch_records(self.line(0) + "\n" + self.line(1))
        self.assertEqual(validate.dispatch_verdict(good, case)["status"], "pass")
        bad = good + validate.dispatch_records(self.line(1, mode="NONE", domain="None", padded=3))
        self.assertEqual(validate.dispatch_verdict(bad, case)["status"], "fail")
        self.assertEqual(validate.dispatch_verdict([], case)["status"], "unproven")

    def test_cross32k_requires_the_transition_on_both_ranks(self):
        prompt = list(range(21, 32787))
        case = {"batch": 1, "lengths": [len(prompt)], "output_tokens": 6,
                "allowed_domains": ["short_32k", "generic_1m"]}
        domains = ["short_32k"] * 2 + ["generic_1m"] * 3
        log = "\n".join(self.line(rank, reqs=1, domain=d, padded=1)
                        for d in domains for rank in (0, 1))
        rows = validate.dispatch_records(log)
        self.assertEqual(validate.dispatch_verdict(rows, case)["status"], "pass")
        self.assertEqual(validate.dispatch_verdict(rows[:-1], case)["status"], "unproven")
        for step, wrong in [(1, "generic_1m"), (2, "short_32k")]:
            changed = rows.copy()
            changed[2 * step] = dict(changed[2 * step], domain=wrong)
            self.assertEqual(validate.dispatch_verdict(changed, case)["status"], "fail")

    def test_one_rank_and_wrong_long_domain_cannot_pass(self):
        case = {"batch": 3, "allowed_domains": ["generic_1m"]}
        only_one = validate.dispatch_records(self.line(0))
        self.assertEqual(validate.dispatch_verdict(only_one, case)["status"], "unproven")
        wrong_domain = validate.dispatch_records(self.line(0, domain="short_32k") + "\n" + self.line(1))
        self.assertEqual(validate.dispatch_verdict(wrong_domain, case)["status"], "fail")

    def test_piecewise_prefill_requires_both_tp_ranks_and_bucket_padding(self):
        def line(rank, tokens=128, mode="PIECEWISE", padded=128, uniform="None"):
            return (f"2026-12-12T00:00:00.000Z (Worker_TP{rank} pid=126) INFO "
                    f"QWEN4_CG_SELECT reqs=2 tokens={tokens} uniform={uniform} domain=None "
                    f"need_eager=False reuse_eager=False mode={mode} desc_tokens={padded}")

        records = validate.dispatch_records(line(0) + "\n" + line(1))
        verdict = validate.piecewise_dispatch_verdict(
            records, expected_tokens=[128], allowed_buckets=[128, 256]
        )
        self.assertEqual(verdict["status"], "pass")

        for extra, status in ((line(0, mode="NONE"), "fail"),
                              (line(1, padded=256), "fail"),
                              (line(1, tokens=17), "unproven")):
            with self.subTest(extra=extra):
                widths = [128, 17] if "tokens=17 " in extra else [128]
                self.assertEqual(validate.piecewise_dispatch_verdict(
                    records + validate.dispatch_records(extra), widths, [128, 256]
                )["status"], status)

        bad = validate.dispatch_records(line(0, padded=64) + "\n" + line(1, mode="NONE"))
        self.assertEqual(
            validate.piecewise_dispatch_verdict(bad, expected_tokens=[128], allowed_buckets=[128, 256])["status"],
            "fail",
        )


class ConfigTests(unittest.TestCase):
    def test_serving_config_matches_active_graph_mode(self):
        config = Path("config.env").read_text()
        match = re.search(r"^COMPILATION_CONFIG='([^']+)'$", config, re.MULTILINE)
        self.assertIsNotNone(match)
        compilation = json.loads(match.group(1))
        if compilation.get("cudagraph_mode") == "FULL_AND_PIECEWISE":
            self.assertEqual(compilation.get("mode"), "VLLM_COMPILE")
            self.assertEqual(
                compilation["prefill_cudagraph_capture_token_sizes"],
                [128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096],
            )
            self.assertEqual(compilation["max_prefill_cudagraph_capture_tokens"], 4096)
            self.assertIn(": \"${MAX_NUM_BATCHED_TOKENS:=4096}\"", config)
        else:
            # The numerical context-domain goal runs FULL_DECODE_ONLY with
            # MTP disabled; chunked-prefill configuration is owned by a
            # separate deployment and must not be required here.
            self.assertEqual(compilation["cudagraph_mode"], "FULL_DECODE_ONLY")
            self.assertEqual(compilation["decode_cudagraph_capture_request_sizes"],
                             [1, 2, 4, 8, 16, 24, 32, 48, 64])
            self.assertIn(": \"${MTP_TOKENS:=0}\"", config)

    def test_piecewise_launcher_enables_chunked_prefill(self):
        launcher = Path("deployment/start-piecewise-1011.sh").read_text()
        self.assertIn("serve_flags=(--enable-chunked-prefill)", launcher)
        self.assertIn('bash /deployment/serve.sh "${serve_flags[@]}"', launcher)
        self.assertIn('PIECEWISE_BUCKET_BENCHMARK:-0', launcher)
        self.assertNotIn("PIECEWISE_ENABLE_", launcher)
        self.assertNotIn("ADDITIONAL_CONFIG=$(", launcher)
        self.assertIn('"cudagraph_mode":"FULL_AND_PIECEWISE"', launcher)


if __name__ == "__main__":
    unittest.main()
