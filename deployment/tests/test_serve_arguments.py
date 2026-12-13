"""Validate launch argv without importing vLLM or initializing an accelerator."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class ServeArgumentsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="qwen4-launch-test-")
        self.addCleanup(self.temp.cleanup)
        binary_dir = Path(self.temp.name)
        (binary_dir / "vllm").write_text(
            "#!" + sys.executable + "\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n"
        )
        # serve.sh's development import assertion is outside this argv test.
        (binary_dir / "python3").write_text("#!/usr/bin/env bash\nexit 0\n")
        for name in ("vllm", "python3"):
            (binary_dir / name).chmod(0o755)
        self.env = os.environ | {
            "PATH": str(binary_dir) + ":" + os.environ["PATH"],
            "MAX_NUM_SEQS": "64", "MTP_TOKENS": "0",
            "MAX_NUM_BATCHED_TOKENS": "2048",
            "QWEN4_GRAPH_METRICS": "1", "QWEN4_ITERATION_TIMING": "1",
            "QWEN4_DEV": "1",
        }

    def argv(self, **overrides):
        result = subprocess.run(
            ["bash", str(ROOT / "deployment/serve.sh")],
            env=self.env | overrides, cwd=ROOT, text=True, capture_output=True,
            check=True,
        )
        return json.loads(result.stdout)

    def test_mtp_disabled_omits_speculation_flags(self):
        args = self.argv()
        self.assertNotIn("--speculative-config", args)
        self.assertNotIn("--per-request-spec-decode-metrics", args)
        self.assertEqual(args[args.index("--max-num-seqs") + 1], "64")

    def test_max_num_batched_tokens_is_forwarded(self):
        args = self.argv(MAX_NUM_BATCHED_TOKENS="4096")
        self.assertEqual(args[args.index("--max-num-batched-tokens") + 1], "4096")

    def test_opt_in_mtp_retains_greedy_draft_reduction(self):
        args = self.argv(MTP_TOKENS="2")
        spec = json.loads(args[args.index("--speculative-config") + 1])
        self.assertEqual(spec, {"method": "mtp", "num_speculative_tokens": 2,
                                "use_local_argmax_reduction": True})

    def test_image_mode_does_not_use_source_only_mtp_switch(self):
        args = self.argv(MTP_TOKENS="2", QWEN4_DEV="0")
        spec = json.loads(args[args.index("--speculative-config") + 1])
        self.assertEqual(spec, {"method": "mtp", "num_speculative_tokens": 2})

    def test_observability_switches_are_inherited(self):
        args = self.argv()
        self.assertIn("--cudagraph-metrics", args)
        self.assertIn("--enable-logging-iteration-details", args)
        disabled = self.argv(QWEN4_GRAPH_METRICS="0", QWEN4_ITERATION_TIMING="0")
        self.assertNotIn("--cudagraph-metrics", disabled)
        self.assertNotIn("--enable-logging-iteration-details", disabled)

    def test_invalid_mtp_count_fails_before_server(self):
        result = subprocess.run(
            ["bash", str(ROOT / "deployment/serve.sh")],
            env=self.env | {"MTP_TOKENS": "-1"}, cwd=ROOT,
            text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("non-negative integer", result.stderr)

    def test_mtp_mode_partitions_compile_cache(self):
        config = json.dumps({"cache_dir": "/test/cache"})
        paths = []
        for mtp in ("0", "2"):
            result = subprocess.run(
                [sys.executable, str(ROOT / "deployment/compilation-cache.py"),
                 config, "test-image-identity"],
                env=os.environ | {"MAX_MODEL_LEN": "1048576", "MAX_NUM_SEQS": "64",
                                  "MTP_TOKENS": mtp},
                cwd=ROOT, text=True, capture_output=True, check=True,
            )
            paths.append(json.loads(result.stdout)["cache_dir"])
        self.assertNotEqual(paths[0], paths[1])


if __name__ == "__main__":
    unittest.main()
