import unittest

from deployment.context_graphs import piecewise_accept


def line(rank, tokens, padded=None):
    padded = tokens if padded is None else padded
    return (f"2026-12-12T00:00:00.000Z (Worker_TP{rank} pid=1) INFO "
            f"QWEN4_CG_SELECT reqs=1 tokens={tokens} uniform=None domain=None "
            f"need_eager=False reuse_eager=False mode=PIECEWISE desc_tokens={padded}")


def iteration(tokens, elapsed, generation=0):
    return (f"(APIServer pid=1) INFO Engine Iteration(1): 1 context requests, "
            f"{tokens} context tokens, {generation} generation requests, "
            f"{generation} generation tokens, iteration elapsed time: {elapsed} ms")


class PiecewiseAcceptanceTests(unittest.TestCase):
    def test_passes_both_rank_dispatch_and_redline(self):
        log = "\n".join([line(0, 128), line(1, 128), iteration(128, 60)])
        result = piecewise_accept.evaluate(log, {128: piecewise_accept.BUCKETS[128]})
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["buckets"]["128"]["status"], "pass")

    def test_redline_failure(self):
        log = "\n".join([line(0, 128), line(1, 128), iteration(128, 68)])
        result = piecewise_accept.evaluate(log, {128: piecewise_accept.BUCKETS[128]})
        self.assertEqual(result["status"], "fail")

    def test_missing_rank_is_unproven(self):
        log = "\n".join([line(0, 128), iteration(128, 60)])
        result = piecewise_accept.evaluate(log, {128: piecewise_accept.BUCKETS[128]})
        self.assertEqual(result["status"], "unproven")

    def test_mixed_step_is_reported_separately(self):
        log = "\n".join([line(0, 256), line(1, 256), iteration(255, 65, generation=1)])
        result = piecewise_accept.evaluate(log, {256: piecewise_accept.BUCKETS[256]})
        self.assertEqual(result["status"], "unproven")
        self.assertEqual(len(result["mixed_prefill_decode"]), 1)


if __name__ == "__main__":
    unittest.main()
