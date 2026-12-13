#!/usr/bin/env python3
"""Offline acceptance checks for Piecewise prefill timing evidence.

The checker consumes a saved service log.  It never starts a service, reads a
device counter, or infers a device time from HTTP TTFT.  A bucket passes only
when both TP ranks selected PIECEWISE for the requested token count and a
native iteration timer supplied a pure-prefill elapsed time under the bucket
red line.  Mixed prefill/decode rows are reported separately.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import re
from pathlib import Path


BUCKETS = {
    128: {"target_ms": 52.8, "max_ms": 67.0, "target_tps": 2424},
    256: {"target_ms": 55.1, "max_ms": 70.0, "target_tps": 4646},
    512: {"target_ms": 61.4, "max_ms": 78.0, "target_tps": 8339},
    768: {"target_ms": 67.5, "max_ms": 86.0, "target_tps": 11378},
    1024: {"target_ms": 73.7, "max_ms": 94.0, "target_tps": 13894},
    1536: {"target_ms": 86.0, "max_ms": 110.0, "target_tps": 17860},
    2048: {"target_ms": 98.3, "max_ms": 126.0, "target_tps": 20834},
    3072: {"target_ms": 123.1, "max_ms": 158.0, "target_tps": 24955},
    4096: {"target_ms": 147.7, "max_ms": 190.0, "target_tps": 27732},
}

_SELECT = re.compile(
    r"Worker_TP(?P<rank>\d+).*QWEN4_CG_SELECT\s+"
    r"reqs=(?P<reqs>\d+)\s+tokens=(?P<tokens>\d+)\s+"
    r"uniform=(?P<uniform>\S+)\s+domain=(?P<domain>\S+)\s+"
    r"need_eager=(?P<eager>\S+)\s+reuse_eager=(?P<reuse>\S+)\s+"
    r"mode=(?P<mode>\S+)\s+desc_tokens=(?P<padded>\d+)"
)
_DISPATCH = re.compile(
    r"Worker_TP(?P<rank>\d+).*QWEN4_GRAPH_DISPATCH\s+"
    r"reqs=(?P<reqs>\d+)\s+tokens=(?P<tokens>\d+)\s+"
    r"uniform=(?P<uniform>\S+)\s+domain=(?P<domain>\S+)\s+"
    r"eager=(?P<eager>\S+)\s+mode=(?P<mode>\S+)\s+"
    r"padded=(?P<padded>\d+)"
)
_ITERATION = re.compile(
    r"Iteration\((?P<iteration>\d+)\):\s*"
    r"(?P<context_requests>\d+) context requests,\s*"
    r"(?P<context_tokens>\d+) context tokens,\s*"
    r"(?P<generation_requests>\d+) generation requests,\s*"
    r"(?P<generation_tokens>\d+) generation tokens"
    r"(?:, iteration elapsed time:\s*(?P<elapsed>[\d.]+) ms)?"
)


def _bool(value: str) -> bool:
    return value.lower() == "true"


def parse_dispatch(log: str) -> list[dict]:
    records = []
    for line in log.splitlines():
        match = _SELECT.search(line) or _DISPATCH.search(line)
        if not match:
            continue
        value = match.groupdict()
        records.append({
            "rank": int(value["rank"]), "reqs": int(value["reqs"]),
            "tokens": int(value["tokens"]), "uniform": value["uniform"],
            "domain": value["domain"], "need_eager": _bool(value["eager"]),
            "reuse_eager": _bool(value.get("reuse", "False")),
            "mode": value["mode"], "padded_tokens": int(value["padded"]),
            "source_line": line,
        })
    return records


def parse_iterations(log: str) -> list[dict]:
    records = []
    for line in log.splitlines():
        match = _ITERATION.search(line)
        if not match:
            continue
        value = match.groupdict()
        records.append({
            "iteration": int(value["iteration"]),
            "context_requests": int(value["context_requests"]),
            "context_tokens": int(value["context_tokens"]),
            "generation_requests": int(value["generation_requests"]),
            "generation_tokens": int(value["generation_tokens"]),
            "elapsed_ms": None if value["elapsed"] is None else float(value["elapsed"]),
            "source_line": line,
        })
    return records


def evaluate(log: str, buckets: dict[int, dict] | None = None) -> dict:
    buckets = BUCKETS if buckets is None else buckets
    dispatch = parse_dispatch(log)
    iterations = parse_iterations(log)
    result = {"status": "unproven", "buckets": {}, "mixed_prefill_decode": []}
    statuses = []
    for bucket, limits in buckets.items():
        selected = [row for row in dispatch
                    if row["tokens"] == bucket and row["uniform"] in ("None", "none")]
        ranks = sorted({row["rank"] for row in selected})
        bad = [row for row in selected if row["mode"] != "PIECEWISE"
               or row["need_eager"] or row["reuse_eager"]
               or row["padded_tokens"] != bucket]
        pure = [row for row in iterations
                if row["context_tokens"] == bucket
                and row["context_requests"] > 0
                and row["generation_requests"] == row["generation_tokens"] == 0
                and row["elapsed_ms"] is not None]
        # Mixed requests share a physical bucket. For example, 127 prompt
        # tokens and one decode token replay the 128-row graph together.
        mixed = [
            row for row in iterations
            if row["context_requests"] > 0 and row["generation_requests"] > 0
            and next((n for n in sorted(BUCKETS)
                      if n >= row["context_tokens"] + row["generation_tokens"]), None) == bucket
        ]
        max_elapsed = max((row["elapsed_ms"] for row in pure), default=None)
        if bad or ranks != [0, 1] or not pure:
            status = "fail" if bad else "unproven"
            result["status"] = "fail" if status == "fail" else result["status"]
        elif max_elapsed > limits["max_ms"]:
            status = "fail"
            result["status"] = "fail"
        else:
            status = "pass"
        statuses.append(status)
        result["buckets"][str(bucket)] = {
            "status": status, "ranks": ranks,
            "piecewise_dispatch_records": sum(row["mode"] == "PIECEWISE" for row in selected),
            "invalid_dispatch_records": bad,
            "pure_prefill_iterations": pure,
            "mixed_prefill_decode_iterations": mixed,
            "max_pure_prefill_elapsed_ms": max_elapsed,
            "target_ms": limits["target_ms"], "redline_ms": limits["max_ms"],
            "target_tps": limits["target_tps"],
        }
        result["mixed_prefill_decode"].extend(
            [{"bucket": bucket, **row} for row in mixed]
        )
    result["status"] = (
        "fail" if "fail" in statuses else
        "pass" if statuses and all(status == "pass" for status in statuses) else
        "unproven"
    )
    result["dispatch_record_count"] = len(dispatch)
    result["iteration_record_count"] = len(iterations)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = evaluate(args.log.read_text(errors="replace"))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "buckets": len(result["buckets"])}))
    raise SystemExit(0 if result["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
