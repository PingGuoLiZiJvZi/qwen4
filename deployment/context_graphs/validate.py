#!/usr/bin/env python3
"""Bounded context-graph probes against an existing service; never restart it.

plan is offline. run is the only command that sends requests. compare is
offline and rejects different prompts before comparing complete greedy outputs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.request
import uuid

CAPTURES = (1, 2, 4, 8, 16, 24, 32, 48, 64)
MODEL = "Qwen4-35B-A3B-Uncensored"
DEFAULT_REFERENCE = Path("deployment/batch_decode/baseline-eager-20261212/client-results.json")
DISPATCH = re.compile(
    r"QWEN4_CG_SELECT reqs=(\d+) tokens=(\d+) uniform=(\S+) domain=(\S+) "
    r"need_eager=(\S+) reuse_eager=(\S+) mode=(\S+) desc_tokens=(\d+)"
)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def integer_list(value):
    result = [int(item) for item in value.split(",")]
    if not result or any(number < 1 for number in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("expected distinct positive comma-separated integers")
    return result


def prompt_for_length(prompt, length):
    if length < 1 or not prompt or any(type(token) is not int or token < 0 for token in prompt):
        raise ValueError("prompts require positive length and nonnegative integer token IDs")
    # Exact IDs, no tokenization round trip. Extensions intentionally repeat
    # the reference document; they test addressing and replay, not text quality.
    return (prompt * ((length + len(prompt) - 1) // len(prompt)))[:length]


def make_plan(reference_path, batches, contexts, output_tokens, custom_cases=None):
    reference = read_json(reference_path)
    prompts = reference.get("prompts")
    if prompts is None and reference.get("prompt_token_ids"):
        prompts = [reference["prompt_token_ids"]]
    if not prompts:
        raise ValueError("reference must contain prompts or prompt_token_ids")
    expected_hashes = reference.get("prompt_sha256")
    if expected_hashes and expected_hashes != [digest(prompt) for prompt in prompts]:
        raise ValueError("reference prompt hashes do not match token IDs")
    specs = custom_cases or [
        {"key": f"b{batch}-c{context}", "lengths": [context] * batch}
        for context in contexts for batch in batches
    ]
    cases = []
    for index, spec in enumerate(specs):
        lengths = spec["lengths"]
        batch = len(lengths)
        if not 1 <= batch <= 64 or any(type(length) is not int or length < 1 for length in lengths):
            raise ValueError("each case must have 1..64 positive context lengths")
        count = spec.get("output_tokens", output_tokens)
        if type(count) is not int or count < 2 or max(lengths) + count > 1048576:
            raise ValueError("output must be >=2 and context+output must fit 1M")
        source_indices = spec.get("prompt_indices", list(range(batch)))
        if len(source_indices) != batch or any(type(i) is not int or not 0 <= i < len(prompts) for i in source_indices):
            raise ValueError("prompt_indices must select one reference document per request")
        ids = [prompt_for_length(prompts[i], length) for i, length in zip(source_indices, lengths)]
        if len(set(map(digest, ids))) != batch:
            raise ValueError("each batch must contain distinct prompts")
        cases.append({"key": spec.get("key", f"case-{index}"), "batch": batch,
                      "lengths": lengths, "output_tokens": count,
                      "prompt_indices": source_indices, "prompts": ids,
                      "prompt_sha256": [digest(prompt) for prompt in ids],
                      "expected_padded_batch": next(size for size in CAPTURES if size >= batch),
                      "allowed_domains": spec.get("allowed_domains", ["generic_1m"] if max(lengths) >= 32768
                                                  else ["short_32k", "generic_1m"])})
    if len({case["key"] for case in cases}) != len(cases):
        raise ValueError("case keys must be unique")
    return {"schema_version": 1, "reference": str(reference_path), "cases": cases,
            "sampling": {"temperature": 0, "seed": 0, "n": 1, "ignore_eos": True},
            "budget": {"cases": len(cases), "requests": sum(case["batch"] for case in cases),
                       "input_tokens": sum(sum(case["lengths"]) for case in cases),
                       "output_tokens": sum(case["batch"] * case["output_tokens"] for case in cases)},
            "limitations": ["Repeated reference IDs extend contexts deterministically.",
                            "A single HTTP payload improves arrival alignment but does not prove scheduler batch.",
                            "Dispatch logs require runtime evidence; HTTP completion alone is not graph acceptance."]}


def dispatch_records(log):
    records = []
    for line in log.splitlines():
        match = DISPATCH.search(line)
        if match is None:
            continue
        reqs, tokens, uniform, domain, eager, reuse, mode, padded = match.groups()
        rank_match = re.search(r"Worker_TP(\d+)", line)
        records.append({"rank": int(rank_match[1]) if rank_match else None,
                        "reqs": int(reqs), "tokens": int(tokens), "uniform": uniform,
                        "domain": domain, "need_eager": eager == "True", "reuse_eager": reuse == "True",
                        "mode": mode, "padded_tokens": int(padded), "source_line": line})
    return records


def dispatch_verdict(records, case):
    decode = [row for row in records if row["tokens"] == row["reqs"] and row["uniform"] == "1"]
    complete = [row for row in decode if row["reqs"] == case["batch"]]
    bad = [row for row in decode if row["mode"] != "FULL" or row["need_eager"] or row["reuse_eager"]
           or row["domain"] not in (case["allowed_domains"] if row["reqs"] == case["batch"]
                                    else ["short_32k", "generic_1m"])
           or (row["reqs"] > 1 and row["domain"] != "generic_1m")
           or row["padded_tokens"] != next(size for size in CAPTURES if size >= row["reqs"])]
    ranks = sorted({row["rank"] for row in complete if row["rank"] is not None})
    proven = ranks == [0, 1]
    if case["batch"] == 1 and case.get("lengths") and "output_tokens" in case:
        # Prefill produces the first sample. Decode step i (1-based) sees
        # prompt_length + i tokens, including the token being processed.
        expected = ["short_32k" if case["lengths"][0] + i <= 32768 else "generic_1m"
                    for i in range(1, case["output_tokens"])]
        for rank in (0, 1):
            steps = [row for row in complete if row["rank"] == rank]
            if len(steps) != len(expected):
                proven = False
                continue
            bad.extend(row for row, domain in zip(steps, expected)
                       if row["domain"] != domain and row not in bad)
    return {"status": "fail" if bad else "pass" if proven else "unproven",
            "observed_full_batch_ranks": ranks,
            "full_batch_records": len(complete), "decode_records": len(decode), "bad_records": bad,
            "correlation": "Docker timestamps inside this payload's request interval; dispatch lines lack request IDs.",
            "limitation": "Concurrent external requests can contaminate temporal attribution."}


def piecewise_dispatch_verdict(records, expected_tokens=None, allowed_buckets=None,
                               expected_ranks=(0, 1)):
    """Classify token-keyed Piecewise dispatch evidence.

    ``FULL`` decode records are deliberately ignored here.  A prefill or a
    mixed prefill/decode step has ``uniform=None`` and must show
    ``mode=PIECEWISE`` on every TP rank.  ``expected_tokens`` may contain one
    or more chunk widths; the descriptor must cover the actual width and its
    padded width must be one of ``allowed_buckets`` when supplied.
    """
    expected = set(expected_tokens or ())
    buckets = sorted(allowed_buckets or ())
    pw = [row for row in records if row["uniform"] == "None"]
    matching = [row for row in pw if not expected or row["tokens"] in expected]
    bad = [row for row in matching
           if row["mode"] != "PIECEWISE" or row["need_eager"] or row["reuse_eager"]
           or row["padded_tokens"] < row["tokens"]
           or (buckets and row["padded_tokens"] != next(
               (size for size in buckets if size >= row["tokens"]), None))]
    ranks = sorted({row["rank"] for row in matching if row["rank"] is not None})
    required = sorted(expected_ranks)
    widths = expected or {row["tokens"] for row in matching}
    observed = {(row["rank"], row["tokens"]) for row in matching}
    complete = all((rank, width) in observed for width in widths for rank in required)
    status = "pass" if matching and ranks == required and complete and not bad else (
        "fail" if bad else "unproven")
    return {
        "status": status,
        "observed_piecewise_ranks": ranks,
        "piecewise_records": len(matching),
        "bad_records": bad,
        "correlation": "Docker timestamps inside the payload interval; dispatch lines lack request IDs.",
        "limitation": "For a long prompt, this proves observed chunk dispatches only; scheduler coverage still needs the full request interval.",
    }


def post(base, payload, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(urllib.request.Request(base.rstrip("/") + "/v1/completions",
                       data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}), timeout=timeout)


def run_case(case, base, model, timeout, container=None):
    request_id = f"ctx-{case['key']}-{uuid.uuid4().hex[:12]}"
    started_ns = time.time_ns()
    started = time.perf_counter()
    rows = [{"request_index": i, "request_id": f"cmpl-{request_id}-{i}",
             "prompt_sha256": digest(prompt), "input_tokens": len(prompt),
             "output_token_ids": [], "events": []} for i, prompt in enumerate(case["prompts"])]
    payload = {"model": model, "prompt": case["prompts"], "request_id": request_id,
               "add_special_tokens": False, "max_tokens": case["output_tokens"], "min_tokens": case["output_tokens"],
               "ignore_eos": True, "temperature": 0, "seed": 0, "n": 1, "stream": True,
               "stream_options": {"include_usage": True}, "return_token_ids": True,
               "cache_salt": uuid.uuid4().hex}
    result = {"key": case["key"], "batch": case["batch"], "lengths": case["lengths"],
              "output_tokens": case["output_tokens"], "prompt_sha256": case["prompt_sha256"],
              "request_id": request_id, "request_start_wall_ns": started_ns,
              "requests": rows, "status": "running", "usage": None}
    try:
        with post(base, payload, timeout) as response:
            for raw in response:
                if not raw.startswith(b"data:"):
                    continue
                raw = raw[5:].strip()
                if raw == b"[DONE]":
                    break
                chunk = json.loads(raw)
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                if chunk.get("usage"):
                    result["usage"] = chunk["usage"]
                for choice in chunk.get("choices", []):
                    row = rows[choice["index"]]
                    echoed = choice.get("prompt_token_ids")
                    if echoed is not None and echoed != case["prompts"][choice["index"]]:
                        raise ValueError("server echoed different prompt IDs")
                    ids = choice.get("token_ids") or []
                    if ids:
                        row["output_token_ids"].extend(ids)
                        row["events"].append({"s": time.perf_counter() - started, "n": len(ids)})
                    if choice.get("finish_reason"):
                        row["finish_reason"] = choice["finish_reason"]
        if any(len(row["output_token_ids"]) != case["output_tokens"] for row in rows):
            raise ValueError("incomplete generated token IDs")
        usage = result["usage"] or {}
        if usage.get("prompt_tokens") != sum(case["lengths"]) or usage.get("completion_tokens") != case["batch"] * case["output_tokens"]:
            raise ValueError(f"incorrect aggregate usage: {usage}")
        result["status"] = "complete"
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    result["request_end_wall_ns"] = time.time_ns()
    result["elapsed_s"] = time.perf_counter() - started
    for row in rows:
        events = row["events"]
        if events:
            row["ttft_s"] = events[0]["s"]
        if len(events) > 1 and events[-1]["s"] > events[0]["s"]:
            row["decode_tps"] = (len(row["output_token_ids"]) - events[0]["n"]) / (events[-1]["s"] - events[0]["s"])
    if container:
        since = datetime.fromtimestamp(started_ns / 1e9, timezone.utc).isoformat()
        until = datetime.fromtimestamp(result["request_end_wall_ns"] / 1e9, timezone.utc).isoformat()
        proc = subprocess.run(["sudo", "-n", "docker", "logs", "--timestamps", "--since", since,
                               "--until", until, container], text=True, capture_output=True, timeout=30)
        result["log_capture"] = {"returncode": proc.returncode, "since": since, "until": until}
        records = dispatch_records(proc.stdout + proc.stderr)
        result["dispatch_records"] = records
        result["dispatch_verdict"] = dispatch_verdict(records, case)
    return result


def normalized_cases(value):
    """Accept our candidate files and the existing batch_decode manifest."""
    cases = value.get("runs", value.get("cases", []))
    normalized = []
    for case in cases:
        requests = case.get("requests", [])
        if not requests:
            continue
        normalized.append({"key": case["key"], "batch": case.get("batch", case.get("requested_batch_size")),
                           "status": case.get("status"), "requests": requests})
    return normalized


def compare(reference, candidate):
    baseline = normalized_cases(reference)
    rows = []
    for actual in normalized_cases(candidate):
        ordered = sorted(actual["requests"], key=lambda request: request["request_index"])
        matches = [case for case in baseline if case["batch"] == actual["batch"] and
                   [request.get("prompt_sha256") for request in sorted(case["requests"], key=lambda row: row["request_index"])] ==
                   [request.get("prompt_sha256") for request in ordered]]
        if len(matches) != 1:
            rows.append({"key": actual["key"], "status": "unproven", "error": f"expected one matching baseline, found {len(matches)}"})
            continue
        expected_case = matches[0]
        expected = sorted(expected_case["requests"], key=lambda request: request["request_index"])
        details = []
        for want, got in zip(expected, ordered):
            left, right = want["output_token_ids"], got["output_token_ids"]
            mismatch = next((i for i in range(max(len(left), len(right)))
                             if i >= len(left) or i >= len(right) or left[i] != right[i]), None)
            details.append({"request_index": got["request_index"], "prompt_sha256": got["prompt_sha256"],
                            "exact_match": mismatch is None, "first_mismatch": mismatch,
                            "expected_token": left[mismatch] if mismatch is not None and mismatch < len(left) else None,
                            "actual_token": right[mismatch] if mismatch is not None and mismatch < len(right) else None,
                            "expected_tokens": len(left), "actual_tokens": len(right)})
        complete = expected_case["status"] == actual["status"] == "complete"
        passed = complete and len(details) == actual["batch"] and all(row["exact_match"] for row in details)
        rows.append({"key": actual["key"], "reference_key": expected_case["key"],
                     "status": "pass" if passed else "fail", "requests": details})
    return {"status": "pass" if rows and all(row["status"] == "pass" for row in rows) else "fail",
            "cases": rows, "scope": "Complete generated greedy token IDs for identical per-request prompts and batch; not all logits."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="offline fixed token-ID plan and cost estimate")
    plan.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    plan.add_argument("--batches", type=integer_list, default=list(CAPTURES))
    plan.add_argument("--contexts", type=integer_list, default=[1024])
    plan.add_argument("--output-tokens", type=int, default=8)
    plan.add_argument("--cases-json", type=Path, help="JSON array: key,lengths,prompt_indices?,output_tokens?,allowed_domains?")
    plan.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run", help="send planned requests to an existing service, one payload per case")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--base-url", default="http://127.0.0.1:8000")
    run.add_argument("--model", default=MODEL)
    run.add_argument("--timeout", type=float, default=120)
    run.add_argument("--max-total-input-tokens", type=int, default=250000)
    run.add_argument("--max-cases", type=int, default=24)
    run.add_argument("--container", help="optional read-only Docker dispatch log capture")
    comp = commands.add_parser("compare", help="offline full-token comparison; no HTTP or Docker")
    comp.add_argument("--reference", type=Path, required=True)
    comp.add_argument("--candidate", type=Path, required=True)
    comp.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        value = make_plan(args.reference, args.batches, args.contexts, args.output_tokens,
                          read_json(args.cases_json) if args.cases_json else None)
        write_json(args.output, value)
        print(json.dumps(value["budget"]))
    elif args.command == "run":
        value = read_json(args.plan)
        actual_input = sum(sum(map(len, case["prompts"])) for case in value["cases"])
        if actual_input > args.max_total_input_tokens or len(value["cases"]) > args.max_cases:
            parser.error("plan exceeds input-token/case budget; reduce cases or explicitly raise limits")
        result = {"schema_version": 1, "plan": str(args.plan), "sampling": value["sampling"], "runs": [], "status": "running"}
        write_json(args.output, result)
        for case in value["cases"]:
            row = run_case(case, args.base_url, args.model, args.timeout, args.container)
            result["runs"].append(row)
            write_json(args.output, result)
            print(json.dumps({"key": row["key"], "status": row["status"], "elapsed_s": row["elapsed_s"],
                              "dispatch": row.get("dispatch_verdict", {}).get("status")}), flush=True)
            if row["status"] != "complete":
                break
        result["status"] = "complete" if len(result["runs"]) == len(value["cases"]) and all(row["status"] == "complete" for row in result["runs"]) else "failed"
        write_json(args.output, result)
    else:
        result = compare(read_json(args.reference), read_json(args.candidate))
        write_json(args.output, result)
        print(json.dumps({"status": result["status"], "cases": len(result["cases"])}))
        if result["status"] != "pass":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
