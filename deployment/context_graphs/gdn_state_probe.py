#!/usr/bin/env python3
"""Reuse the existing B2 GDN correctness fixture with current stride and bytes.

No model load, static compilation, benchmark sweep, or service lifecycle action.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

TEMPLATE = Path("/deployment/optimization/batch-no-mtp/gdn-batch/prototype/validate_gdn_b2.py")
LIBRARY = Path("/workspace/src/vllm-ascend/vllm_ascend/libqwen4_gdn_independent_batch_chain.so")
OUTPUT = Path("/deployment/context_graphs/results/gdn-state/result.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert sorted(str(p) for p in Path("/dev").glob("davinci[0-9]*")) == ["/dev/davinci9"]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    spec = importlib.util.spec_from_file_location("gdn_existing_fixture", TEMPLATE)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    torch = fixture.torch
    fixture.PAGE = 327680
    stores = []
    original_slab = fixture.slab

    def slab(initial, slots):
        result = original_slab(initial, slots)
        stores.append((result[0], initial, slots))
        return result

    def exact(name, candidate, reference):
        a, b = candidate.detach().cpu().contiguous(), reference.detach().cpu().contiguous()
        assert a.shape == b.shape and a.dtype == b.dtype
        unequal = a.view(torch.uint8).reshape(-1) != b.view(torch.uint8).reshape(-1)
        count = int(unequal.count_nonzero())
        delta = torch.nan_to_num((a.float() - b.float()).abs(), nan=float("inf"))
        result = {"name": name, "bit_exact": count == 0, "elements": b.numel(),
                  "compared_bytes": b.numel() * b.element_size(), "different_bytes": count,
                  "max_abs": float(delta.max()) if delta.numel() else 0.0}
        if count:
            first = int(torch.nonzero(unequal, as_tuple=False)[0, 0])
            result.update(first_byte=first, first_element=first // b.element_size())
        return result

    fixture.slab, fixture.exact = slab, exact
    error = None
    try:
        fixture.main(SimpleNamespace(library=LIBRARY, output=OUTPUT, performance=False))
    except BaseException:
        error = traceback.format_exc()
        raise
    finally:
        report = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {"passed": False}
        report.update(template_sha256=sha(TEMPLATE), production_library_sha256=sha(LIBRARY),
                      fixture_adapter_sha256=sha(Path(__file__)), elapsed_s=time.monotonic() - started,
                      static_compile_requested=False, model_loaded=False, service_restarted=False,
                      fixture_inputs="fixed random BF16 values, identical cache clones; no model weights",
                      peak_allocated_bytes=int(torch.npu.max_memory_allocated()))
        guards = []
        for arm, (backing, initial, slots) in enumerate(stores):
            guards.append({"arm": arm, "prefix": exact("prefix", backing[:fixture.GUARD], initial[:fixture.GUARD]),
                           "suffix": exact("suffix", backing[-fixture.GUARD:], initial[-fixture.GUARD:]),
                           "page_padding": [exact(f"slot{slot}_page_padding",
                               backing[fixture.GUARD + slot * fixture.PAGE + 274432:fixture.GUARD + (slot + 1) * fixture.PAGE],
                               initial[fixture.GUARD + slot * fixture.PAGE + 274432:fixture.GUARD + (slot + 1) * fixture.PAGE])
                               for slot in range(slots)]})
        report["independent_guard_checks"] = guards
        if error:
            report.update(passed=False, error=error)
        report["scope_limit"] = "B2 postprojection GDN local state/update comparison, not whole-model numerical acceptance."
        OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"passed": report["passed"], "checks": len(report.get("checks", [])),
                          "peak_allocated_bytes": report["peak_allocated_bytes"],
                          "elapsed_s": report["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    main()
