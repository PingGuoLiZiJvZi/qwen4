"""Apply supported kernel attributes to CANN 9.3's actual generated wrappers.

The installed SDK is read-only. CMake orders this idempotent target after the
SDK preprocessor and before both device subprojects. A changed wrapper shape or
unexpected extra kernel is rejected instead of silently compiling mode zero.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ENTRIES = (
    "qwen4_gdn_independent_batch_chain_v1",
    "qwen4_gdn_independent_batch_prefetch_v1",
)
DECLARATION = re.compile(
    r'extern "C" __global__ (?P<attribute>__schedmode__\(1\) )?'
    r'\[aicore\] void (?P<entry>auto_gen_\w+_kernel)\(',
)


def annotate(source: str, expected_entries=ENTRIES) -> tuple[str, list[str]]:
    matches = list(DECLARATION.finditer(source))
    expected = [f"auto_gen_{name}_kernel" for name in expected_entries]
    actual = [match.group("entry") for match in matches]
    if sorted(actual) != sorted(expected):
        raise ValueError(f"Unexpected CANN wrapper inventory: {actual}; expected {expected}")
    if source.count("#define __global__ inline") != 1:
        raise ValueError("CANN wrapper no longer has the audited inline-origin transformation")
    rewritten = DECLARATION.sub(
        lambda match: 'extern "C" __global__ __schedmode__(1) [aicore] void ' + match.group("entry") + "(",
        source,
    )
    if rewritten.count('__global__ __schedmode__(1) [aicore] void ') != len(expected_entries):
        raise ValueError("Every generated kernel must explicitly request batch scheduling")
    return rewritten, actual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_directory", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    wrappers = []
    evidence_sources = []
    filenames = ("auto_gen_full.cpp", "auto_gen_prefetch.cpp")
    discovered = sorted(path.name for path in args.source_directory.glob("auto_gen_*.cpp"))
    if discovered != sorted(filenames):
        raise ValueError(f"Unexpected generated source inventory: {discovered}")
    for filename, entry in zip(filenames, ENTRIES):
        path = args.source_directory / filename
        original = path.read_text()
        rewritten, names = annotate(original, (entry,))
        if rewritten != original:
            path.write_text(rewritten)
        wrappers.extend(names)
        evidence_sources.append({
            "source": str(path), "source_sha256": hashlib.sha256(rewritten.encode()).hexdigest(),
        })
    evidence = {
        "source_directory": str(args.source_directory), "schedule_mode": 1, "wrappers": wrappers,
        "supported_attribute": "__schedmode__(1) expands to cce_schedule_mode(1)",
        "sources": evidence_sources, "sdk_modified": False,
    }
    args.report.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
