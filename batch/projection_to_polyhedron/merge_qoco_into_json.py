#!/usr/bin/env python
"""Merge a partial (single-solver) result JSON into an existing benchmark JSON.

Some solvers cannot run in the main sweep's process: qoco-gpu is built against
cuDSS 0.7.x and cannot share a process with the cuDSS-0.8-based solvers (cuPIQP
via nvmath) because the two cuDSS majors have the same soname and collide
in-process. Such solvers run separately (possibly in another conda env) with
``--solvers <name> --save <side>.json``, and this script folds every solver
entry found in that side JSON into the existing main JSON in place, leaving
every other field untouched, so the downstream figures see the extra solver(s)
without any special-casing.

Usage:
    python merge_qoco_into_json.py <main.json> <side.json> [solver ...]

With no explicit solver names, every solver present in <side.json> is merged.
"""
import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    main_path = Path(sys.argv[1])
    side_path = Path(sys.argv[2])
    wanted = sys.argv[3:]  # empty -> merge every solver in the side JSON

    if not main_path.is_file():
        print(f"  merge: main JSON not found: {main_path} (skipping)")
        return 1
    if not side_path.is_file():
        print(f"  merge: side JSON not found: {side_path} (skipping)")
        return 1

    main_doc = json.loads(main_path.read_text())
    side_doc = json.loads(side_path.read_text())

    side_results = side_doc.get("results", {})
    solvers = wanted if wanted else sorted(side_results)
    missing = [s for s in solvers if s not in side_results]
    if missing:
        print(f"  merge: {missing} absent from {side_path.name}; nothing to merge")
        return 1
    if not solvers:
        print(f"  merge: no solver results in {side_path.name}; nothing to merge")
        return 1

    # Sanity check: the two runs must cover the same batch sizes, otherwise the
    # per-batch-size arrays would not line up in the plot.
    main_B = list(main_doc.get("batch_sizes", []))
    side_B = list(side_doc.get("batch_sizes", []))
    if main_B != side_B:
        print(f"  merge WARNING: batch sizes differ (main={main_B}, "
              f"side={side_B}); merging anyway by position")

    for s in solvers:
        main_doc.setdefault("results", {})[s] = side_results[s]
    main_path.write_text(json.dumps(main_doc, indent=2))
    print(f"  merged {solvers} from {side_path.name} into {main_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
