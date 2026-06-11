"""
Phase 2 — parse LIBERO EVAL-*.txt log files and report SR + ISS per perturb mode.

The LIBERO eval writes one txt per run:
    <local_log_dir>/EVAL-<suite>-<family>-<DATE>-<ckpt>--perturb-<mode>.txt

We extract the final "Current total success rate: X" line per suite x mode and
compute the same ISS_SR as iss.py.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

_MODES = ["orig", "para", "conflict", "empty", "noise"]


def _mode_from_filename(fn: str) -> str:
    m = re.search(r"--perturb-([a-z]+)", fn)
    return m.group(1) if m else "orig"


def _suite_from_filename(fn: str) -> str:
    m = re.match(r"EVAL-(libero_[a-z0-9]+)-", os.path.basename(fn))
    return m.group(1) if m else "unknown"


def _parse_log(path: str) -> tuple[int, int]:
    succ, total = 0, 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("# successes:"):
                m = re.search(r"# successes:\s+(\d+)", line)
                if m:
                    succ = int(m.group(1))
            elif line.startswith("# episodes completed so far:"):
                m = re.search(r"so far:\s+(\d+)", line)
                if m:
                    total = int(m.group(1))
    return succ, total


def report(log_root: str) -> None:
    per_mode = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for path in sorted(glob.glob(os.path.join(log_root, "EVAL-*.txt"))):
        mode = _mode_from_filename(path)
        suite = _suite_from_filename(path)
        succ, total = _parse_log(path)
        per_mode[mode][suite][0] += succ
        per_mode[mode][suite][1] += total

    if not per_mode:
        print(f"no EVAL-*.txt found under {log_root}")
        return

    suites = sorted({s for m in per_mode.values() for s in m})
    print(f"\n=== LIBERO SR by suite x perturb ({log_root}) ===")
    print(f"{'suite':20s}" + "".join(f"{m:>14s}" for m in _MODES))

    sr_per_mode = defaultdict(list)
    for suite in suites:
        row = f"{suite:20s}"
        for m in _MODES:
            rec = per_mode.get(m, {}).get(suite)
            if rec and rec[1]:
                sr = rec[0] / rec[1]
                row += f"{sr:>8.3f}({rec[0]}/{rec[1]})"
                sr_per_mode[m].append(sr)
            else:
                row += f"{'-':>14s}"
        print(row)

    print(f"\n{'AVG':20s}", end="")
    avg = {}
    for m in _MODES:
        if sr_per_mode[m]:
            a = sum(sr_per_mode[m]) / len(sr_per_mode[m])
            avg[m] = a
            print(f"{a:>14.3f}", end="")
        else:
            print(f"{'-':>14s}", end="")
    print()

    if "orig" in avg and "conflict" in avg and "para" in avg:
        eps = 1e-6
        iss = (avg["orig"] - avg["conflict"]) / max(avg["orig"] - avg["para"], eps)
        print(f"\nISS_SR (orig - conflict) / max(orig - para, eps) = {iss:.3f}")
        print("  >> healthy (uses language) when ISS_SR >> 1")
        print("  >> visual-dominant       when ISS_SR ≈ 1 or < 0")
    if "orig" in avg and "empty" in avg:
        print(f"empty-vs-orig SR drop: {avg['orig']-avg['empty']:+.3f}")
    if "orig" in avg and "noise" in avg:
        print(f"noise-vs-orig SR drop: {avg['orig']-avg['noise']:+.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("log_root", help="LIBERO local_log_dir containing EVAL-*.txt")
    args = p.parse_args()
    report(args.log_root)
