"""
Phase 2 — parse SimplerEnv result dirs and report SR + ISS per env.

SimplerEnv writes one mp4 per episode with filename starting with "success_" or
"failure_". We aggregate counts per env_name and per perturbation mode (mode is
embedded in the parent result-dir name: "results_<ckpt>__perturb-<mode>").

ISS (SR-based, Phase 2 MVP definition):
    ISS_SR = (SR_orig - SR_conflict) / max(SR_orig - SR_para, eps)
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

_MODES = ["orig", "para", "conflict", "empty", "noise"]


def _mode_from_dir(d: str) -> str:
    m = re.search(r"__perturb-([a-z]+)/?", d)
    return m.group(1) if m else "orig"


def _scan(results_root: str) -> dict:
    """Return {mode: {env_name: (n_success, n_total)}}."""
    per_mode = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for mp4 in glob.glob(os.path.join(results_root, "**", "*.mp4"), recursive=True):
        mode = _mode_from_dir(mp4)
        parts = mp4.split(os.sep)
        env_name = None
        for p in parts:
            if "InScene" in p or "GraspIn" in p or p.startswith("Alt") or p.startswith("Free"):
                env_name = p.split("_")[0]
                break
        if env_name is None:
            env_name = "unknown"
        ok = os.path.basename(mp4).startswith("success_")
        per_mode[mode][env_name][1] += 1
        if ok:
            per_mode[mode][env_name][0] += 1
    return per_mode


def _sr(rec):
    s, t = rec
    return (s / t) if t else float("nan"), s, t


def report(results_root: str) -> None:
    per_mode = _scan(results_root)
    if not per_mode:
        print(f"no mp4 found under {results_root}")
        return
    envs = sorted({e for m in per_mode.values() for e in m})
    print(f"\n=== SR by env x perturb ({results_root}) ===")
    header = f"{'env':40s}" + "".join(f"{m:>14s}" for m in _MODES)
    print(header)
    sr_per_mode = defaultdict(list)
    for env in envs:
        row = f"{env:40s}"
        for m in _MODES:
            if env in per_mode.get(m, {}):
                sr, s, t = _sr(per_mode[m][env])
                row += f"{sr:>8.3f}({s}/{t})"
                sr_per_mode[m].append(sr)
            else:
                row += f"{'-':>14s}"
        print(row)

    print(f"\n{'AVG':40s}", end="")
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
    p.add_argument("results_root", help="parent dir containing results_<ckpt>(__perturb-<mode>) subdirs")
    args = p.parse_args()
    report(args.results_root)
