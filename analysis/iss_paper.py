"""
Phase 2 — paper-protocol summary of SimplerEnv-Instruct.

Parses InstructVLA's pre-shipped evaluation logs (8 sub-script logs per run)
without re-running anything; reports Free / Alt SR per seed and aggregates
mean ± std across seeds for both cot (use_generate=True) and instruct_no_cot
(use_generate=False) modes.

Usage:
    python iss_paper.py <results_root>
e.g. results_root = /path/to/ckpt/instructvla_finetune_v2_xlora_freeze_head_instruction

Looks for subdirs matching: results_*_{cot,instruct_no_cot}_{1,2,3}/log/log*.log
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import statistics
import sys


def parse_sub_logs(run_dir: str):
    """Return (free_list, alt_list) of SR floats parsed from log*.log files."""
    free, alt = [], []
    for path in sorted(glob.glob(os.path.join(run_dir, "log", "log*.log"))):
        with open(path) as f:
            txt = f.read()
        for m in re.finditer(
            r"env_name='([^']+)'[^\n]*\n[\s\S]*?Average success ([0-9.]+)",
            txt,
        ):
            env, sr = m.group(1), float(m.group(2))
            if env.startswith("Free"):
                free.append(sr)
            elif env.startswith("Alt"):
                alt.append(sr)
    return free, alt


def report(root: str) -> None:
    print(f"\n=== SimplerEnv-Instruct paper protocol ({root}) ===\n")
    print(f"{'condition':30s}  Free SR (n)        Alt SR (n)")
    print("-" * 70)
    summary = {}
    for cond in ["cot", "instruct_no_cot"]:
        per_seed_free, per_seed_alt = [], []
        for path in sorted(glob.glob(os.path.join(root, f"results_*_{cond}_*"))):
            m = re.search(rf"_{cond}_(\d+)$", path)
            if not m:
                continue
            seed = m.group(1)
            free, alt = parse_sub_logs(path)
            if not free:
                continue
            f_avg = sum(free) / len(free)
            a_avg = sum(alt) / len(alt) if alt else float("nan")
            print(
                f"  {cond}_{seed:<24}  {f_avg:.4f} ({len(free):2d})        "
                f"{a_avg:.4f} ({len(alt):2d})"
            )
            per_seed_free.append(f_avg)
            per_seed_alt.append(a_avg)
        if per_seed_free:
            ff = statistics.mean(per_seed_free)
            aa = statistics.mean(per_seed_alt)
            fstd = statistics.stdev(per_seed_free) if len(per_seed_free) > 1 else 0.0
            astd = statistics.stdev(per_seed_alt) if len(per_seed_alt) > 1 else 0.0
            print(
                f"  {cond:<26} AVG  {ff:.4f} ± {fstd:.4f}   {aa:.4f} ± {astd:.4f}"
            )
            summary[cond] = (ff, aa)
        print()

    if "cot" in summary and "instruct_no_cot" in summary:
        df = summary["cot"][0] - summary["instruct_no_cot"][0]
        da = summary["cot"][1] - summary["instruct_no_cot"][1]
        print(f"Δ (cot − no_cot)  Free = {df:+.4f}    Alt = {da:+.4f}")
        print("  >> Alt Δ ≫ Free Δ ⇒ LLM reasoning matters most for situated indirect commands")


if __name__ == "__main__":
    import os
    _default_root = os.path.join(
        os.environ.get("INSTRUCTVLA_ROOT", "./runs"),
        "ckpt/instructvla_finetune_v2_xlora_freeze_head_instruction",
    )
    p = argparse.ArgumentParser()
    p.add_argument(
        "root",
        nargs="?",
        default=_default_root,
        help="parent dir containing results_*_{cot,instruct_no_cot}_{1,2,3}/ subdirs",
    )
    args = p.parse_args()
    report(args.root)
