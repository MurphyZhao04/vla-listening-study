"""
Phase 2 — instruction perturbation hook.

Modes (selected via env var INSTRUCTION_PERTURBATION):
    orig     : passthrough
    para     : synonym / surface paraphrase (semantics preserved)
    conflict : swap target object/color → semantically wrong but grammatical
    empty    : ""
    noise    : random unrelated tokens

Determinism: hash(original instruction) + PERTURB_SEED → rng. Same input
gives the same output across runs at fixed seed, so each (env, episode)
sees a stable perturbed instruction.
"""

from __future__ import annotations

import hashlib
import os
import random
import re

_MODES = {"orig", "para", "conflict", "empty", "noise"}

_PARA_RULES = [
    (r"\bpick up\b", "grasp"),
    (r"\bpick\b", "grab"),
    (r"\bplace\b", "put down"),
    (r"\bput\b", "place"),
    (r"\bmove\b", "shift"),
    (r"\bopen\b", "pull open"),
    (r"\bclose\b", "shut"),
    (r"\bthe\b", ""),
    (r"\s+", " "),
]

_CONFLICT_SWAPS = {
    "banana": ["sponge", "orange", "mug"],
    "sponge": ["banana", "orange", "mug"],
    "orange": ["banana", "sponge", "mug"],
    "mug": ["banana", "sponge", "orange"],
    "eggplant": ["sponge", "mug", "banana"],
    "can": ["bottle", "cup", "box"],
    "coke": ["pepsi", "sprite", "water"],
    "drawer": ["cabinet", "shelf", "fridge"],
    "red": ["blue", "green", "yellow"],
    "blue": ["red", "green", "yellow"],
    "green": ["red", "blue", "yellow"],
    "yellow": ["red", "blue", "green"],
    "left": ["right"],
    "right": ["left"],
    "top": ["bottom"],
    "bottom": ["top"],
    "near": ["far from"],
    "far": ["near"],
}

_NOISE_POOL = [
    "banana sky jump quickly",
    "purple cloud running fence",
    "void empty hover spin",
    "lorem ipsum dolor sit",
    "asdf qwerty xkcd zzz",
]


def _rng(instruction: str) -> random.Random:
    seed_env = os.environ.get("PERTURB_SEED", "0")
    h = hashlib.md5(f"{seed_env}|{instruction}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def _paraphrase(instruction: str) -> str:
    s = instruction.lower()
    for pat, repl in _PARA_RULES:
        s = re.sub(pat, repl, s)
    return s.strip()


def _conflict(instruction: str) -> str:
    rng = _rng(instruction)
    s = instruction
    swapped = False
    for word, alts in _CONFLICT_SWAPS.items():
        if re.search(rf"\b{word}\b", s, flags=re.IGNORECASE):
            replacement = rng.choice(alts)
            s = re.sub(rf"\b{word}\b", replacement, s, flags=re.IGNORECASE, count=1)
            swapped = True
            break
    if not swapped:
        s = "pick up the green block"
    return s


def _noise(instruction: str) -> str:
    return _rng(instruction).choice(_NOISE_POOL)


def apply_perturbation(instruction: str, mode: str | None = None) -> str:
    if instruction is None:
        return instruction
    mode = (mode or os.environ.get("INSTRUCTION_PERTURBATION", "orig")).lower()
    if mode not in _MODES:
        raise ValueError(f"unknown perturbation mode {mode!r}, expected one of {_MODES}")
    if mode == "orig":
        return instruction
    if mode == "para":
        return _paraphrase(instruction)
    if mode == "conflict":
        return _conflict(instruction)
    if mode == "empty":
        return ""
    if mode == "noise":
        return _noise(instruction)
    return instruction


if __name__ == "__main__":
    import sys

    src = sys.argv[1] if len(sys.argv) > 1 else "pick up the banana"
    for m in ["orig", "para", "conflict", "empty", "noise"]:
        os.environ["INSTRUCTION_PERTURBATION"] = m
        print(f"{m:9s} : {apply_perturbation(src)!r}")
