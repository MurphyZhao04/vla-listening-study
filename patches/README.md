# Patches against upstream InstructVLA

This folder contains everything needed to take a clean clone of [InternRobotics/InstructVLA](https://github.com/InternRobotics/InstructVLA) at commit `8d8055e` and turn it into the codebase used by this study.

## Files

| Path | Type | Purpose |
| --- | --- | --- |
| `upstream.patch` | git patch | 4-file diff that wires in an instruction-perturbation hook + a LIBERO eval path fix |
| `openvla_wrapper/` | new package | A SimplerEnv `policies/` adapter for the bare OpenVLA-7B HuggingFace checkpoint |

## How to apply

```bash
# from a clean upstream clone at commit 8d8055e
git apply /path/to/this-repo/patches/upstream.patch
cp -r /path/to/this-repo/patches/openvla_wrapper SimplerEnv/simpler_env/policies/openvla

# Make instruction perturbation importable as a top-level module:
cp /path/to/this-repo/analysis/perturb.py .
```

The patch is gracefully degrading — if `perturb` is not importable, the perturbation hook silently becomes a no-op identity function, so the upstream evaluation path still runs. You only need `perturb.py` if you want to reproduce the rephrased-vs-direct evaluation locally.

## What `upstream.patch` actually changes

```
SimplerEnv/simpler_env/evaluation/maniskill2_evaluator.py   +13 lines
SimplerEnv/simpler_env/main_inference.py                    +12 lines
deploy/libero/run_libero_eval.py                            +14 lines
prismatic/vla/datasets/rlds/oxe/materialize.py               +1 line
```

In total, ~40 lines of additions. Concretely:

- **`maniskill2_evaluator.py`** and **`main_inference.py`** import `perturb.apply_perturbation` and run the policy's instruction string through it before each episode. The perturbation mode is controlled by the `INSTRUCTION_PERTURBATION` env variable; with that unset, the policy receives the original instruction unchanged. This is how the rephrased-vs-direct paired evaluation is implemented without touching the policy code.
- **`run_libero_eval.py`** adds the same perturbation hook for LIBERO closed-loop runs and a minor fix for a path-resolution bug we hit while running with mixed-precision FSDP shards.
- **`materialize.py`** fixes one path used to materialize the Fractal RLDS dataset shard layout.

The patch is small by design — keeping the policy and training code unchanged keeps our reproduction faithful to the original recipe, and the few hooks that *are* added are guarded by `try/except` so they are inert when their helpers are missing.

## What `openvla_wrapper/` adds

A new file at `SimplerEnv/simpler_env/policies/openvla/openvla_policy.py` plus an `__init__.py`. SimplerEnv ships with policies for RT-1-X, Octo, and a few others, but not OpenVLA. The wrapper loads the HuggingFace checkpoint, handles the 7-DoF action discretization, and exposes the standard SimplerEnv `BasePolicy` interface so the evaluator's main loop can drive it without changes.

This is the cleanest way to add an OpenVLA-7B baseline to SimplerEnv-Instruct. If upstream eventually adds an official wrapper, this file can be replaced wholesale.
