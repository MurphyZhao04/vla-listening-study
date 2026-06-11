# VLA Listening Study

> Companion code for a reproduction and extension study of **InstructVLA**.
> The central question: *does a vision-language-action policy actually listen
> to the instruction, or is it just reacting to a familiar visual layout?*

This repo contains only **our additions** on top of
[InternRobotics/InstructVLA](https://github.com/InternRobotics/InstructVLA).
You clone upstream, apply the patches in `patches/`, and run the scripts in
`scripts/`.

## Headline numbers

**Instruction sensitivity** (SimplerEnv-Instruct, direct vs.\ rephrased):

| Model | Direct | Rephrased | Relative drop |
| --- | ---:| ---:| ---:|
| OpenVLA-7B (bare, OXE-only) | 7.5 % | 1.0 % | **87 %** |
| Ours-Mix (single GPU, 8 775 traj.) | 24.3 % | 19.8 % | **19 %** |
| InstructVLA (released checkpoint) | 38.7 % | 32.6 % | **16 %** |

**Attribute extension** (unseen single-object scenes):

| Stage | Success |
| --- | ---:|
| Ours-Mix (no attribute tuning) | 8.2 % |
| Ours-Mix + ~50 contrastive samples | **15.6 %** (+90 % relative) |

**Chain-of-thought ablation** on the released InstructVLA checkpoint:
disabling the language-reasoning path costs **−4.6 pp** on direct
instructions and **−16.9 pp** on rephrased ones.

## Layout

```
patches/   upstream.patch + openvla_wrapper/   (apply to upstream clone)
scripts/   train/, eval/                       (single-GPU recipes)
analysis/  instruction-sensitivity metrics + perturbation utility
examples/  attribute_objects/                  (4 unseen test scenes)
```

## Quick start

**1. Clone upstream at the pinned commit**

```bash
git clone https://github.com/InternRobotics/InstructVLA.git
cd InstructVLA
git checkout 8d8055e
```

Set up the conda env per
[upstream's installation guide](https://github.com/InternRobotics/InstructVLA#installation),
then download the InstructVLA assets (Eagle2 backbone, X-LoRA checkpoint,
VLA-IT data) and OpenVLA-7B into `$INSTRUCTVLA_ROOT/{ckpt,data}/`.

**2. Apply our patches**

```bash
REPO=/path/to/vla-listening-study
git apply $REPO/patches/upstream.patch
cp -r $REPO/patches/openvla_wrapper SimplerEnv/simpler_env/policies/openvla
cp $REPO/analysis/perturb.py .      # makes `from perturb import …` resolve
```

See [`patches/README.md`](patches/README.md) for what each modified file
does.

**3. Point the scripts at your storage**

```bash
export INSTRUCTVLA_ROOT=/where/you/keep/ckpt-and-data
conda activate instructvla
```

**4. Reproduce**

| What | Command |
| --- | --- |
| Bare OpenVLA-7B on SimplerEnv-Instruct | `bash scripts/eval/run_simpler_eval_openvla_small.sh` |
| Released InstructVLA checkpoint | `bash scripts/eval/run_simpler_eval_authors_ckpt.sh` |
| Train Ours-Mix (single GPU, ~2.5 h) | `bash scripts/train/train_stage2_bigger_rt1.sh` |
| Evaluate Ours-Mix | `bash scripts/eval/run_simpler_eval_our_ckpt_small.sh` |
| Aggregate cot vs no_cot from precomputed results | `python analysis/iss_paper.py $INSTRUCTVLA_ROOT/ckpt/instructvla_finetune_v2_xlora_freeze_head_instruction` |

Single-GPU training config (`train_stage2_bigger_rt1.sh`):

- Backbone: InstructVLA (Eagle2-2B VLM + diffusion action head)
- Adapter: X-LoRA, depth 4, hidden 128, two LoRA experts
- AdamW lr 5e-5, FSDP `full_shard`, mixed precision, batch 1
- 5 000 steps, Bridge 3 324 + Fractal 5 451 = 8 775 trajectories
- Language source: VLA-IT annotations (Caption / CR / CC / QA)

## Attribute extension

The four single-object test scenes are in
[`examples/attribute_objects/`](examples/attribute_objects/):

<p align="center">
  <img src="examples/attribute_objects/state_green_ball.png" width="180" />
  <img src="examples/attribute_objects/state_green_cube.png" width="180" />
  <img src="examples/attribute_objects/state_blue_ball.png" width="180" />
  <img src="examples/attribute_objects/state_red_cylinder.png" width="180" />
</p>

Each scene contains **exactly one** object, so the model cannot fall back on
"pick the salient object" — success requires the attribute word in the
instruction to actually constrain target selection. The ~50 contrastive
tuning samples were assembled by hand from internal scenes and are not
released; the four held-out test layouts above are sufficient to inspect
the qualitative effect.

## Status

A reproduction study, not a maintained library. PRs that fix bugs are
welcome; new methods belong upstream.

## Citation

```bibtex
@inproceedings{yang2026instructvla,
  title     = {InstructVLA: Vision-Language-Action Instruction Tuning from Understanding to Manipulation},
  author    = {Yang, Shuai and Li, Hao and Wang, Bin and Chen, Yilun and Tian, Yang and Wang, Tai and Wang, Hanqing and Zhao, Feng and Liao, Yiyi and Pang, Jiangmiao},
  booktitle = {International Conference on Learning Representations},
  year      = {2026},
  note      = {arXiv:2507.17520}
}
```

## License

[MIT](LICENSE). Upstream InstructVLA carries its own license; consult that
repository before redistributing the patched code.
