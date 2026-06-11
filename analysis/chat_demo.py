"""
Chat demo for InstructVLA — load a ckpt and ask it a few questions on a sample
robot scene image. Demonstrates the multimodal VLM side of the model
(InstructVLA's selling point: not just actions, also language understanding).

Usage:
    python chat_demo.py <ckpt_path> [<image_path>]

Outputs to stdout + saves a markdown transcript to doc_agent/showcase/chat_demo.md.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image


def run_chat(model, messages: list[dict]) -> str:
    """Run a multi-turn chat. messages: [{'role': 'system'|'user', 'content': str, 'image': [{'np_array': ...}]}]"""
    with torch.inference_mode():
        out = model.chat(messages)
    return out if isinstance(out, str) else str(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", help="path to .pt ckpt")
    p.add_argument("--image", default="asset/teaser.png", help="image to ask about")
    p.add_argument("--out", default="doc_agent/showcase/chat_demo.md")
    args = p.parse_args()

    print(f"=== chat demo ===  ckpt={args.ckpt}  image={args.image}", flush=True)

    sys.path.insert(0, os.environ.get("INSTRUCTVLA_REPO", "."))
    from vla.instructvla_eagle_dual_sys_v2_meta_query_v2 import load_vla

    t0 = time.time()
    print("Loading model...", flush=True)
    model = load_vla(args.ckpt, stage="stage2").eval().to(torch.bfloat16).cuda()
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    img = Image.open(args.image).convert("RGB")
    img_np = np.asarray(img)

    questions = [
        "Can you describe what you see in this image?",
        "What objects are on the table?",
        "If I asked you to pick up the most fragile object, which one would it be and why?",
        "Give me a brief plan for cleaning up the workspace shown.",
    ]

    out_lines = [f"# InstructVLA chat demo\n\nCkpt: `{args.ckpt}`\nImage: `{args.image}`\n"]

    for i, q in enumerate(questions, 1):
        print(f"\n--- Q{i}: {q}", flush=True)
        messages = [
            {"role": "system", "content": "You are a helpful robot assistant."},
            {"role": "user", "content": q, "image": [{"np_array": img_np}]},
        ]
        try:
            t0 = time.time()
            a = run_chat(model, messages)
            dt = time.time() - t0
            print(f"    A ({dt:.1f}s): {a[:400]}", flush=True)
            out_lines.append(f"## Q{i}\n\n**Q**: {q}\n\n**A** (in {dt:.1f}s): {a}\n")
        except Exception as e:
            print(f"    FAIL: {e}", flush=True)
            out_lines.append(f"## Q{i}\n\n**Q**: {q}\n\n**A**: ERROR — {e}\n")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(out_lines))
    print(f"\nsaved transcript to {args.out}")


if __name__ == "__main__":
    main()
