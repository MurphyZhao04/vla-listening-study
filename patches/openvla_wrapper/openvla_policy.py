"""
OpenVLA policy wrapper for SimplerEnv.
Implements reset() + step() interface matching sim_instructvla wrappers, so
the same maniskill2_evaluator can drive both InstructVLA and OpenVLA.

Loading: openvla/openvla-7b from HuggingFace.
Action output: predict_action(unnorm_key) returns 7D [dx, dy, dz, droll, dpitch, dyaw, gripper].
"""

from collections import deque
from typing import Optional

import numpy as np
import torch
from PIL import Image
from transforms3d.euler import euler2axangle
from transformers import AutoModelForVision2Seq, AutoProcessor


class OpenVLAInference:
    def __init__(
        self,
        saved_model_path: str = "openvla/openvla-7b",
        unnorm_key: Optional[str] = None,
        policy_setup: str = "google_robot",
        horizon: int = 1,
        action_ensemble_horizon: Optional[int] = None,
        image_size=(224, 224),
        future_action_window_size: int = 0,
        action_dim: int = 7,
        action_scale: float = 1.0,
        use_bf16: bool = True,
        action_ensemble: bool = False,
        adaptive_ensemble_alpha: float = 0.1,
        **kwargs,
    ) -> None:
        if policy_setup == "widowx_bridge":
            unnorm_key = "bridge_orig" if unnorm_key is None else unnorm_key
            self.sticky_gripper_num_repeat = 1
        elif policy_setup == "google_robot":
            unnorm_key = "fractal20220817_data" if unnorm_key is None else unnorm_key
            self.sticky_gripper_num_repeat = 10
        else:
            raise NotImplementedError(f"unknown policy_setup={policy_setup}")
        self.policy_setup = policy_setup
        self.unnorm_key = unnorm_key

        print(f"*** OpenVLA  policy_setup={policy_setup}  unnorm_key={unnorm_key} ***")

        self.processor = AutoProcessor.from_pretrained(saved_model_path, trust_remote_code=True)
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        self.vla = AutoModelForVision2Seq.from_pretrained(
            saved_model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to("cuda:0").eval()

        self.image_size = tuple(image_size)
        self.action_scale = action_scale
        self.task_description: Optional[str] = None
        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action: Optional[float] = None

    def reset(self, task_description: str) -> None:
        self.task_description = task_description
        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

    @torch.inference_mode()
    def step(
        self,
        image: np.ndarray,
        task_description: Optional[str] = None,
        *args,
        **kwargs,
    ):
        if task_description is not None and task_description != self.task_description:
            self.reset(task_description)

        assert image.dtype == np.uint8
        pil_image: Image.Image = Image.fromarray(image).convert("RGB")
        if pil_image.size != self.image_size:
            pil_image = pil_image.resize(self.image_size)

        prompt = f"In: What action should the robot take to {self.task_description.lower()}?\nOut:"
        inputs = self.processor(prompt, pil_image).to("cuda:0", dtype=torch.bfloat16)
        action7 = self.vla.predict_action(**inputs, unnorm_key=self.unnorm_key, do_sample=False)
        action7 = np.asarray(action7).reshape(-1)

        raw_action = {
            "world_vector": action7[:3],
            "rotation_delta": action7[3:6],
            "open_gripper": action7[6:7],
        }

        # Convert to maniskill2 action dict (same logic as sim_instructvla)
        action = {}
        action["world_vector"] = raw_action["world_vector"] * self.action_scale
        roll, pitch, yaw = np.asarray(raw_action["rotation_delta"], dtype=np.float64)
        axes, angles = euler2axangle(roll, pitch, yaw)
        action["rot_axangle"] = axes * angles * self.action_scale

        if self.policy_setup == "google_robot":
            # gripper: OpenVLA outputs 1 = close / 0 = open. flip + sticky-gripper logic
            current_gripper_action = raw_action["open_gripper"]
            if self.previous_gripper_action is None:
                relative_gripper_action = np.array([0])
            else:
                relative_gripper_action = self.previous_gripper_action - current_gripper_action
            self.previous_gripper_action = current_gripper_action

            if np.abs(relative_gripper_action) > 0.5 and not self.sticky_action_is_on:
                self.sticky_action_is_on = True
                self.sticky_gripper_action = relative_gripper_action
            if self.sticky_action_is_on:
                self.gripper_action_repeat += 1
                relative_gripper_action = self.sticky_gripper_action
            if self.gripper_action_repeat == self.sticky_gripper_num_repeat:
                self.sticky_action_is_on = False
                self.gripper_action_repeat = 0
                self.sticky_gripper_action = 0.0
            action["gripper"] = relative_gripper_action
        else:
            action["gripper"] = 2.0 * (raw_action["open_gripper"] > 0.5) - 1.0

        action["terminate_episode"] = np.array([0.0])
        return raw_action, action

    def visualize_epoch(self, predicted_actions, images, save_path):
        # match sim_instructvla.visualize_epoch signature so maniskill2_evaluator can call it
        import os, matplotlib.pyplot as plt
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        try:
            arr = np.stack([np.asarray(a["world_vector"]).reshape(-1) for a in predicted_actions])
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.plot(arr)
            ax.set_title("OpenVLA world_vector per step")
            fig.savefig(save_path, dpi=80)
            plt.close(fig)
        except Exception as e:
            print(f"visualize_epoch skipped: {e}")
