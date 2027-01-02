"""Paired OpenVLA-OFT evaluations on LIBERO. Select GPUs with CUDA_VISIBLE_DEVICES.

SIGINT, SIGTERM or --stop-file stop the shared episode loop. Rerun the same
command after clearing the stop file to continue at the first unfinished trial.

    python tools/run_openvla_oft_quant_eval.py --checkpoint CKPT --quant fp16 --out runs/fp16
    python tools/run_openvla_oft_quant_eval.py --checkpoint CKPT --quant rtn --out runs/rtn
    python tools/run_openvla_oft_quant_eval.py --out runs --aggregate-report results/closed_loop_openvla_oft.json
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, deque
import hashlib
import json
from math import sqrt
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_lerobot_quant_eval as base
from embodiq import quant_eval as shared
from embodiq.core.rollout import proprio_of
from embodiq.core.types import GripperConvention, PolicySpec

CHUNK_SIZE = 8
EXCLUDED = (*shared.EXCLUDED, "action_head", "proprio_projector")


class ProprioProjector(nn.Module):
    def __init__(self, llm_dim=4096):
        super().__init__()
        self.fc1 = nn.Linear(8, llm_dim)
        self.fc2 = nn.Linear(llm_dim, llm_dim)

    def forward(self, proprio):
        return self.fc2(nn.functional.gelu(self.fc1(proprio)))


class MLPResNetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.ReLU())

    def forward(self, x):
        return x + self.ffn(x)


class L1RegressionActionHead(nn.Module):
    def __init__(self, llm_dim=4096):
        super().__init__()
        self.model = nn.Sequential(OrderedDict(
            layer_norm1=nn.LayerNorm(7 * llm_dim),
            fc1=nn.Linear(7 * llm_dim, llm_dim),
            relu1=nn.ReLU(),
            mlp_resnet_blocks=nn.Sequential(MLPResNetBlock(llm_dim), MLPResNetBlock(llm_dim)),
            layer_norm2=nn.LayerNorm(llm_dim),
            fc2=nn.Linear(llm_dim, 7),
        ))

    def predict_action(self, actions_hidden_states):
        return self.model(actions_hidden_states.reshape(actions_hidden_states.shape[0], CHUNK_SIZE, -1))

    forward = predict_action


def load_component(checkpoint, name, cls, device):
    path, = checkpoint.glob(f"{name}--*_checkpoint.pt")
    state = torch.load(path, map_location="cpu", weights_only=True)
    with torch.device("meta"):
        module = cls()
    module.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, assign=True)
    return module.to(device=device, dtype=torch.bfloat16).eval()


def checkpoint_digest(checkpoint):
    from embodiq.pipeline import HashCache

    root = Path(checkpoint)
    cache = HashCache()
    files = [*root.glob("*.safetensors"), *root.glob("pytorch_model*.bin"),
             *root.glob("*--*_checkpoint.pt"), root / "dataset_statistics.json"]
    hashes = {path.name: cache.digest(path)[0] for path in files}
    cache.save()
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def quantize(model, method):
    return shared.quantize(model, method, excluded=EXCLUDED)


def camera_image(image):
    img = Image.fromarray(image[::-1, ::-1])
    w, h = img.size
    margin = (1 - sqrt(0.9)) / 2
    x, y = w * margin, h * margin
    return img.resize((224, 224), Image.Resampling.BICUBIC, box=(x, y, w - x, h - y))


def libero_actions(actions):
    actions = np.array(actions, dtype=np.float32, copy=True)
    actions[:, -1] = -np.sign(2 * actions[:, -1] - 1)
    return actions


class OpenVLAOFT(nn.Module):
    def __init__(self, checkpoint, suite, device):
        super().__init__()
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.device = device
        self.model = AutoModelForVision2Seq.from_pretrained(
            checkpoint, trust_remote_code=True, torch_dtype=torch.bfloat16, local_files_only=True,
        ).to(device)
        self.processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
        self.model.vision_backbone.set_num_images_in_input(2)
        root = Path(checkpoint)
        self.model.norm_stats = json.loads((root / "dataset_statistics.json").read_text())
        self.unnorm_key = suite if suite in self.model.norm_stats else suite + "_no_noops"
        stats = self.model.norm_stats[self.unnorm_key]["proprio"]
        self.q01 = np.asarray(stats["q01"], dtype=np.float32)
        self.q99 = np.asarray(stats["q99"], dtype=np.float32)
        self.proprio_projector = load_component(root, "proprio_projector", ProprioProjector, device)
        self.action_head = load_component(root, "action_head", L1RegressionActionHead, device)
        self.pending = deque()

    def reset(self):
        self.pending.clear()

    def predict_action(self, obs, description):
        prompt = f"In: What action should the robot take to {description.lower()}?\nOut:"
        primary, wrist = (self.processor(prompt, camera_image(obs[key])) for key in base.CAMERAS)
        inputs = {k: v.to(self.device) for k, v in primary.items() if k != "pixel_values"}
        inputs["pixel_values"] = torch.cat((primary["pixel_values"], wrist["pixel_values"]), dim=1).to(
            device=self.device, dtype=torch.bfloat16)
        proprio = 2 * (proprio_of(obs) - self.q01) / (self.q99 - self.q01 + 1e-8) - 1
        actions, _ = self.model.predict_action(
            **inputs, unnorm_key=self.unnorm_key, proprio=proprio.clip(-1, 1),
            proprio_projector=self.proprio_projector, action_head=self.action_head, do_sample=False,
        )
        return libero_actions(actions)

    def select_action(self, obs, description, _env):
        if not self.pending:
            self.pending.extend(self.predict_action(obs, description))
        return self.pending.popleft()


def load_policy(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = OpenVLAOFT(args.checkpoint, args.suite, device).eval()
    spec = PolicySpec(
        model_id="openvla-oft", family="openvla_oft", checkpoint=args.checkpoint, quant_id=args.quant,
        cameras=("agentview", "wrist"), env_resolution=base.RESOLUTION, uses_proprio=True,
        chunk_size=CHUNK_SIZE, default_replan_steps=CHUNK_SIZE,
        gripper=GripperConvention.ENV_NATIVE_BINARIZED, torch_dtype="bfloat16",
    )
    return policy, spec, policy.select_action


def evaluate(args, tasks):
    policy, spec, select_action = load_policy(args)
    base.run_tasks(args, tasks, spec, policy, select_action, count=quantize(policy.model, args.quant),
                   protocol_name="openvla_oft.libero", excluded=EXCLUDED)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.set_defaults(model="openvla_oft")
    base.run_cli(parser, evaluate, checkpoint_digest)


if __name__ == "__main__":
    main()
