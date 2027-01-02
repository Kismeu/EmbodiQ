"""Stream one closed-loop rollout to a seekable video and compact action turns."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from embodiq.core.recorder import view_frame

CAPTIONS = {
    "robocasa": "左相机 Left · 腕部相机 Wrist · 右相机 Right · 各 256×256",
    "simpler": "第三视角相机 3rd View Camera",
    "maniskill3": "全局相机 Human Camera · 256×256",
    "libero": "左：全局相机 Agent View · 右：腕部相机 Wrist View · 各 256×256",
}
CAPTIONS["liberoplus"] = CAPTIONS["libero"]


def ffmpeg_executable():
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


def _array(x):
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _rpy(quat, *, w_first=False):
    q = _array(quat)
    if w_first:
        q = q[[1, 2, 3, 0]]
    x, y, z, w = q / (np.linalg.norm(q) or 1)
    return np.array([
        np.arctan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)),
        np.arcsin(np.clip(2 * (w*y - z*x), -1, 1)),
        np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)),
    ])


def _pose(position, quat, fingers, *, w_first=False):
    return np.r_[_array(position)[:3] * 100, _rpy(quat, w_first=w_first), np.abs(_array(fingers)).sum() * 100]


def _pose_dict(pose):
    return {"xyz_cm": pose[:3].round(2).tolist(), "rpy_rad": pose[3:6].round(2).tolist(),
            "gripper_cm": round(float(pose[6]), 2)}


def _frame_pose(benchmark, env, obs):
    if benchmark == "robocasa":
        rgb = np.concatenate([obs[f"video.robot0_{cam}"] for cam in
                              ("agentview_left", "eye_in_hand", "agentview_right")], axis=1)
        return rgb, _pose(obs["state.end_effector_position_relative"], obs["state.end_effector_rotation_relative"],
                          obs.get("state.gripper_qpos", (0, 0)))
    if benchmark == "simpler":
        from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
        rgb = get_image_from_maniskill2_obs_dict(env, obs)
        agent = obs.get("agent", {})
        if "eef_pos" in agent:
            pos = _array(agent["eef_pos"])
            quat = agent.get("eef_quat", pos[3:7] if pos.size >= 7 else [1, 0, 0, 0])
            return rgb, _pose(pos, quat, agent.get("gripper_qpos", (0, 0)), w_first=True)
        return rgb, None
    if benchmark == "maniskill3":
        # The runner already rendered this exact human camera frame for OpenVLA.
        rgb = np.asarray(obs)
        agent = getattr(env.unwrapped, "agent", None)
        pose = getattr(getattr(agent, "tcp", None), "pose", None)
        if pose is None:
            return rgb, None
        robot = getattr(agent, "robot", None)
        fingers = _array(robot.get_qpos())[-2:] if hasattr(robot, "get_qpos") else (0, 0)
        return rgb, _pose(pose.p, pose.q, fingers, w_first=True)
    return view_frame(obs), _pose(obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"])


def _gripper(benchmark, action):
    if benchmark == "robocasa":
        close = action["action.gripper_close"][0] >= .5
    elif benchmark in ("simpler", "maniskill3"):
        close = action[-1] < 0
    else:
        close = action[-1] > 0
    return "CLOSE" if close else "OPEN"


def turn_stride(replan_steps):
    return 5 if replan_steps == 1 else 10 if replan_steps > 20 else replan_steps


class RolloutCapture:
    """Frame zero is the initial observation. Frame k follows k executed actions."""

    def __init__(self, path, benchmark, replan_steps):
        self.path = Path(path)
        self.tmp = self.path.with_suffix(".tmp.mp4")
        self.benchmark = benchmark
        self.replan_steps = replan_steps
        self.poses = []
        self.commands = []
        self.instruction = None
        self.estimated = False
        self.encoder = None

    def __enter__(self):
        return self

    def __call__(self, env, obs, action=None):
        frame, pose = _frame_pose(self.benchmark, env, obs)
        if pose is None:
            self.estimated = True
            pose = self.poses[-1].copy() if self.poses else np.zeros(7)
            if action is not None:
                pose[:3] += action[:3] * 100
                pose[3:6] += action[3:6]
        self.poses.append(pose)
        if action is not None:
            self.commands.append(_gripper(self.benchmark, action))
        h, w = frame.shape[:2]
        frame = np.ascontiguousarray(frame[:h - h % 2, :w - w % 2], dtype=np.uint8)
        if self.encoder is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.shape = frame.shape
            h, w, _ = self.shape
            self.encoder = subprocess.Popen([
                ffmpeg_executable(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{w}x{h}", "-r", "20", "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast",
                "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.tmp),
            ], stdin=subprocess.PIPE)
        if frame.shape != self.shape or frame.shape[-1] != 3:
            raise ValueError("Expected consistent RGB camera frames")
        self.encoder.stdin.write(frame)

    def __exit__(self, exc_type, exc, tb):
        if self.encoder is None:
            return
        try:
            with self.encoder:
                self.encoder.stdin.close()
            if exc_type is None:
                if self.encoder.returncode:
                    raise subprocess.CalledProcessError(self.encoder.returncode, self.encoder.args)
                os.replace(self.tmp, self.path)
        finally:
            self.tmp.unlink(missing_ok=True)

    def telemetry(self, record):
        n = record.env_steps
        if n < 1 or len(self.poses) != n + 1 or len(self.commands) != n:
            raise ValueError("Camera frames and rollout steps disagree")
        stride = turn_stride(self.replan_steps)
        timings = np.zeros(n)
        timings[::self.replan_steps] = record.query_latency_s
        turns = []
        for start in range(0, n, stride):
            stop = min(start + stride, n)
            after = self.poses[stop]
            delta = after - self.poses[start]
            # Crossings of ±π are small physical rotations.
            rpy = np.arctan2(np.sin(delta[3:6]), np.cos(delta[3:6]))
            turns.append({
                "turn": len(turns) + 1, "step_start": start, "step_end": stop - 1, "n_steps": stop - start,
                "latency_ms": round(float(timings[start:stop].sum()) * 1000, 2),
                "delta_xyz": delta[:3].round(2).tolist(), "delta_rpy": rpy.round(2).tolist(),
                "gripper_cmd": self.commands[stop - 1], "after": _pose_dict(after),
            })
        return {"success": record.status.value == "success", "total_steps": n, "turns": turns,
                "start_pose": _pose_dict(self.poses[0]), "pose_source": "actions" if self.estimated else "simulator"}
