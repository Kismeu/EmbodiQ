"""Shared discovery of published camera recordings and the bundled 3D showcase."""
from __future__ import annotations

import json
from pathlib import Path
import re

FEATURED_REPORT = "closed_loop_vla_adapter_long_n100_v1"
FEATURED_DIR = Path(__file__).resolve().parents[1] / "web/static/replays3d"
SCHEMA = "embodiq/replays_manifest/1"
REPORT_ID = re.compile(r"[A-Za-z0-9_-]{1,100}")
FILENAME = re.compile(r"[A-Za-z0-9_.-]{1,120}")


def replay_file(root, report_id, filename, *, video=False):
    """Allow only regular files in the two public locations. Never follow symlinks."""
    if not REPORT_ID.fullmatch(report_id) or not FILENAME.fullmatch(filename):
        return None
    if Path(filename).suffix != (".mp4" if video else ".json"):
        return None
    path = Path(root) / "replays"
    for part in (report_id, "videos", filename) if video else (report_id, filename):
        if path.is_symlink():
            return None
        path /= part
    return path if not path.is_symlink() and path.is_file() else None


def manifest_paths(root):
    folder = Path(root) / "replays"
    if folder.is_dir() and not folder.is_symlink():
        for directory in sorted(folder.iterdir()):
            path = replay_file(root, directory.name, "manifest.json")
            if path:
                yield path


def replay_manifest(root, report_id):
    featured = report_id == FEATURED_REPORT
    path = FEATURED_DIR / "manifest.json" if featured else replay_file(root, report_id, "manifest.json")
    if not path:
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("episodes"), list) or not doc["episodes"]:
        return None
    if featured:
        return dict(doc, report_id=report_id, model="VLA-Adapter", benchmark="LIBERO-Long",
                    quant_method="rtn_uniform", has_3d=True)
    if doc.get("schema") != SCHEMA or doc.get("report_id") != report_id or not doc.get("quant_method"):
        return None
    for ep in doc["episodes"]:
        if (not isinstance(ep, dict) or not isinstance(ep.get("task_id"), int)
                or not isinstance(ep.get("episode_idx"), int) or not ep.get("sample_id")
                or not isinstance(ep.get("file"), str) or not FILENAME.fullmatch(ep["file"])
                or not ep["file"].endswith(".json")):
            return None
        ep.setdefault("quant_method", doc["quant_method"])
    if doc.get("default_sample") not in [ep["sample_id"] for ep in doc["episodes"]]:
        return None
    return dict(doc, has_3d=False)
