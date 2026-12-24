"""Rebuild demo/demo-data.js from Python single-source leaderboard & reports."""
from __future__ import annotations

import json
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from embodiq.core.leaderboard import build_leaderboard, build_report
from embodiq.core.quant_doctor import run_quant_doctor


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    demo_path = root / "demo" / "demo-data.js"
    results_dir = root / "results"

    raw = demo_path.read_text(encoding="utf-8")
    m = re.search(r"window\.EMBODIQ_DEMO\s*=\s*", raw)
    data, _ = json.JSONDecoder().raw_decode(raw[m.end():])

    board = build_leaderboard(results_dir)
    data["leaderboard"] = board
    data["doctor"] = run_quant_doctor(results_dir)
    data["recipes"] = [
        {"id": p.stem, "name": p.name, "path": str(p), "n_layers": len(json.loads(p.read_text()).get("keep_bf16", [])),
         "budget": json.loads(p.read_text()).get("budget"), "source": json.loads(p.read_text()).get("source", "results")}
        for p in sorted(results_dir.glob("*keep*.json"))
    ]
    data["report_details"] = {
        r["report_id"]: build_report(r["report_id"], results_dir)
        for r in board["reports"]
    }

    demo_path.write_text(
        "window.EMBODIQ_DEMO = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"Updated {demo_path} with {len(board['entries'])} entries and {len(board['reports'])} reports")


if __name__ == "__main__":
    main()
