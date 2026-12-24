"""Build a clean, single-source demo/demo-data.js directly from Python results/."""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from embodiq.core.leaderboard import build_leaderboard, build_report
from embodiq.core.quant_doctor import run_quant_doctor


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    demo_path = root / 'demo' / 'demo-data.js'
    results_dir = root / 'results'

    board = build_leaderboard(results_dir)
    report_details = {
        r['report_id']: build_report(r['report_id'], results_dir)
        for r in board['reports']
    }
    doctor_by_report = {
        r['report_id']: run_quant_doctor(results_dir, report_id=r['report_id'])
        for r in board['reports']
    }
    recipes = []
    for p in sorted(results_dir.glob('*keep*.json')):
        doc = json.loads(p.read_text(encoding='utf-8'))
        if isinstance(doc, dict) and isinstance(doc.get('keep_bf16'), list):
            recipes.append({
                'id': p.stem,
                'name': p.name,
                'path': str(p),
                'n_layers': len(doc['keep_bf16']),
                'budget': doc.get('budget'),
                'kept_params': doc.get('kept_params'),
                'source': doc.get('source', 'results'),
            })

    data = {
        'read_only': True,
        'capabilities': {
            'models': ['vla_adapter', 'openvla'],
            'methods': {'fp16': 'ready', 'rtn': 'ready', 'rtn_mixed': 'ready', 'gptq': 'ready', 'awq': 'ready', 'smoothquant': 'ready', 'fp8': 'ready'},
            'suites': ['libero_10', 'libero_spatial', 'libero_object', 'libero_goal'],
            'default_gpu': 0,
        },
        'leaderboard': board,
        'report_details': report_details,
        'doctor': run_quant_doctor(results_dir),
        'doctor_by_report': doctor_by_report,
        'recipes': recipes,
        'runs': [],
        'reports': {},
        'comparisons': {},
        'plugins': [],
    }

    demo_path.write_text(
        'window.EMBODIQ_DEMO = ' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n',
        encoding='utf-8',
    )
    print(f'Built clean {demo_path}: {len(board["entries"])} entries, {len(board["reports"])} reports, {len(recipes)} recipes')


if __name__ == '__main__':
    main()
