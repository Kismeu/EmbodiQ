"""Build a clean, single-source demo/demo-data.js directly from Python results/."""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from embodiq.benchmarks.registry import BENCHMARKS
from embodiq.pipeline import AVAILABLE, capabilities
from embodiq.core.leaderboard import BASELINE_REPORTS, build_leaderboard, build_report
from embodiq.core.quant_doctor import run_quant_doctor


def _video_replays(directory: Path) -> dict:
    """file:// can play local MP4s but cannot fetch WebGL scene binaries.
    Keep only the small action logs needed to sync the MP4 player in that mode.
    """
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    files = {'manifest.json': manifest}
    for sample in manifest['episodes']:
        doc = json.loads((directory / sample['file']).read_text(encoding='utf-8'))
        for track in doc['methods'].values():
            for key in ('frames', 'frame_steps', 'dynamic_geoms'):
                track.pop(key, None)
        files[sample['file']] = doc
    return files


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    demo_path = root / 'demo' / 'demo-data.js'
    results_dir = root / 'results'

    board = build_leaderboard(results_dir)
    ids = [r['report_id'] for r in board['reports']] + list(BASELINE_REPORTS)
    report_details = {rid: rep for rid in ids if (rep := build_report(rid, results_dir))}
    doctor_by_report = {rid: run_quant_doctor(results_dir, report_id=rid) for rid in report_details}
    recipes = []
    for p in sorted(results_dir.glob('*keep*.json')):
        doc = json.loads(p.read_text(encoding='utf-8'))
        if isinstance(doc, dict) and isinstance(doc.get('keep_bf16'), list):
            recipes.append({
                'id': p.stem,
                'name': p.name,
                'path': str(p.relative_to(root)),
                'n_layers': len(doc['keep_bf16']),
                'budget': doc.get('budget'),
                'kept_params': doc.get('kept_params'),
                'source': doc.get('source', 'results'),
            })

    data = {
        'read_only': True,
        'capabilities': {
            **capabilities(),
            'models': list(BASELINE_REPORTS.values()),
            'quant_methods': list(AVAILABLE),
            'benchmarks': sorted(BENCHMARKS),
            'suites': ['libero_10', 'libero_spatial', 'libero_object', 'libero_goal'],
            'default_gpu': 0,
        },
        'leaderboard': board,
        'video_replays': _video_replays(demo_path.parent / 'replays3d'),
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
    print(f'Built {demo_path}: {len(board["entries"])} entries, {len(report_details)} reports, {len(recipes)} recipes')


if __name__ == '__main__':
    main()
