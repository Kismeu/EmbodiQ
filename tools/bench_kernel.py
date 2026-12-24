"""One-command batch=1 real kernel benchmark for any CUDA device (datacenter or edge).

Usage:
    embodiq bench-kernel --checkpoint /path/to/ckpt --iters 40
    python tools/bench_kernel.py --checkpoint /path/to/ckpt --out results/kernel_bench_custom.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time


DATACENTER_PATTERNS = ('a100', 'a800', 'h100', 'h200', 'h800', 'b200', 'l40', 'v100')


def classify_hardware(device_name: str) -> str:
    low = device_name.lower()
    return 'datacenter_ref' if any(tag in low for tag in DATACENTER_PATTERNS) else 'edge'


def device_slug(device_name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', device_name.lower()).strip('_')[:40] or 'gpu'


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Benchmark real batch=1 quantization kernels on local CUDA GPU')
    ap.add_argument('--checkpoint', type=Path, default=Path('/workspace/emb_env/checkpoints/LIBERO-Long-Pro'))
    ap.add_argument('--model', default='vla_adapter', help='model family tag (default: vla_adapter)')
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--iters', type=int, default=40)
    ap.add_argument('--out', type=Path, default=None, help='output JSON path (auto-named under results/ if omitted)')
    args = ap.parse_args(argv)

    if args.model != 'vla_adapter':
        raise SystemExit(
            f'bench-kernel currently ships a built-in runner for vla_adapter only (got --model {args.model}). '
            'Add a model wrapper in tools/bench_kernel.py before benchmarking other architectures.'
        )

    import torch
    if not torch.cuda.is_available():
        raise SystemExit('No CUDA device detected. Run bench-kernel on a CUDA GPU (e.g. RTX 4090 / Jetson Orin / A800).')

    dev_name = torch.cuda.get_device_name(0)
    tier = classify_hardware(dev_name)
    out_path = args.out or (Path('results') / f'kernel_bench_{args.model}_{device_slug(dev_name)}.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Delegate measurement to existing proven VLA-Adapter kernel bench when available
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bench_vla_adapter_kernels as bvk
    bvk.CHECKPOINT = str(args.checkpoint)
    bvk.OUT_JSON = out_path
    bvk.OUT_MD = out_path.with_suffix('.md')
    t0 = time.perf_counter()
    bvk.main()
    doc = json.loads(out_path.read_text(encoding='utf-8'))
    doc['hardware_tier'] = tier
    doc['elapsed_s'] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[bench-kernel] saved {out_path} ({dev_name}, tier={tier})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
