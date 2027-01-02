"""Local HTTP API, optionally shared through an authenticated HTTPS tunnel."""
from __future__ import annotations

import contextlib
import gzip
import importlib.util
import json
import os
import time
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from embodiq import pipeline as p
from embodiq.batch import BatchQueue, QUEUE_FILE
from embodiq.core.leaderboard import build_leaderboard, build_report, compare_report_methods, filter_leaderboard
from embodiq.core.quant_doctor import run_quant_doctor
from embodiq.core.replays import FEATURED_REPORT, manifest_paths, replay_file, replay_manifest
from embodiq.config import build_plan
from embodiq.pipeline_report import rollout_records, rollout_root
from embodiq.web.resources import GPUMemoryMonitor
from embodiq.web.access import public_origin
from embodiq.web.assets import AssetError, AssetStore, CHUNK_BYTES

STATIC = Path(__file__).parent / 'static'
ARTIFACTS = {'report.md': 'text/markdown; charset=utf-8', 'cells.csv': 'text/csv; charset=utf-8',
             'tradeoffs.png': 'image/png', 'tradeoffs.svg': 'image/svg+xml'}
EPISODE_LINE = re.compile(r'\] task (\d+) episode (\d+)/(\d+) status=')
SKIPPED_LINE = re.compile(r'\] task (\d+): already done, skipping')
# tools/generate_awq_reference.py: one capture pass over the calibration frames, then the search
CAPTURED_LINE = re.compile(r'captured (\d+)/(\d+)')
SEARCHED_LINE = re.compile(r'searched (\d+)/(\d+) groups')
# tools/layer_sensitivity.py: one pass per unit
UNITS_LINE = re.compile(r'(\d+)/(\d+) units \(')
LOG_SCAN_BYTES = 4 << 20


def stage_progress(job, plan_job, now=None):
    """What a running stage is doing, from its own log: loading the model or which episode.

    The evaluator prints "model loaded in Xs" once and one line per finished
    episode; tasks finished before a resume print "already done, skipping".
    """
    import time
    out = {'elapsed_s': (now or time.time()) - job['started'] if job.get('started') else None}
    # a rollout split over several GPUs has one log per GPU; progress is their sum
    logs = [Path(s['log']) for s in job.get('shards') or []] or [Path(job.get('log') or '')]
    text = ''
    for log in logs:
        if log.is_file():
            with log.open('rb') as f:
                size = f.seek(0, 2)
                f.seek(max(0, size - LOG_SCAN_BYTES))
                chunk = f.read().decode('utf-8', errors='replace')
            # a resumed stage appends to its log; count only the latest attempt, which
            # begins with the controller's {"command": ...} line (pipeline.run_child)
            start = chunk.rfind('{"command": ')
            text += (chunk[start:] if start >= 0 else chunk) + '\n'
    if len(logs) > 1:
        out['gpus'] = [s['gpu'] for s in job['shards']]
    if job.get('stage') == 'select':
        units = UNITS_LINE.findall(text)
        if 'reused ' in text or 'up to date' in text:
            out['state'] = 'reused'
        elif units:
            out.update(state='selecting', done=int(units[-1][0]), total=int(units[-1][1]))
        else:
            out['state'] = 'loading'
        return out
    if job.get('stage') == 'quantize':
        searched, captured = SEARCHED_LINE.findall(text), CAPTURED_LINE.findall(text)
        if 'reused ' in text or 'up to date' in text:
            out['state'] = 'reused'
        elif searched:
            out.update(state='searching', done=int(searched[-1][0]), total=int(searched[-1][1]))
        elif captured:
            out.update(state='calibrating', done=int(captured[-1][0]), total=int(captured[-1][1]))
        else:
            out['state'] = 'loading'
        return out
    if job.get('stage') != 'rollout' or plan_job is None:
        out['state'] = 'running'
        return out
    trials, tasks = plan_job['trials'], len(plan_job['task_ids'])
    episodes = EPISODE_LINE.findall(text)
    skipped = {t for t in SKIPPED_LINE.findall(text)}
    out.update(episodes_total=trials * tasks, tasks_total=tasks,
               # with several evaluators a task finished by one is "already done" for another
               episodes_done=len(skipped) * trials + sum(t not in skipped for t, _, _ in episodes),
               state='running' if episodes or skipped or 'model loaded in' in text else 'loading')
    if episodes:
        out['task'] = int(episodes[-1][0])
        out['tasks_started'] = len({t for t, _, _ in episodes} | skipped)
    return out


class StatCache:
    """Parsed files keyed by (path, size, mtime, inode): re-read only when the file changes.

    Result and attribution files are written once (atomically) and then read on
    every episode-list request; parsing hundreds of them per request is what made
    large runs slow. Bounded, least recently used first out.
    """

    def __init__(self, max_entries=8192):
        from collections import OrderedDict
        self.items, self.max_entries, self.mutex = OrderedDict(), max_entries, threading.Lock()

    def get(self, path, build):
        st = path.stat()
        key = (str(path), st.st_size, st.st_mtime_ns, st.st_ino)
        with self.mutex:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        value = build(path)
        with self.mutex:
            self.items[key] = value
            while len(self.items) > self.max_entries:
                self.items.popitem(last=False)
        return value


def _episode_index(path):
    """The compact per-episode fields the episode list needs from one result file."""
    d = p.read(path)
    return {'task_id': d['task_id'], 'task_description': d.get('task_description', ''),
            'episodes': [{'episode_idx': ep['episode_idx'], 'status': ep['status'], 'env_steps': ep.get('env_steps'),
                          'n_queries': ep.get('n_queries'), 'seed': ep.get('seed'),
                          'initial_state_id': (ep.get('aux') or {}).get('initial_state_id'),
                          'recording': (ep.get('aux') or {}).get('recording')} for ep in d['episodes']]}


FILES = StatCache()
PRUNED = 'recordings_pruned.json'
# what a cleanup removes: recordings of successful episodes; of everything except failures with
# a failure attribution (their recordings and the attribution's takeover/reference are kept); of all
PRUNE_SCOPES = ('success', 'keep_attributed', 'all')
EPISODE_PAGE = 200
EPISODE_PAGE_MAX = 1000
RECORDING_PATH = re.compile(r'episodes/[a-z0-9_]{1,40}/task[0-9]{1,3}/ep[0-9]{3,4}(_takeover[0-9]{4}|_reference)?\.(mp4|npz)')
EPISODE_STATUSES = {'success', 'timeout', 'policy_error', 'env_error'}
MAX_TRACE_POINTS = 1200
NAME_MAX = 60


def clean_name(value):
    """A display name: optional, single line, at most NAME_MAX characters."""
    if value is None:
        return ''
    if not isinstance(value, str):
        raise APIError(400, '评测名称需为文字')
    name = ' '.join(''.join(ch if ch.isprintable() else ' ' if ch.isspace() else '' for ch in value).split())
    if len(name) > NAME_MAX:
        raise APIError(400, f'评测名称最多 {NAME_MAX} 个字')
    return name
# Rough wall time per episode, from earlier unified runs on this server, rounded up; plus
# per-stage overhead (model load, environment set-up, resource bench). Only an estimate.
SECONDS_PER_EPISODE = {'vla_adapter': 6, 'fastwam': 10, 'openvla': 60}
STAGE_OVERHEAD_S = 120
MAX_GPUS = 16
RESCUE_EXPORT_TYPES = {'csv': 'text/csv; charset=utf-8', 'json': 'application/json; charset=utf-8'}
AWQ_GENERATE_S = 900
# one sensitivity pass per unit over 30 frames; a cached selection takes seconds
SELECT_S = {'vla_adapter': 2000, 'openvla': 2400, 'fastwam': 6000}  # one VLA-Adapter suite; a cached artifact takes seconds
LARGE_RUN = {'episodes': 2000, 'seconds': 2 * 3600}
RESCUE_JOB_KEY = re.compile(r'[a-z0-9_]{1,40}\.[a-z0-9_]{1,20}\.[a-z0-9_]{1,40}')
RESCUE_FILTERS = {'critical_point', 'recoverable_to_end', 'not_quantization_induced', 'any', 'none'}


class APIError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


def busy(path):
    try:
        with p.lock(path):
            return False
    except RuntimeError:
        return True


class Workbench:
    def __init__(self, config, runs_root):
        self.config = Path(config).resolve()
        self.root = Path(runs_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._results_root = p.ROOT / 'results'
        self._uploads_root = p.ROOT / 'uploads'
        self.token = secrets.token_urlsafe(32)
        self.mutex = threading.Lock()
        self._cache_lock = threading.Lock()
        self._board_cache = (None, None)
        self._report_cache = {}
        self.memory_monitor = GPUMemoryMonitor()
        self.assets = AssetStore(self.root.parent / 'uploads')

    def path(self, run_id):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', run_id):
            raise APIError(400, '运行编号无效')
        path = self.root / run_id
        if path.is_symlink() or path.resolve().parent != self.root or not (path / 'run.json').is_file():
            raise APIError(404, '找不到该运行')
        if p.read(path / 'run.json').get('schema') != p.SCHEMA:
            raise APIError(400, '仅支持统一自动评测运行')
        if p.read(path / 'plan.json')['config'].get('profile', 'formal') != 'formal':
            raise APIError(404, '该记录不属于正式评测')
        return path

    def capabilities(self):
        from embodiq.benchmarks.registry import BENCHMARKS
        from embodiq.quant.registry import METHODS
        cfg = p.prepare_config(self.config)
        caps = p.capabilities()
        baseline = p.ROOT / 'baselines/libero_quant_v1/baseline.json'
        baseline_methods = sorted({row.get('method') for row in json.loads(baseline.read_text()).get('rows', []) if row.get('method')}) if baseline.is_file() else []
        caps.update(models=list(cfg['models']), suites=cfg['benchmark']['suites'],
                    quant_methods=sorted(set(METHODS) | set(p.AVAILABLE)), benchmarks=sorted(BENCHMARKS),
                    baseline_available=baseline.is_file(), baseline_methods=baseline_methods,
                    csrf_token=self.token, default_gpu=0, runs_root=str(self.root),
                    uploads=self.assets.capabilities())
        for mid, spec in cfg.get('quantization', {}).items():
            if mid in p.AVAILABLE and not spec.get('enabled', True):
                caps['methods'][mid] = 'disabled'
        return caps

    @property
    def results_root(self):
        return self._results_root

    @property
    def batch(self):
        return BatchQueue(self.results_root)

    @property
    def uploads_root(self):
        return self._uploads_root

    def _display_path(self, path):
        try:
            return str(path.relative_to(p.ROOT))
        except ValueError:
            return str(path)

    def _results_sig(self, report_id=None):
        root = self.results_root
        if not root.exists():
            return ()
        paths = sorted(path for path in root.glob('*.json') if path.name != QUEUE_FILE)
        if report_id and report_id.startswith('closed_loop_'):
            # Rebuilding one replay can read hundreds of episode files. A different
            # batch job publishing its next method must not invalidate this report.
            paths = [path for path in paths if path.stem == report_id
                     or path.name.startswith('kernel_bench_') or path.name.endswith('_selector_v1.json')
                     or path.name == 'sample_videos_manifest.json']
            manifest = replay_file(root, report_id, 'manifest.json')
            if manifest:
                paths.append(manifest)
        else:
            paths.extend(manifest_paths(root))
            plat = root / 'platform'
            if plat.is_dir():
                paths.extend(sorted(plat.glob('*/report/report.json')))
        sig = []
        for path in paths:
            try:
                st = path.stat()
                sig.append((str(path), st.st_mtime_ns, st.st_size))
            except OSError:
                continue
        return tuple(sig)

    def _cached_board(self):
        sig = self._results_sig()
        with self._cache_lock:
            if self._board_cache[0] == sig and self._board_cache[1] is not None:
                return self._board_cache[1]
        board = build_leaderboard(self.results_root)
        with self._cache_lock:
            self._board_cache = (sig, board)
        return board

    def leaderboard(self, query=None):
        board = self._cached_board()
        if not query:
            return board
        def _g(k):
            v = query.get(k, [''])[0].strip()
            return v or None
        def _f(k):
            v = _g(k)
            return float(v) if v else None
        return filter_leaderboard(
            board,
            model=_g('model'),
            benchmark=_g('benchmark'),
            hardware=_g('hardware'),
            method=_g('method'),
            method_category=_g('method_category'),
            max_vram_mib=_f('max_vram_mib'),
            max_latency_ms=_f('max_latency_ms'),
            include_superseded=_g('include_superseded') in {'1', 'true', 'yes'},
            risk_limit=_f('risk_limit'),
        )

    def doctor_report(self, report_id=None):
        return run_quant_doctor(self.results_root, report_id=report_id)

    def replays(self):
        reports = {r['report_id']: r for r in self._cached_board()['reports']}
        ids = [FEATURED_REPORT, *(p.parent.name for p in manifest_paths(self.results_root)
                                  if p.parent.name != FEATURED_REPORT)]
        items = []
        for rid in ids:
            doc = replay_manifest(self.results_root, rid)
            if doc:
                info = reports.get(rid, {})
                doc.update({k: info[k] for k in ('model', 'benchmark') if k in info})
                items.append(doc)
        items.sort(key=lambda d: (d['report_id'] != FEATURED_REPORT,
                                  not reports.get(d['report_id'], {}).get('is_primary'),
                                  d.get('benchmark', ''), d.get('model', '')))
        return {'replays': items}

    def list_recipes(self):
        out = []
        roots = [self.results_root, self.uploads_root / 'recipes']
        for root in roots:
            if not root.exists():
                continue
            for path in sorted(root.glob('*.json')):
                try:
                    doc = json.loads(path.read_text(encoding='utf-8'))
                except Exception:
                    continue
                if isinstance(doc, dict) and isinstance(doc.get('keep_bf16'), list):
                    out.append({
                        'id': path.stem,
                        'name': path.name,
                        'path': str(path),
                        'n_layers': len(doc['keep_bf16']),
                        'budget': doc.get('budget'),
                        'kept_params': doc.get('kept_params'),
                        'source': doc.get('source', root.name),
                    })
        return {'recipes': out}

    def save_recipe(self, body):
        name = re.sub(r'[^a-zA-Z0-9._-]+', '_', str(body.get('name') or 'keep_bf16_custom')).strip('_')
        if not name.endswith('.json'):
            name += '.json'
        layers = body.get('keep_bf16') or []
        dest = self.uploads_root / 'recipes' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'schema': 'keep_bf16_v1',
            'keep_bf16': list(layers),
            'budget': body.get('budget'),
            'kept_params': body.get('kept_params'),
            'source': body.get('source') or 'web_selector',
        }
        dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        return {'id': dest.stem, 'name': dest.name, 'path': str(dest), 'n_layers': len(layers)}

    def report_detail(self, report_id):
        sig = self._results_sig(report_id)
        with self._cache_lock:
            cached = self._report_cache.get(report_id)
            if cached and cached[0] == sig:
                return cached[1]
        rep = build_report(report_id, self.results_root)
        if rep is None:
            raise APIError(404, f'未找到报告: {report_id}')
        with self._cache_lock:
            if self._report_cache.get(report_id) is cached:
                self._report_cache[report_id] = (sig, rep)
        return rep

    def report_compare(self, report_id, query):
        rep = self.report_detail(report_id)
        a = (query.get('a') or ['fp16'])[0].strip() or 'fp16'
        b = (query.get('b') or [''])[0].strip()
        if not b:
            non_base = [e['method_id'] for e in rep.get('entries', []) if not e.get('is_baseline')]
            b = non_base[0] if non_base else a
        lim_raw = (query.get('risk_limit') or ['0.05'])[0].strip()
        lim = float(lim_raw) if lim_raw else 0.05
        return compare_report_methods(rep, a, b, risk_limit=lim)

    def delete_report(self, report_id, body):
        import shutil
        import time
        if not isinstance(body, dict) or body.get('confirm') != report_id:
            raise APIError(400, '请确认要删除的报告编号')
        if '/' in report_id or '\\' in report_id or report_id.startswith('.') or f'{report_id.lower()}.json' == QUEUE_FILE:
            raise APIError(400, '非法报告编号')
        res = self.results_root
        json_path = res / f'{report_id}.json'
        if not json_path.exists():
            raise APIError(404, f'未找到报告: {report_id}')
        with self.mutex:
            trash = res / '.trash'
            trash.mkdir(exist_ok=True)
            stamp = time.strftime('%Y%m%d%H%M%S')
            for candidate in (json_path, res / f'{report_id}.md', res / report_id):
                if candidate.exists():
                    target = trash / candidate.name
                    if target.exists():
                        target = trash / f'{candidate.name}.{stamp}'
                    shutil.move(str(candidate), str(target))
        return {'report_id': report_id, 'deleted': True}

    def diagnostics(self):
        root = self.results_root
        return {'reports': [{'name': path.name, 'path': self._display_path(path),
                             'report': json.loads(path.read_text())}
                            for path in sorted(root.glob('*.json'))
                            if not path.name.startswith('.') and path.name != QUEUE_FILE]}

    def compare(self, body):
        from embodiq.core.compare import compare_sources
        fields = ('baseline_model', 'baseline_method', 'baseline_variant',
                  'variant_model', 'variant_method', 'variant_variant',
                  'max_n10_rate')
        kwargs = {key: body[key] for key in fields if key in body}
        return compare_sources(self._source(body['baseline']), self._source(body['variant']), **kwargs)

    def _source(self, value):
        path = Path(value)
        if not path.is_absolute():
            for root in (p.ROOT, self.uploads_root / 'episodes', self.results_root):
                candidate = root / path
                if candidate.exists():
                    return candidate
        return path

    def plugins(self, body):
        name, content = body['name'], body['content']
        path = Path(name).name
        suffix = Path(path).suffix.lower()
        if suffix == '.py':
            target = p.ROOT / 'plugins' / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding='utf-8')
            spec = importlib.util.spec_from_file_location(f'embodiq_plugin_{target.stem}', target)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            saved = target
        elif suffix == '.json':
            if path.lower() == QUEUE_FILE:
                raise APIError(400, '批量评测队列文件不能作为评测报告上传')
            saved = self.results_root / path
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(content, encoding='utf-8')
        elif suffix == '.jsonl':
            saved = self.uploads_root / 'episodes' / path
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(content, encoding='utf-8')
        else:
            raise APIError(400, '仅支持 .py、.json 和 .jsonl')
        return {'name': path, 'kind': suffix[1:], 'path': self._display_path(saved),
                'capabilities': self.capabilities()}

    def _is_internal_sidecar(self, name: str) -> bool:
        return (
            name.startswith('.')
            or name in {'sample_videos_manifest.json', QUEUE_FILE}
            or name.startswith('kernel_bench_')
            or '_keep_' in name
            or name.endswith('_selector_v1.json')
        )

    def _local_models_file(self) -> Path:
        return self.uploads_root / 'local_models.json'

    def _read_local_models(self) -> list[dict]:
        f = self._local_models_file()
        if not f.is_file():
            return []
        try:
            data = json.loads(f.read_text(encoding='utf-8'))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _inspect_model_dir(self, folder: Path, registered_paths: set[str]) -> dict | None:
        if not folder.is_dir() or folder.name.startswith('.'):
            return None
        files = {f.name for f in folder.iterdir() if f.is_file()}
        safetensors = [n for n in files if n.endswith('.safetensors')]
        pts = [n for n in files if Path(n).suffix in {'.pt', '.pth', '.ckpt'}]
        stats = [n for n in files if n.endswith(('dataset_statistics.json', 'dataset_stats.json', '_dataset_stats.json'))]
        if not (files & {'config.json'} or safetensors or pts):
            return None
        size_bytes = sum(f.stat().st_size for f in folder.iterdir() if f.is_file())
        family, ready, detail = 'custom', False, ''
        contract_files = []
        if 'config.json' in files:
            req = {'config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'dataset_statistics.json'}
            missing = sorted(req - files)
            tok_matches = sorted(files & {'tokenizer.json', 'tokenizer.model', 'vocab.json'})
            has_tok = bool(tok_matches)
            weights_matches = sorted(safetensors or pts)
            is_adapter = any('action_head' in n or 'proprio' in n for n in files) or 'pro' in folder.name.lower() or 'adapter' in folder.name.lower()
            family = 'vla_adapter' if is_adapter else 'openvla'
            contract_files = [
                {'pattern': 'config.json', 'role': '模型架构与超参数定义', 'required': True, 'ok': 'config.json' in files, 'found': ['config.json'] if 'config.json' in files else []},
                {'pattern': 'preprocessor_config.json', 'role': '视觉图像尺寸与归一化预处理', 'required': True, 'ok': 'preprocessor_config.json' in files, 'found': ['preprocessor_config.json'] if 'preprocessor_config.json' in files else []},
                {'pattern': 'tokenizer.model / tokenizer.json', 'role': '语言指令分词器与配置', 'required': True, 'ok': has_tok and 'tokenizer_config.json' in files, 'found': tok_matches},
                {'pattern': 'dataset_statistics.json', 'role': '7-DoF 动作反归一化均值与分位数', 'required': True, 'ok': 'dataset_statistics.json' in files, 'found': ['dataset_statistics.json'] if 'dataset_statistics.json' in files else []},
                {'pattern': '*.safetensors / *.pt', 'role': '模型主干与动作头权重分片', 'required': True, 'ok': bool(weights_matches), 'found': weights_matches[:6]},
            ]
            if not missing and has_tok and weights_matches:
                ready = True
                detail = f'结构完整（{len(weights_matches)} 个权重分片，含归一化与分词器）'
            else:
                lacks = missing + ([] if has_tok else ['tokenizer']) + ([] if weights_matches else ['权重分片'])
                detail = '缺少：' + '、'.join(lacks)
        elif pts and stats:
            family, ready = 'fastwam', True
            detail = f'FastWAM 权重与归一化文件齐全（{pts[0]}）'
            contract_files = [
                {'pattern': '*.pt / *.ckpt', 'role': 'FastWAM 策略与世界模型检查点', 'required': True, 'ok': True, 'found': sorted(pts)[:4]},
                {'pattern': 'dataset_stats.json', 'role': '动作与状态归一化统计', 'required': True, 'ok': True, 'found': sorted(stats)},
            ]
        else:
            detail = '检测到权重文件，但未匹配内置 config.json / dataset_statistics.json 标准结构'
            contract_files = [
                {'pattern': 'config.json', 'role': '模型架构与超参数定义', 'required': True, 'ok': False, 'found': []},
                {'pattern': 'dataset_statistics.json', 'role': '动作反归一化统计', 'required': True, 'ok': bool(stats), 'found': sorted(stats)},
                {'pattern': '*.safetensors / *.pt', 'role': '模型权重分片', 'required': True, 'ok': bool(safetensors or pts), 'found': sorted(safetensors or pts)[:4]},
            ]
        resolved = str(folder.resolve())
        return {
            'name': folder.name,
            'path': resolved,
            'family': family,
            'size_gib': round(size_bytes / (2 ** 30), 2),
            'ready': ready,
            'registered': resolved in registered_paths,
            'detail': detail,
            'files': contract_files,
            'all_files': sorted(files)[:24],
        }

    def scan_local_models(self, body):
        raw = str((body or {}).get('path') or '/workspace/emb_env/checkpoints').strip()
        target = Path(raw).expanduser()
        if not target.exists() or not target.is_dir():
            raise APIError(404, f'服务器目录不存在：{raw}')
        reg_paths = {row.get('path') for row in self._read_local_models()}
        items = []
        direct = self._inspect_model_dir(target, reg_paths)
        if direct and direct['ready']:
            items.append(direct)
        for sub in sorted(target.iterdir()):
            if sub.is_dir():
                info = self._inspect_model_dir(sub, reg_paths)
                if info:
                    items.append(info)
        return {'scanned_root': str(target.resolve()), 'items': items}

    def register_local_model(self, body):
        if not isinstance(body, dict) or not body.get('path'):
            raise APIError(400, '请提供服务器权重目录路径')
        folder = Path(str(body['path'])).expanduser()
        reg = self._read_local_models()
        reg_paths = {r.get('path') for r in reg}
        info = self._inspect_model_dir(folder, reg_paths)
        if not info or not info['ready']:
            raise APIError(400, f"目录未通过结构校验：{info['detail'] if info else '目录无效'}")
        if info['path'] not in reg_paths:
            reg.append({
                'name': str(body.get('name') or info['name']).strip()[:80],
                'path': info['path'],
                'family': info['family'],
                'size_gib': info['size_gib'],
            })
            f = self._local_models_file()
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding='utf-8')
        return {'registered': True, 'item': info}

    def plugin_listing(self):
        kind_map = {'.py': 'Python 插件 (.py)', '.json': '闭环结果报告 (.json)', '.jsonl': '回合轨迹 (.jsonl)'}
        items = []
        for row in self._read_local_models():
            items.append({
                'name': row['name'],
                'kind': f"本地模型权重 ({row.get('family', 'model')} · {row.get('size_gib', 0)} GiB)",
                'path': row['path'],
            })
        roots = ((p.ROOT / 'plugins', 'plugins'), (self.results_root, 'results'),
                 (self.uploads_root / 'episodes', 'uploads/episodes'))
        for root, label in roots:
            if not root.exists():
                continue
            for path in sorted(root.glob('*')):
                suf = path.suffix.lower()
                if suf not in kind_map:
                    continue
                if label == 'results' and self._is_internal_sidecar(path.name):
                    continue
                items.append({'name': path.name, 'kind': kind_map[suf], 'path': f'{label}/{path.name}'})
        return {'plugins': items}

    def selection(self, body):
        if not isinstance(body, dict) or set(body) - {'models', 'methods', 'suites', 'profile', 'gpu', 'gpus', 'wait_seconds', 'weights', 'record', 'name', 'recipe'}:
            raise APIError(400, '请求包含未知字段')
        for field in ('models', 'methods', 'suites'):
            value = body.get(field)
            if not isinstance(value, list) or not value or any(not isinstance(x, str) for x in value):
                raise APIError(400, f'{field} 必须是非空列表')
        if body.get('profile', 'formal') != 'formal':
            raise APIError(400, '仅支持正式评测')
        gpu, wait = body.get('gpu', 0), body.get('wait_seconds', 0)
        gpus = body.get('gpus', [gpu])  # several GPUs: stages run in parallel, rollouts split by task
        if (not isinstance(gpus, list) or not 1 <= len(gpus) <= MAX_GPUS or len(set(gpus)) != len(gpus)
                or any(type(g) is not int or not 0 <= g <= 255 for g in gpus)
                or type(wait) is not int or not 0 <= wait <= 86400):
            raise APIError(400, f'GPU 需为 1–{MAX_GPUS} 个不重复的 0–255 整数，等待秒数需为 0–86400 的整数')
        if body.get('record', 'off') not in p.RECORD_MODES:
            raise APIError(400, '诊断录制需为 off、failures 或 all')
        try:
            cfg = p.prepare_config(self.config, profile='formal', record=body.get('record', 'off'),
                                   **{k: body[k] for k in ('models', 'methods', 'suites')})
        except (ValueError, KeyError, TypeError) as exc:
            raise APIError(400, str(exc)) from exc
        self.assets.apply(cfg, body.get('weights', {}))
        if body.get('recipe'):
            cfg['recipe_keep_file'] = str(body['recipe'])
        return cfg, gpus, wait

    def preview(self, body):
        cfg, gpus, wait = self.selection(body)
        jobs = build_plan(cfg)
        resources = len(cfg['models']) * len(cfg['enabled_methods'])
        calibration_files = {Path(j['quant_calibration']) for j in jobs if j.get('quant_calibration')}
        missing_calibrations = sorted(p.name for p in calibration_files if not p.is_file())
        episodes = sum(len(j['task_ids']) * j['trials'] for j in jobs)
        quantize = sum(1 for j in jobs if j.get('artifact_generate'))
        select = [j for j in jobs if j.get('keep_generate')]
        # rollouts and AWQ generation spread over the GPUs; measurements run one at a time
        parallel = (sum(len(j['task_ids']) * j['trials'] * SECONDS_PER_EPISODE.get(j['model'], 30) for j in jobs)
                    + len(jobs) * STAGE_OVERHEAD_S + quantize * AWQ_GENERATE_S
                    + sum(SELECT_S.get(j['model'], 3000) for j in select))
        seconds = parallel / len(gpus) + resources * STAGE_OVERHEAD_S
        return {'profile': cfg['profile'], 'rollout_stages': len(jobs), 'resource_stages': resources,
                'quantize_stages': quantize, 'select_stages': len(select),
                'total_stages': len(jobs) + resources + quantize + len(select) + 1, 'episodes': episodes,
                'estimated_seconds': seconds, 'missing_calibrations': missing_calibrations,
                'large': episodes > LARGE_RUN['episodes'] or seconds > LARGE_RUN['seconds'],
                'gpu': gpus[0], 'gpus': gpus, 'wait_seconds': wait, 'record': cfg['record']}

    def start(self, path, gpus, wait, *, resume, accept_code_change=False):
        # Held by the spawned controller for its whole lifetime, including startup
        # before execute_pipeline acquires its own lock. Survives HTTP restarts.
        try:
            with p.lock(path / '.web-dispatch.lock') as dispatch:
                if busy(path / '.controller.lock'):
                    raise APIError(409, '该运行已有控制器或工作进程')
                if resume:
                    (path / 'STOP_REQUESTED').unlink(missing_ok=True)
                env = os.environ.copy()
                env['PYTHONPATH'] = str(p.ROOT / 'src') + os.pathsep + env.get('PYTHONPATH', '')
                env['PYTHONUNBUFFERED'] = '1'
                with (path / 'controller.log').open('a') as log:
                    proc = subprocess.Popen([sys.executable, '-m', 'embodiq.web.worker', str(path),
                                             ','.join(map(str, gpus)), str(wait),
                                             *(['accept-code-change'] if accept_code_change else [])], cwd=p.ROOT, env=env,
                                            stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True, pass_fds=(dispatch.fileno(),))
                # Reap children without making their lifetime depend on this server.
                threading.Thread(target=proc.wait, daemon=True).start()
        except RuntimeError as exc:
            raise APIError(409, '该运行已经启动，请刷新状态') from exc

    def create(self, body):
        cfg, gpus, wait = self.selection(body)
        name = clean_name(body.get('name'))
        with self.mutex:
            path, state = p.create_pipeline(cfg, self.root)
            if name:
                self._write_meta(path, name)
            self.start(path, gpus, wait, resume=False)
        return self.status(state['run_id'])

    # A display name lives beside the run, outside plan.json, whose digest the
    # run's integrity checks depend on; renaming must not invalidate a run.
    @staticmethod
    def _write_meta(path, name):
        from embodiq.runner import _atomic
        _atomic(path / 'meta.json', {'name': name})

    @staticmethod
    def _meta(path):
        try:
            return p.read(path / 'meta.json')
        except (OSError, ValueError):
            return {}

    def rename(self, run_id, body):
        path = self.path(run_id)
        if not isinstance(body, dict) or set(body) != {'name'}:
            raise APIError(400, '请求需包含 name')
        self._write_meta(path, clean_name(body['name']))
        return self.status(run_id)

    def delete(self, run_id, body):
        """Move a finished or stopped run to <runs root>/.trash; refused while anything runs in it."""
        import shutil
        import time
        path = self.path(run_id)
        if not isinstance(body, dict) or body.get('confirm') != run_id:
            raise APIError(400, '请确认要删除的评测编号')
        if busy(path / '.web-dispatch.lock') or busy(path / '.controller.lock'):
            raise APIError(409, '评测正在运行，请先停止后再删除')
        if any(busy(lock) for lock in (path / 'rescue_jobs').glob('*.lock')):
            raise APIError(409, '失败归因分析正在运行，请先停止后再删除')
        with self.mutex:
            trash = self.root / '.trash'
            trash.mkdir(exist_ok=True)
            target = trash / run_id
            if target.exists():
                target = trash / f'{run_id}.{time.strftime("%Y%m%d%H%M%S")}'
            shutil.move(str(path), str(target))
        return {'run_id': run_id, 'deleted': True, 'trash': str(target)}

    def status(self, run_id):
        path = self.path(run_id)
        state = p.read(path / 'run.json')
        plan = p.read(path / 'plan.json')
        active = busy(path / '.web-dispatch.lock') or busy(path / '.controller.lock')
        phase = state['phase']
        if active and phase in {'planned', 'stopped', 'blocked', 'failed', 'complete'}:
            phase = 'starting'
        elif not active and phase in {'running', 'preflight', 'waiting_for_gpu'}:
            phase = 'interrupted'
        cfg = plan['config']
        return {'run_id': run_id, 'name': self._meta(path).get('name', ''),
                'phase': phase, 'saved_phase': state['phase'], 'active': active,
                'created': state.get('created'), 'profile': cfg['profile'], 'gpu': state.get('gpu'), 'gpus': state.get('gpus') or ([state['gpu']] if state.get('gpu') is not None else []),
                'models': list(cfg['models']), 'methods': cfg['enabled_methods'],
                'weight_sources': [{'model': family, 'suite': suite, 'asset_id': asset_id,
                                    'name': cfg.get('uploaded_assets', {}).get(asset_id, {}).get('name', asset_id)}
                                   for family, suites in cfg.get('uploaded_weight_sources', {}).items()
                                   for suite, asset_id in suites.items()],
                'suites': cfg['benchmark']['suites'], 'reasons': state.get('reasons', []),
                'record': cfg.get('record', 'off'),
                'stop_requested': (path / 'STOP_REQUESTED').exists(),
                'completed': sum(j['status'] == 'complete' for j in state['jobs']),
                'total': len(state['jobs']),
                'preflight': state.get('preflight') if state['phase'] == 'preflight' else None,
                'jobs': [{**{k: j[k] for k in ('job_id', 'stage', 'status', 'attempts', 'error') if k in j},
                          **({'progress': stage_progress(j, self._plan_job(plan, j))} if j['status'] == 'running' and active else {})}
                         for j in state['jobs']]}

    @staticmethod
    def _plan_job(plan, stage):
        job = stage.get('job')
        if not job:
            return None
        return next((j for j in plan['jobs'] if (j['model'], j['quant'], j['suite']) == (job['model'], job['quant'], job['suite'])), None)

    def runs(self):
        rows, errors = [], []
        for path in sorted(self.root.iterdir(), reverse=True):
            if not path.is_dir() or path.is_symlink() or not (path / 'run.json').exists():
                continue
            try:
                if p.read(path / 'plan.json')['config'].get('profile', 'formal') != 'formal':
                    continue
                rows.append(self.status(path.name))
            except (APIError, OSError, ValueError, KeyError) as exc:
                errors.append({'run_id': path.name, 'error': str(exc)})
        return {'runs': rows, 'errors': errors}

    def cancel(self, run_id):
        with self.mutex:
            return p.request_stop(self.path(run_id))

    def resume(self, run_id, body):
        if not isinstance(body, dict) or set(body) - {'gpu', 'gpus', 'wait_seconds', 'accept_code_change'}:
            raise APIError(400, '续跑仅允许指定 GPU、等待秒数和是否使用新代码')
        accept = body.pop('accept_code_change', False)
        if not isinstance(accept, bool):
            raise APIError(400, 'accept_code_change 需为 true 或 false')
        path = self.path(run_id)
        cfg = p.read(path / 'plan.json')['config']
        _, gpus, wait = self.selection(dict(models=list(cfg['models']), methods=cfg['enabled_methods'],
                                           suites=cfg['benchmark']['suites'], profile=cfg['profile'], **body))
        with self.mutex:
            self.start(path, gpus, wait, resume=True, accept_code_change=accept)
        return self.status(run_id)

    def logs(self, run_id, stage=None):
        root = self.path(run_id)
        path = root / 'controller.log'
        if stage:
            if stage not in {j['job_id'] for j in p.read(root / 'run.json')['jobs']}:
                raise APIError(404, '找不到该阶段')
            path = root / 'logs' / f'{stage}.log'
        if path.resolve().is_relative_to(root) is False:
            raise APIError(400, '日志路径无效')
        if not path.exists():
            return {'text': '', 'truncated': False}
        with path.open('rb') as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - 65536))
            return {'text': stream.read(65536).decode('utf-8', errors='replace'), 'truncated': size > 65536}

    # -- episodes: browse outcomes and replay recorded failures -----------------
    def _job(self, root, model, method, suite):
        plan = p.read(root / 'plan.json')
        job = next((j for j in plan['jobs'] if (j['model'], j['quant'], j['suite']) == (model, method, suite)), None)
        if job is None:
            raise APIError(404, '该运行不包含此模型、方法与任务集合')
        return job

    def episodes(self, run_id, query):
        """Every finished episode of the run, filterable; results are read as written."""
        root = self.path(run_id)
        filters = {k: query[k][0] for k in ('model', 'method', 'suite', 'status') if k in query}
        if set(query) - {'model', 'method', 'suite', 'status', 'recorded', 'rescue', 'offset', 'limit'} or any(len(v) != 1 for v in query.values()):
            raise APIError(400, '筛选参数无效')
        try:
            offset, limit = int(query.get('offset', ['0'])[0]), int(query.get('limit', [str(EPISODE_PAGE)])[0])
        except ValueError:
            raise APIError(400, '分页参数无效') from None
        if offset < 0 or not 1 <= limit <= EPISODE_PAGE_MAX:
            raise APIError(400, f'分页参数无效（每页 1–{EPISODE_PAGE_MAX} 条）')
        if 'status' in filters and filters['status'] not in EPISODE_STATUSES | {'failed'}:
            raise APIError(400, '回合状态无效')
        rescue_filter = query.get('rescue', [None])[0]
        if rescue_filter is not None and rescue_filter not in RESCUE_FILTERS:
            raise APIError(400, '归因结论筛选无效')
        recorded_only = query.get('recorded', ['0'])[0] == '1'
        rows, counts, pruned = [], [], self._pruned(root)
        for job in p.read(root / 'plan.json')['jobs']:
            if any(filters.get(k) not in (None, job[j]) for k, j in (('model', 'model'), ('method', 'quant'), ('suite', 'suite'))):
                continue
            base = rollout_root(root, job)
            # outcome counts for this model x method x suite, independent of status/recording/rescue filters,
            # so an empty filtered list can be told apart from "nothing failed"
            count = {'model': job['model'], 'method': job['quant'], 'suite': job['suite'],
                     'total': 0, 'success': 0, 'failed': 0, 'invalid': 0, 'failed_recorded': 0}
            counts.append(count)
            for path in rollout_records(root, job):
                d = FILES.get(path, _episode_index)
                for ep in d['episodes']:
                    status = ep['status']
                    cleaned = (job['model'], job['quant'], job['suite'], d['task_id'], ep['episode_idx']) in pruned
                    recorded_ep = bool(ep['recording']) and not cleaned
                    count['total'] += 1
                    if status == 'success':
                        count['success'] += 1
                    elif status == 'env_error':
                        count['invalid'] += 1
                    else:
                        count['failed'] += 1
                        count['failed_recorded'] += recorded_ep
                    if 'status' in filters and not (status == filters['status'] or (filters['status'] == 'failed' and status != 'success')):
                        continue
                    recording = None if cleaned else ep['recording']
                    if recorded_only and not recording:
                        continue
                    rescue = (self._rescue_for(base, job['suite'], d['task_id'], ep['episode_idx'], recording)
                              if status != 'success' else None)
                    category = rescue and rescue.get('category')
                    if rescue_filter and not (category == rescue_filter or (rescue_filter == 'any' and category)
                                              or (rescue_filter == 'none' and not category)):
                        continue
                    rows.append({
                                 'rescue': {k: rescue.get(k) for k in ('category', 't_star', 't_lost')} if rescue else None,'model': job['model'], 'method': job['quant'], 'suite': job['suite'],
                                 'task_id': d['task_id'], 'task_description': d.get('task_description', ''),
                                 'episode_idx': ep['episode_idx'], 'status': status, 'env_steps': ep.get('env_steps'),
                                 'n_queries': ep.get('n_queries'), 'seed': ep.get('seed'),
                                 'initial_state_id': ep.get('initial_state_id'),
                                 'recorded': bool(recording), 'has_video': bool(recording and recording.get('video')),
                                 'recording_cleaned': cleaned})
        rows.sort(key=lambda r: (r['model'], r['suite'], r['task_id'], r['episode_idx'], r['method']))
        return {'run_id': run_id, 'record': p.read(root / 'plan.json')['config'].get('record', 'off'),
                'n': len(rows), 'offset': offset, 'limit': limit, 'episodes': rows[offset:offset + limit],
                'counts': counts}

    @staticmethod
    def _pruned(root):
        """Episodes whose recordings were cleaned up: {(model, method, suite, task, episode)}."""
        path = root / PRUNED
        if not path.is_file():
            return set()
        return FILES.get(path, lambda f: {tuple(k) for c in p.read(f)['cleanups'] for k in c['episodes']})

    def _recorded_episodes(self, root):
        """Every episode with a recording: (key, status, files) where files includes the
        attribution's takeover/reference recordings, relative to the rollout directory."""
        pruned = self._pruned(root)
        for job in p.read(root / 'plan.json')['jobs']:
            base = rollout_root(root, job)
            for path in rollout_records(root, job):
                d = FILES.get(path, _episode_index)
                for ep in d['episodes']:
                    rec = ep['recording']
                    key = (job['model'], job['quant'], job['suite'], d['task_id'], ep['episode_idx'])
                    if not rec or key in pruned:
                        continue
                    files = [rec.get('video'), rec.get('trace')]
                    rescue = (self._rescue_for(base, job['suite'], d['task_id'], ep['episode_idx'], rec)
                              if ep['status'] != 'success' else None)
                    for extra in ('branch', 'reference'):
                        r = (rescue or {}).get(extra) or {}
                        files += [r.get('video'), r.get('trace')]
                    paths = []
                    for f in filter(None, files):
                        target = base / f
                        if (RECORDING_PATH.fullmatch(f) and not target.is_symlink() and target.is_file()
                                and target.resolve().is_relative_to(base.resolve())):
                            paths.append(target)
                    yield key, ep['status'], rescue is not None, paths

    def recording_usage(self, run_id):
        """Disk used by recordings, by kind of episode, and what was already cleaned up."""
        root = self.path(run_id)
        usage = {k: {'episodes': 0, 'bytes': 0} for k in ('success', 'failed_attributed', 'failed_other')}
        for _, status, attributed, paths in self._recorded_episodes(root):
            kind = 'success' if status == 'success' else 'failed_attributed' if attributed else 'failed_other'
            usage[kind]['episodes'] += 1
            usage[kind]['bytes'] += sum(f.stat().st_size for f in paths)
        cleanups = p.read(root / PRUNED)['cleanups'] if (root / PRUNED).is_file() else []
        return {'run_id': run_id, 'usage': usage, 'total_bytes': sum(u['bytes'] for u in usage.values()),
                'cleanups': [{k: c[k] for k in ('at', 'scope', 'bytes')} | {'episodes': len(c['episodes'])}
                             for c in cleanups]}

    def prune_recordings(self, run_id, body):
        """Delete recordings (videos and traces) of a finished run; results and attributions stay."""
        root = self.path(run_id)
        if not isinstance(body, dict) or set(body) - {'scope', 'confirm'} or body.get('scope') not in PRUNE_SCOPES:
            raise APIError(400, '清理范围无效')
        if body.get('confirm') != run_id:
            raise APIError(400, '请确认要清理的评测编号')
        with self.mutex:
            if busy(root / '.web-dispatch.lock') or busy(root / '.controller.lock'):
                raise APIError(409, '评测正在运行，请先停止后再清理录制')
            if any(busy(lock) for lock in (root / 'rescue_jobs').glob('*.lock')):
                raise APIError(409, '失败归因分析正在运行，请结束后再清理录制')
            scope, removed, freed = body['scope'], [], 0
            for key, status, attributed, paths in list(self._recorded_episodes(root)):
                if scope == 'success' and status != 'success' or scope == 'keep_attributed' and attributed:
                    continue
                for f in paths:
                    freed += f.stat().st_size
                    f.unlink()
                removed.append(list(key))
            if not removed:
                return {'removed_episodes': 0, 'freed_bytes': 0, **self.recording_usage(run_id)}
            doc = p.read(root / PRUNED) if (root / PRUNED).is_file() else {'schema': 'embodiq/recordings-pruned/1', 'cleanups': []}
            doc['cleanups'].append({'at': time.strftime('%FT%T%z'), 'scope': scope, 'bytes': freed, 'episodes': removed})
            p._atomic(root / PRUNED, doc)
        return {'removed_episodes': len(removed), 'freed_bytes': freed, **self.recording_usage(run_id)}

    def _rescues(self, root):
        """Per quantized job: recorded failures (task ids) and their attribution records."""
        for job in p.read(root / 'plan.json')['jobs']:
            if job['quant'] == 'fp16':
                continue
            base = rollout_root(root, job)
            failed, analysed, pruned = [], [], self._pruned(root)
            for path in rollout_records(root, job):
                d = p.read(path)
                for ep in d['episodes']:
                    recording = (ep.get('aux') or {}).get('recording')
                    if ep['status'] in ('success', 'env_error') or not recording:
                        continue
                    rescue = self._rescue_for(base, job['suite'], d['task_id'], ep['episode_idx'], recording)
                    key = (job['model'], job['quant'], job['suite'], d['task_id'], ep['episode_idx'])
                    if rescue is None and key in pruned:
                        continue  # recording cleaned up before it was analysed: can no longer be
                    failed.append(d['task_id'])
                    if rescue is not None:  # the result file, not the record, says which episode it is
                        analysed.append({**rescue, 'suite': job['suite'], 'task_id': d['task_id'], 'episode_idx': ep['episode_idx']})
            if failed:
                yield job, failed, analysed

    def rescue_summary(self, run_id):
        """Differential-rescue statistics per model x method x suite (core.rescue.summarize).

        Counts recorded failures alongside analysed ones, so an unfinished analysis
        is visible rather than read as a complete one. ``by_task`` and
        ``t_star_fractions`` feed the charts.
        """
        from embodiq.core.rescue import summarize
        groups = []
        for job, failed, analysed in self._rescues(self.path(run_id)):
            stats = summarize(analysed)['by_suite'].get(job['suite'], {}) if analysed else {}
            by_task = {t: {'failures': failed.count(t), 'analysed': 0, 'critical_point': 0} for t in sorted(set(failed))}
            for r in analysed:
                by_task[r['task_id']]['analysed'] += 1
                by_task[r['task_id']]['critical_point'] += r['category'] == 'critical_point'
            groups.append({'model': job['model'], 'method': job['quant'], 'suite': job['suite'],
                           'recorded_failures': len(failed), 'analysed': len(analysed), **stats,
                           'by_task': [{'task_id': t, **v} for t, v in by_task.items()],
                           't_star_fractions': sorted(r['t_star'] / r['episode_steps'] for r in analysed
                                                      if r['category'] == 'critical_point' and r['episode_steps'])})
        return {'run_id': run_id, 'groups': groups}

    # -- several runs side by side ----------------------------------------------
    def _variant(self, plan, method):
        """What distinguishes rows of one method across runs (rtn_mixed: its budget; the int4 kernel)."""
        q = plan['config']['quantization'].get(method, {})
        parts = []
        if method == 'rtn_mixed':
            parts.append(f"{q.get('budget', 0.02):g}")
        if method != 'fp16' and q.get('kernel', 'tinygemm') != 'tinygemm':
            parts.append(q['kernel'])
        return '/'.join(parts)

    def _outcomes(self, root, plan, model, method, suite):
        job = next(j for j in plan['jobs'] if (j['model'], j['quant'], j['suite']) == (model, method, suite))
        out = {}
        for path in rollout_records(root, job):
            d = FILES.get(path, _episode_index)
            for ep in d['episodes']:
                if ep['status'] != 'env_error':
                    out[(d['task_id'], ep['episode_idx'])] = ep['status'] == 'success'
        return out

    def summary(self, run_ids):
        """Completed runs merged into one table: success per model x method x suite, paired with FP16.

        Only reports that pass the run's own integrity check are used. A cell present in
        several runs is a conflict: the first selected run is used and the others listed.
        The FP16 pairing is episode by episode (same seeds and initial states) with McNemar.
        """
        from embodiq.core.protocol import mcnemar_delta
        if not run_ids or len(run_ids) > 50 or len(set(run_ids)) != len(run_ids):
            raise APIError(400, '请选择 1–50 个不重复的实验')
        cells, sources, skipped, conflicts = {}, {}, [], []
        for run_id in run_ids:
            try:
                doc = self.report(run_id)
            except APIError as exc:
                skipped.append({'run_id': run_id, 'reason': exc.message})
                continue
            root = self.path(run_id)
            plan = p.read(root / 'plan.json')
            for c in doc['cells']:
                key = (c['model'], c['method'], self._variant(plan, c['method']), c['suite'])
                if key in cells:
                    conflicts.append({'model': key[0], 'method': key[1], 'variant': key[2], 'suite': key[3],
                                      'used': cells[key]['run_id'], 'ignored': run_id})
                    continue
                cells[key] = {**{k: c.get(k) for k in ('n_episodes', 'n_success', 'success_rate', 'query_ms',
                                                       'steady_nvml_gib', 'bits_per_param_in_scope',
                                                       'action_mean_abs_err')}, 'run_id': run_id}
                sources[key] = (root, plan)
        rows = {}
        for (model, method, variant, suite), cell in cells.items():
            row = rows.setdefault((model, method, variant), {'model': model, 'method': method, 'variant': variant,
                                                              'suites': {}})
            base_key = (model, 'fp16', '', suite)
            if method != 'fp16' and base_key in cells:
                a = self._outcomes(*sources[base_key], model, 'fp16', suite)
                b = self._outcomes(*sources[(model, method, variant, suite)], model, method, suite)
                keys = sorted(set(a) & set(b))
                if keys:
                    test = mcnemar_delta([(a[k], b[k]) for k in keys])
                    cell.update(paired_n=len(keys), delta_pts=test['delta_pts'], p_value=test['p_value'])
            row['suites'][suite] = cell
        order = {'fp16': 0, 'rtn': 1, 'rtn_mixed': 2, 'awq': 3, 'hsa': 4}
        out = []
        for row in sorted(rows.values(), key=lambda r: (r['model'], order.get(r['method'], 9), r['variant'])):
            got = row['suites']
            if len(got) == 4 and all(c.get('success_rate') is not None for c in got.values()):
                row['four_suite_mean'] = sum(c['success_rate'] for c in got.values()) / 4
                if all('delta_pts' in c for c in got.values()):
                    row['four_suite_delta_pts'] = sum(c['delta_pts'] for c in got.values()) / 4
            out.append(row)
        names = {r['run_id']: r.get('name') or '' for r in self.runs()['runs']}
        return {'runs': [{'run_id': r, 'name': names.get(r, '')} for r in run_ids], 'rows': out,
                'conflicts': conflicts, 'skipped': skipped}

    def rescue_export(self, run_id, fmt):
        """One row per analysed failure (CSV), or the rows plus the summary (JSON)."""
        rows = []
        for job, _, analysed in self._rescues(self.path(run_id)):
            for r in sorted(analysed, key=lambda r: (r['task_id'], r['episode_idx'])):
                d = r.get('diagnosis') or {}
                ref = d.get('action_vs_reference') or {}
                rows.append({
                    'model': job['model'], 'method': job['quant'], 'suite': job['suite'],
                    'task_id': r['task_id'], 'task_description': r.get('task_description'),
                    'episode_idx': r['episode_idx'], 'episode_status': r.get('episode_status'),
                    'episode_steps': r.get('episode_steps'), 'category': r['category'],
                    't_star': r.get('t_star'), 't_lost': r.get('t_lost'),
                    't_star_fraction': (r['t_star'] / r['episode_steps']
                                        if r.get('t_star') is not None and r.get('episode_steps') else None),
                    'transient_windows': len(r.get('transient') or []), 'first_loss': r.get('first_loss'),
                    'phase': d.get('phase'), 'gripper_flip': d.get('gripper_flip'),
                    'action_mean_abs_err': ref.get('mean_abs_err'), 'action_mean_cos': ref.get('mean_cos'),
                    'gripper_agreement': ref.get('gripper_agreement'), 'takeovers': len(r.get('tried') or []),
                    'search_mode': r.get('mode'), 'seconds': r.get('seconds')})
        if fmt == 'json':
            doc = {'schema': 'embodiq/rescue-export/1', 'run_id': run_id,
                   'summary': self.rescue_summary(run_id)['groups'], 'episodes': rows}
            return json.dumps(doc, ensure_ascii=False, indent=1).encode()
        import csv
        import io
        buf = io.StringIO()
        fields = list(rows[0]) if rows else ['model', 'method', 'suite', 'task_id', 'episode_idx', 'category']
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        return ('\ufeff' + buf.getvalue()).encode()  # BOM: Excel opens UTF-8 Chinese text correctly

    # -- running a rescue analysis from the workbench ---------------------------
    def rescue_start(self, run_id, body):
        from embodiq.web.rescue_worker import job_paths
        root = self.path(run_id)
        if not isinstance(body, dict) or set(body) - {'model', 'method', 'suite', 'gpu', 'mode', 'record_branch'}:
            raise APIError(400, '请求包含未知字段')
        gpu, mode = body.get('gpu', 0), body.get('mode', 'backward')
        if type(gpu) is not int or not 0 <= gpu <= 255:
            raise APIError(400, '显卡编号需为 0–255 的整数')
        if mode not in ('backward', 'scan') or not isinstance(body.get('record_branch', False), bool):
            raise APIError(400, '搜索方式或录制选项无效')
        plan = p.read(root / 'plan.json')
        if plan['config'].get('record', 'off') == 'off':
            raise APIError(409, '该实验未开启诊断录制，无法做差分测试')
        if body.get('method') == 'fp16':
            raise APIError(400, '差分测试针对量化方法；原始精度是参照模型')
        self._job(root, body.get('model'), body.get('method'), body.get('suite'))
        if busy(root / '.web-dispatch.lock') or busy(root / '.controller.lock') or p.read(root / 'run.json')['phase'] != 'complete':
            raise APIError(409, '评测完成后才能做差分测试')
        # attribution loads only the FP16 reference: it may share a GPU that has room for it
        need = p.GPU_NEED_GIB.get(body['model'], 20)
        if p.gpu_processes(gpu) and p.gpu_free_gib(gpu) < need:
            raise APIError(409, f'显卡 {gpu} 剩余显存不足 {need} GiB，请选择其他显卡')
        key = f"{body['model']}.{body['method']}.{body['suite']}"
        paths = job_paths(root, key)
        paths['lock'].parent.mkdir(exist_ok=True)
        if busy(paths['lock']):
            raise APIError(409, '该组合的差分测试正在运行')
        paths['stop'].unlink(missing_ok=True)
        env = os.environ.copy()
        env['PYTHONPATH'] = str(p.ROOT / 'src') + os.pathsep + env.get('PYTHONPATH', '')
        env['PYTHONUNBUFFERED'] = '1'
        with paths['log'].open('w') as log:
            proc = subprocess.Popen([sys.executable, '-m', 'embodiq.web.rescue_worker', str(root), body['model'],
                                     body['method'], body['suite'], str(gpu), mode,
                                     '1' if body.get('record_branch') else '0'],
                                    cwd=p.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        threading.Thread(target=proc.wait, daemon=True).start()
        return {'key': key, 'status': 'starting', 'gpu': gpu, 'mode': mode}

    def rescue_jobs(self, run_id):
        from embodiq.web.rescue_worker import job_paths
        root = self.path(run_id)
        jobs = []
        for path in sorted((root / 'rescue_jobs').glob('*.json')):
            key = path.name[:-len('.json')]
            if not RESCUE_JOB_KEY.fullmatch(key):
                continue
            state = p.read(path)
            paths = job_paths(root, key)
            if state.get('status') == 'running' and not busy(paths['lock']):
                state['status'] = 'stopped' if paths['stop'].exists() else 'interrupted'
            jobs.append({'key': key, **{k: state.get(k) for k in ('model', 'method', 'suite', 'gpu', 'mode', 'record_branch',
                                                                    'status', 'started', 'finished', 'returncode')}})
        return {'jobs': jobs}

    def _rescue_job(self, run_id, key):
        from embodiq.web.rescue_worker import job_paths
        if not RESCUE_JOB_KEY.fullmatch(key):
            raise APIError(400, '任务编号无效')
        root = self.path(run_id)
        paths = job_paths(root, key)
        if not paths['json'].is_file() and not paths['log'].is_file():
            raise APIError(404, '找不到该差分测试任务')
        return paths

    def rescue_log(self, run_id, key):
        path = self._rescue_job(run_id, key)['log']
        if not path.is_file():
            return {'text': '', 'truncated': False}
        with path.open('rb') as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - 65536))
            return {'text': stream.read(65536).decode('utf-8', errors='replace'), 'truncated': size > 65536}

    def rescue_cancel(self, run_id, key):
        import signal
        paths = self._rescue_job(run_id, key)
        state = p.read(paths['json']) if paths['json'].is_file() else {}
        if state.get('status') != 'running' or not busy(paths['lock']) or not state.get('pid'):
            raise APIError(409, '该任务未在运行')
        paths['stop'].touch()
        try:
            os.killpg(int(state['pid']), signal.SIGTERM)  # the worker leads its own session
        except ProcessLookupError as exc:
            raise APIError(409, '该任务已结束') from exc
        return {'key': key, 'status': 'stopping'}

    @staticmethod
    def _rescue_for(base, suite, task, ep, recording):
        """The differential-rescue result for this episode; None if absent or made from another trace."""
        path = base / 'rescue' / suite / f'task{task}_ep{ep}.json'
        if not recording or path.is_symlink() or not path.is_file():
            return None
        rescue = FILES.get(path, p.read)
        if rescue.get('source', {}).get('trace_sha256') != recording.get('trace_sha256'):
            return None
        return rescue

    def _recording(self, run_id, model, method, suite, task, ep, kind, *, source=None):
        """A recording of this episode: its own (source None), or the failure attribution's
        takeover at t* ('branch') or full reference episode ('reference')."""
        root = self.path(run_id)
        job = self._job(root, model, method, suite)
        base = rollout_root(root, job)
        files = [f for f in rollout_records(root, job) if f.name.endswith(f'_task{task}_results.json')]
        if len(files) != 1:
            raise APIError(404, '找不到该任务的结果')
        d = p.read(files[0])
        entry = next((e for e in d['episodes'] if e['episode_idx'] == ep), None)
        if entry is None:
            raise APIError(404, '找不到该回合')
        recording = (entry.get('aux') or {}).get('recording')
        if (model, method, suite, task, ep) in self._pruned(root):
            raise APIError(410, '该回合的录制已清理')
        rescue = self._rescue_for(base, suite, task, ep, recording)
        if source:
            recording = rescue and rescue.get(source)
        rel = recording and recording.get(kind)
        if not rel:
            raise APIError(404, '该回合没有录制')
        if not RECORDING_PATH.fullmatch(rel):
            raise APIError(400, '录制路径无效')
        target = base / rel
        if target.is_symlink() or not target.resolve().is_relative_to(base.resolve()) or not target.is_file():
            raise APIError(404, '录制文件不存在')
        if p.digest(target) != recording.get(f'{kind}_sha256'):
            raise APIError(409, '录制文件已变更')
        return d, entry, recording, target, rescue

    @staticmethod
    def _trace_summary(trace, recording):
        import numpy as np
        with np.load(trace, allow_pickle=False) as z:
            actions = z['actions']
            query_t, latency, num_valid = z['query_t'], z['query_latency_s'], z['num_valid']
        stride = max(1, -(-len(actions) // MAX_TRACE_POINTS))
        gripper = np.sign(actions[:, 6]) if len(actions) else actions
        flips = [int(i) for i in np.nonzero(np.diff(gripper))[0] + 1] if len(actions) > 1 else []
        return {'fps': recording.get('fps'), 'has_video': bool(recording.get('video')),
                'stride': stride, 'actions': actions[::stride].round(5).tolist(),
                'gripper_flips': flips, 'query_t': query_t.tolist(),
                'query_ms': (latency * 1000).round(3).tolist(), 'num_valid': num_valid.tolist()}

    def episode_reference(self, run_id, model, method, suite, task, ep):
        """The reference model's full episode recorded by the failure attribution, shaped like episode()."""
        d, entry, recording, trace, _ = self._recording(run_id, model, method, suite, task, ep, 'trace', source='reference')
        return {'model': model, 'method': 'fp16', 'suite': suite, 'task_id': task, 'episode_idx': ep,
                'source': 'reference', 'status': recording.get('status'), 'env_steps': recording.get('env_steps'),
                'seed': entry.get('seed'), **self._trace_summary(trace, recording)}

    def episode(self, run_id, model, method, suite, task, ep):
        d, entry, recording, trace, rescue = self._recording(run_id, model, method, suite, task, ep, 'trace')
        summary = self._trace_summary(trace, recording)
        if rescue is not None:
            diagnosis = rescue.get('diagnosis') or {}
            rescue = {**{k: rescue.get(k) for k in ('category', 't_star', 't_lost', 'mode', 'tried', 'transient')},
                      'phase': diagnosis.get('phase'), 'gripper_flip': diagnosis.get('gripper_flip'),
                      'action_vs_reference': diagnosis.get('action_vs_reference'),
                      'has_branch_video': bool((rescue.get('branch') or {}).get('video')),
                      'branch_steps': (rescue.get('branch') or {}).get('env_steps'),
                      'branch_status': (rescue.get('branch') or {}).get('status'),
                      'has_reference': bool((rescue.get('reference') or {}).get('trace'))}
        return {'model': model, 'method': method, 'suite': suite, 'task_id': task, 'episode_idx': ep,
                'rescue': rescue,
                'task_description': d.get('task_description', ''), 'status': entry['status'],
                'env_steps': entry.get('env_steps'), 'seed': entry.get('seed'), 'error': entry.get('error'),
                **summary}

    def episode_video(self, run_id, model, method, suite, task, ep, *, source=None):
        return self._recording(run_id, model, method, suite, task, ep, 'video', source=source)[3]

    def report(self, run_id, artifact=None):
        root = self.path(run_id)
        if busy(root / '.web-dispatch.lock'):
            raise APIError(409, '运行尚未结束')
        try:
            with p.lock(root / '.controller.lock'):
                state = p.read(root / 'run.json')
                if state['phase'] != 'complete':
                    raise APIError(409, '尚无完成且通过校验的报告')
                if p.digest(root / 'plan.json') != state['plan_sha256']:
                    raise APIError(409, '运行计划已变更，报告校验失败')
                for stage in state['jobs']:
                    if stage['status'] != 'complete' or not stage.get('outputs'):
                        raise APIError(409, '运行阶段尚未完成')
                    for name, expected in stage['outputs'].items():
                        target = Path(name).resolve()
                        if not target.is_relative_to(root) or not target.is_file() or p.digest(target) != expected:
                            raise APIError(409, '结果文件已变更，报告校验失败')
                name = artifact or 'report.json'
                target = root / 'report' / name
                outputs = next(s['outputs'] for s in state['jobs'] if s['stage'] == 'report')
                if str(target) not in outputs:
                    raise APIError(404, '报告未包含该文件')
                return target.read_bytes() if artifact else p.read(target)
        except RuntimeError as exc:
            raise APIError(409, '运行正在执行，请稍后查看报告') from exc


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32  # Allow a burst of video seeks alongside API connections.

    def __init__(self, address, app, *, access=None, allow_unauthenticated=False):
        self.app = app
        self.access = access
        self.allow_unauthenticated = allow_unauthenticated
        self.public_origin = None
        super().__init__(address, Handler)

    def set_public_origin(self, origin):
        if self.access is None and not self.allow_unauthenticated:
            raise ValueError('启用公网访问前必须设置访问口令或明确启用免登录模式')
        self.public_origin = public_origin(origin)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def handle(self):
        # A browser can also disconnect while sending headers or receiving an error.
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            super().handle()

    def log_message(self, fmt, *args):
        # Do not log CSRF tokens or request bodies.
        sys.stderr.write(f'{self.address_string()} {fmt % args}\n')

    def reply(self, code, value, mime='application/json; charset=utf-8', headers=None):
        payload = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
        extra = dict(headers or {})
        compressible = any(t in mime for t in ('json', 'javascript', 'css', 'html', 'svg', 'octet-stream'))
        if compressible and len(payload) >= 1024 and 'gzip' in self.headers.get('Accept-Encoding', ''):
            payload = gzip.compress(payload, compresslevel=5)
            extra['Content-Encoding'] = 'gzip'
            extra['Vary'] = 'Accept-Encoding'
        cache_ctl = extra.pop('Cache-Control', 'no-store')
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', cache_ctl)
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        for name, content in extra.items():
            self.send_header(name, content)
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def stream_file(self, path, mime):
        """Chunked file response with single-range support, for seekable video."""
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        header = self.headers.get('Range')
        if header:
            m = re.fullmatch(r'bytes=([0-9]{0,15})-([0-9]{0,15})', header.strip())
            if not m or (not m.group(1) and not m.group(2)):
                raise APIError(416, '请求范围无效')
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:  # suffix range: the last N bytes
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                return self.reply(416, {'error': '请求范围超出文件大小'},
                                  headers={'Content-Range': f'bytes */{size}'})
            code = 206
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        if code == 206:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'none'; frame-ancestors 'none'")
        self.end_headers()
        with open(path, 'rb') as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining:
                block = f.read(min(1 << 16, remaining))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def do_GET(self):
        self.handle_request(False)

    def do_POST(self):
        self.handle_request(True)

    def handle_request(self, post):
        try:
            port = self.server.server_port
            allowed_hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
            allowed_origins = {f'http://{host}' for host in allowed_hosts}
            shared_origin = getattr(self.server, 'public_origin', None)
            if shared_origin:
                allowed_hosts.add(urlsplit(shared_origin).netloc)
                allowed_origins.add(shared_origin)
            if self.headers.get('Host') not in allowed_hosts:
                raise APIError(403, '仅接受本地工作台请求')
            access = getattr(self.server, 'access', None)
            if access is not None and not access.accepts(self.headers.get('Authorization')):
                return self.reply(401, {'error': '请使用工作台访问账号和口令登录'},
                                  headers={'WWW-Authenticate': 'Basic realm="EmbodiQ", charset="UTF-8"'})
            app = self.server.app
            url = urlsplit(self.path)
            route = url.path.strip('/').split('/')
            body = None
            if post:
                if self.headers.get('X-Embodiq-Token') != app.token:
                    raise APIError(403, '页面会话已失效，请刷新页面')
                origin = self.headers.get('Origin')
                if origin and origin not in allowed_origins:
                    raise APIError(403, '请求来源无效')
                if self.headers.get('Transfer-Encoding'):
                    raise APIError(400, '请明确指定请求长度')
                if len(route) == 5 and route[:2] == ['api', 'assets'] and route[3] == 'files':
                    if self.headers.get('Content-Type', '').split(';')[0] != 'application/octet-stream':
                        raise APIError(415, '上传分片请使用 application/octet-stream')
                    query = parse_qs(url.query, keep_blank_values=True)
                    if set(query) != {'offset'} or len(query['offset']) != 1 or not re.fullmatch(r'[0-9]{1,15}', query['offset'][0]) or not re.fullmatch(r'[0-9]{1,4}', route[4]):
                        raise APIError(400, '上传分片位置无效')
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= CHUNK_BYTES:
                        raise APIError(413, '上传分片不可超过 4 MiB')
                    self.connection.settimeout(90)
                    return self.reply(200, app.assets.append(route[2], int(route[4]), int(query['offset'][0]), self.rfile, length))
                if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                    raise APIError(415, '请使用 application/json')
                length = int(self.headers.get('Content-Length', '0'))
                limit = 4 * 1024 * 1024 if route == ['api', 'plugins'] else (1024 * 1024 if route == ['api', 'assets'] else 16384)
                if not 0 < length <= limit:
                    raise APIError(400, f'请求体需为 1–{limit} 字节')
                self.connection.settimeout(10)
                body = json.loads(self.rfile.read(length))
            if not post and url.path.startswith('/videos/') and url.path.endswith('.mp4'):
                vp = p.ROOT / 'demo' / 'videos' / Path(url.path).name
                if not vp.exists():
                    raise APIError(404, '视频不存在')
                return self.stream_file(vp, 'video/mp4')
            if not post and url.path.startswith('/replays/'):
                video = len(route) == 4 and route[2] == 'videos'
                if (not video and len(route) != 3) or url.path.endswith('/'):
                    raise APIError(404, '回放不存在')
                rp = replay_file(app.results_root, route[1], route[-1], video=video)
                if not rp:
                    raise APIError(404, '回放不存在')
                if video:
                    return self.stream_file(rp, 'video/mp4')
                return self.reply(200, rp.read_bytes(), 'application/json; charset=utf-8')
            if not post and url.path.startswith('/replays3d/'):
                fname = Path(url.path).name
                if f'/replays3d/{fname}' != url.path or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,80}', fname):
                    raise APIError(404, '资源不存在')
                rp = STATIC / 'replays3d' / fname
                rmime = {'.json': 'application/json; charset=utf-8', '.bin': 'application/octet-stream',
                         '.jpg': 'image/jpeg', '.png': 'image/png'}.get(rp.suffix.lower())
                if not rp.is_file() or not rmime:
                    raise APIError(404, '资源不存在')
                return self.reply(200, rp.read_bytes(), rmime, headers={'Cache-Control': 'public, max-age=86400'})
            if not post and url.path == '/favicon.ico':
                return self.reply(204, b'', 'image/x-icon')
            if not post and url.path in {'/', '/app.js', '/style.css', '/echarts.min.js', '/three.min.js', '/favicon.svg'}:
                name = 'index.html' if url.path == '/' else url.path[1:]
                mime = {'index.html': 'text/html; charset=utf-8', 'app.js': 'text/javascript; charset=utf-8',
                        'style.css': 'text/css; charset=utf-8', 'favicon.svg': 'image/svg+xml',
                        'echarts.min.js': 'text/javascript; charset=utf-8',
                        'three.min.js': 'text/javascript; charset=utf-8'}[name]
                hdrs = {'Cache-Control': 'public, max-age=86400'} if name in {'echarts.min.js', 'three.min.js'} else None
                return self.reply(200, (STATIC / name).read_bytes(), mime, headers=hdrs)
            if route == ['api', 'capabilities'] and not post:
                return self.reply(200, app.capabilities())
            if route == ['api', 'doctor'] and not post:
                q = parse_qs(url.query, keep_blank_values=False)
                return self.reply(200, app.doctor_report((q.get('report') or [None])[0]))
            if route == ['api', 'recipes']:
                return self.reply(201 if post else 200, app.save_recipe(body) if post else app.list_recipes())
            if route == ['api', 'leaderboard'] and not post:
                return self.reply(200, app.leaderboard(parse_qs(url.query, keep_blank_values=False)))
            if route == ['api', 'reports'] and not post:
                return self.reply(200, {'reports': app.leaderboard()['reports']})
            if route == ['api', 'replays'] and not post:
                return self.reply(200, app.replays())
            if len(route) == 3 and route[:2] == ['api', 'reports'] and not post:
                return self.reply(200, app.report_detail(route[2]))
            if len(route) == 4 and route[:2] == ['api', 'reports'] and route[3] == 'compare' and not post:
                return self.reply(200, app.report_compare(route[2], parse_qs(url.query, keep_blank_values=False)))
            if len(route) == 4 and route[:2] == ['api', 'reports'] and route[3] == 'delete' and post:
                return self.reply(200, app.delete_report(route[2], body))
            if route == ['api', 'diagnostics'] and not post:
                return self.reply(200, app.diagnostics())
            if route == ['api', 'compare'] and post:
                return self.reply(200, app.compare(body))
            if route == ['api', 'plugins'] and not post:
                return self.reply(200, app.plugin_listing())
            if route == ['api', 'plugins'] and post:
                return self.reply(201, app.plugins(body))
            if route == ['api', 'assets']:
                return self.reply(201 if post else 200, app.assets.create(body) if post else app.assets.listing())
            if route == ['api', 'assets', 'scan'] and post:
                return self.reply(200, app.scan_local_models(body))
            if route == ['api', 'assets', 'register-local'] and post:
                return self.reply(201, app.register_local_model(body))
            if len(route) == 3 and route[:2] == ['api', 'assets'] and not post:
                return self.reply(200, app.assets.describe(app.assets.read(route[2]), details=True))
            if len(route) == 4 and route[:2] == ['api', 'assets'] and post:
                if route[3] == 'complete':
                    return self.reply(200, app.assets.complete(route[2]))
                if route[3] == 'cancel':
                    return self.reply(200, app.assets.cancel(route[2]))
            if route == ['api', 'gpus'] and not post:
                return self.reply(200, app.memory_monitor.devices())
            if route == ['api', 'gpu-memory'] and not post:
                query = parse_qs(url.query, keep_blank_values=True)
                indices = query.get('gpu', ['0'])
                if (set(query) - {'gpu'} or len(indices) != 1
                        or not re.fullmatch(r'[0-9]{1,3}', indices[0]) or int(indices[0]) > 255):
                    raise APIError(400, '显卡编号需为 0–255 的整数')
                return self.reply(200, app.memory_monitor.sample(int(indices[0])))
            if route == ['api', 'preview'] and post:
                return self.reply(200, app.preview(body))
            if route == ['api', 'batch'] and not post:
                return self.reply(200, app.batch.status())
            if post and len(route) == 3 and route[:2] == ['api', 'batch'] and route[2] in ('pause', 'resume'):
                if body != {}:
                    raise APIError(400, '批量队列控制不接受任务参数')
                return self.reply(200, app.batch.pause() if route[2] == 'pause' else app.batch.resume())
            if route == ['api', 'runs']:
                return self.reply(202 if post else 200, app.create(body) if post else app.runs())
            if len(route) in {9, 10} and route[:2] == ['api', 'runs'] and route[3] == 'episodes' and not post:
                if not (re.fullmatch(r'[a-z0-9_]{1,40}', route[4]) and re.fullmatch(r'[a-z0-9_]{1,20}', route[5])
                        and re.fullmatch(r'[a-z0-9_]{1,40}', route[6]) and re.fullmatch(r'[0-9]{1,3}', route[7])
                        and re.fullmatch(r'[0-9]{1,4}', route[8])):
                    raise APIError(400, '回合编号无效')
                args = (route[2], route[4], route[5], route[6], int(route[7]), int(route[8]))
                if len(route) == 9:
                    return self.reply(200, app.episode(*args))
                videos = {'video': None, 'takeover-video': 'branch', 'reference-video': 'reference'}
                if route[9] in videos:
                    return self.stream_file(app.episode_video(*args, source=videos[route[9]]), 'video/mp4')
                if route[9] == 'reference':
                    return self.reply(200, app.episode_reference(*args))
                raise APIError(404, '接口不存在')
            if len(route) == 4 and route[:2] == ['api', 'runs'] and route[3] == 'rescue' and post:
                return self.reply(202, app.rescue_start(route[2], body))
            if len(route) == 4 and route[:2] == ['api', 'runs'] and route[3] == 'rescue-jobs' and not post:
                return self.reply(200, app.rescue_jobs(route[2]))
            if len(route) == 6 and route[:2] == ['api', 'runs'] and route[3] == 'rescue-jobs':
                if route[5] == 'log' and not post:
                    return self.reply(200, app.rescue_log(route[2], route[4]))
                if route[5] == 'cancel' and post:
                    return self.reply(202, app.rescue_cancel(route[2], route[4]))
                raise APIError(404, '接口不存在')
            if len(route) == 4 and route[:2] == ['api', 'runs'] and route[3] == 'rescue-summary' and not post:
                return self.reply(200, app.rescue_summary(route[2]))
            if route == ['api', 'summary'] and not post:
                ids = [x for x in parse_qs(url.query).get('runs', [''])[0].split(',') if x]
                return self.reply(200, app.summary(ids))
            if (len(route) == 4 and route[:2] == ['api', 'runs'] and not post
                    and route[3] in ('rescue-export.csv', 'rescue-export.json')):
                fmt = route[3].rsplit('.', 1)[1]
                name = f'{app.path(route[2]).name}_failure_attribution.{fmt}'
                return self.reply(200, app.rescue_export(route[2], fmt), RESCUE_EXPORT_TYPES[fmt],
                                  headers={'Content-Disposition': f'attachment; filename="{name}"'})
            if len(route) == 4 and route[:2] == ['api', 'runs'] and route[3] == 'episodes' and not post:
                return self.reply(200, app.episodes(route[2], parse_qs(url.query, keep_blank_values=True)))
            if len(route) in {3, 4, 5} and route[:2] == ['api', 'runs']:
                run_id = route[2]
                action = route[3] if len(route) >= 4 else ''
                if len(route) == 3 and not post:
                    return self.reply(200, app.status(run_id))
                if len(route) == 4:
                    if post and action == 'cancel':
                        return self.reply(202, app.cancel(run_id))
                    if post and action == 'rename':
                        return self.reply(200, app.rename(run_id, body))
                    if post and action == 'delete':
                        return self.reply(200, app.delete(run_id, body))
                    if post and action == 'resume':
                        return self.reply(202, app.resume(run_id, body))
                    if not post and action == 'recordings':
                        return self.reply(200, app.recording_usage(run_id))
                    if post and action == 'prune-recordings':
                        return self.reply(200, app.prune_recordings(run_id, body))
                    if not post and action == 'logs':
                        return self.reply(200, app.logs(run_id, parse_qs(url.query).get('stage', [None])[0]))
                    if not post and action == 'report':
                        return self.reply(200, app.report(run_id))
                if len(route) == 5 and not post and action == 'report' and route[4] in ARTIFACTS:
                    return self.reply(200, app.report(run_id, route[4]), ARTIFACTS[route[4]])
            raise APIError(404, '接口不存在')
        except APIError as exc:
            self.reply(exc.status, {'error': exc.message})
        except AssetError as exc:
            self.reply(exc.status, {'error': str(exc)})
        except RuntimeError as exc:
            self.reply(409, {'error': '文件正在处理，请稍后重试' if 'lock_busy' in str(exc) else str(exc)})
        except (ValueError, KeyError, TypeError) as exc:
            self.reply(400, {'error': str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            # Switching videos cancels in-flight ranges. Never send a second response.
            self.close_connection = True
        except (OSError, subprocess.SubprocessError) as exc:
            self.reply(500, {'error': f'本地服务错误：{exc}'})


def serve(config, runs_root, port=8765):
    app = Workbench(config, runs_root)
    threading.Thread(target=app.leaderboard, daemon=True).start()
    with p.lock(app.root / '.web-server.lock'):
        with Server(('127.0.0.1', port), app) as server:
            print(f'EmbodiQ 工作台：http://127.0.0.1:{server.server_port}', flush=True)
            print('关闭网页服务不会停止评测；请在工作台或 CLI 中停止任务。', flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
