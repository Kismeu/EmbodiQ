"""One-command local evaluation pipeline. No torch imports in the controller.

The immutable plan owns paths and dependencies; run.json only owns progress.
Advisory locks are inherited by workers so a killed controller cannot start a
second worker over an orphan. Only this controller's process group is stopped.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from embodiq.config import AWQ_GENERATORS, build_plan, load_config
from embodiq.quant.catalog import STANDARD_METHODS
from embodiq.runner import (_atomic, _python_for_job, _resolve_artifact, _resolve_checkpoint,
                            command_for_job, preflight_job)

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'embodiq/pipeline/1'
AVAILABLE = tuple(STANDARD_METHODS)
# Generated AWQ artifacts are reused across runs by identity (see tools/generate_awq_reference.py).
AWQ_CACHE = Path(os.environ.get('EMBODIQ_AWQ_CACHE') or ROOT / 'artifacts' / 'awq_reference' / 'cache')
# Mixed-precision keep lists (tools/layer_sensitivity.py), reused across runs the same way.
KEEP_CACHE = Path(os.environ.get('EMBODIQ_KEEP_CACHE') or ROOT / 'artifacts' / 'keep_bf16' / 'cache')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def capabilities():
    return {'models': ['openvla', 'vla_adapter', 'fastwam'],
            'methods': {**dict.fromkeys(AVAILABLE, 'ready'), 'hsa': 'pending'},
            'method_catalog': [{'id': mid, **meta} for mid, meta in STANDARD_METHODS.items()],
            # AWQ artifacts are generated for these models; the others need a provided one
            'awq_generated_for': sorted(AWQ_GENERATORS),
            'benchmark': 'libero', 'profiles': ['formal'],
            'execution': 'local, sequential, exclusive GPU', 'fastwam_mode': 'first_frame'}


RECORD_MODES = ('off', 'failures', 'all')
MODEL_NAMES = {'openvla': 'OpenVLA', 'vla_adapter': 'VLA-Adapter', 'fastwam': 'FastWAM'}


def prepare_config(path, *, models=None, methods=None, suites=None, profile=None, record=None):
    cfg = load_config(path)
    if record is not None:
        cfg['record'] = record
    if cfg.setdefault('record', 'off') not in RECORD_MODES:
        raise ValueError(f'record must be one of {RECORD_MODES}')
    if models is not None:
        if not models or len(models) != len(set(models)) or set(models) - set(cfg['models']):
            raise ValueError('models must be unique registered models in the config')
        cfg['models'] = {m: cfg['models'][m] for m in models}
    if methods is not None:
        cfg['enabled_methods'] = methods
    if suites is not None:
        cfg['benchmark']['suites'] = suites
    if profile is not None:
        cfg['profile'] = profile
    cfg.setdefault('profile', 'formal')
    for method in cfg['enabled_methods']:
        if method not in AVAILABLE:
            raise ValueError(f'{method} is pending; automated execution supports {"/".join(AVAILABLE)} only')
        # Older experiment files predate the registry-backed methods. A web
        # selection adds the standard protocol without mutating the source file.
        q = cfg.setdefault('quantization', {}).setdefault(method, {'method': method})
        if not q.get('enabled', True):
            raise ValueError(f'{method} is disabled')
        if method in ('rtn', 'rtn_mixed') and (q.get('w_bit', 4) != 4 or q.get('group_size', 128) != 128):
            raise ValueError('automated RTN currently requires W4/group128')
    if cfg.get('runtime', {}).get('fastwam_mode', 'first_frame') != 'first_frame':
        raise ValueError('automated comparison currently requires first_frame')
    if cfg.get('runtime', {}).get('compile_action_infer') or cfg.get('runtime', {}).get('hsa_enabled'):
        raise ValueError('compiled inference and HSA are not enabled in this pipeline')
    if not cfg.get('resource', {}).get('measure', True) and cfg['benchmark']['name'] != 'liberoplus':
        raise ValueError('one-command evaluation requires the resource measurement stage')
    if not cfg.get('resource', {}).get('exclusive_gpu_required', True):
        raise ValueError('resource measurement requires an exclusive GPU')
    for job in build_plan(cfg):  # validate before creating any files
        if job['quant'] == 'awq' and not job.get('artifact_generate'):
            artifact = _artifact_path(job)
            if artifact is None or not artifact.is_file():
                where = artifact.relative_to(ROOT) if artifact and artifact.is_relative_to(ROOT) else artifact
                raise ValueError(f'{MODEL_NAMES.get(job["model"], job["model"])} 的 AWQ 需要事先生成的量化参数文件'
                                 f'（未找到 {where}）；目前只有 '
                                 f'{"、".join(MODEL_NAMES.get(m, m) for m in sorted(AWQ_GENERATORS))} 可在评测前自动生成')
    return cfg


def _artifact_path(job):
    """A provided artifact, with a relative artifact_root taken from the repository."""
    if job.get('artifact_root') and not Path(job['artifact_root']).is_absolute():
        job = dict(job, artifact_root=str(ROOT / job['artifact_root']))
    if job.get('artifact') and not Path(job['artifact']).is_absolute():
        job = dict(job, artifact=str(ROOT / job['artifact']))
    return _resolve_artifact(job)


def create_pipeline(config, out_root=None):
    jobs = build_plan(config)
    run_id = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:10]
    root = Path(out_root or config['outputs']['root']).resolve() / run_id
    root.mkdir(parents=True, exist_ok=False)
    stages = []
    for job in jobs:
        checkpoint = _resolve_checkpoint(job)
        if checkpoint is None and job.get('family') != 'remote':
            raise ValueError(f'unresolved checkpoint: {job["model"]}/{job["suite"]}')
        if checkpoint is not None:
            job['checkpoint'] = str(checkpoint.resolve())
        job['python'] = str(Path(_python_for_job(job)).absolute())
        for k in ('repo_root', 'dataset_stats', 'checkpoint_root'):
            if job.get(k):
                job[k] = str(Path(job[k]).resolve())
        deps = []
        if job.get('artifact_generate'):
            # the plan names the artifact the quantize stage will write; rollout reads it
            job['artifact'] = str(root / 'artifacts' / job['quant'] / job['model'] / f'{job["suite"]}.pt')
            job['calibration_observations'] = str((ROOT / job['calibration_observations']).resolve())
            qid = f'quantize.{job["model"]}.{job["quant"]}.{job["suite"]}'
            stages.append({'job_id': qid, 'stage': 'quantize', 'job': job,
                           'depends_on': [], 'status': 'planned', 'attempts': 0})
            deps = [qid]
        elif job['quant'] in {'awq', 'hsa'}:
            job['artifact'] = str(_artifact_path(job).resolve())
        if job.get('keep_generate'):
            # the select stage writes the layers kept in bf16; rollout and measurement read them
            job['keep_file'] = str(root / 'artifacts' / 'keep_bf16' / job['model'] / f'{job["suite"]}.json')
            job['calibration_observations'] = str((ROOT / job['calibration_observations']).resolve())
            sel = f'select.{job["model"]}.{job["quant"]}.{job["suite"]}'
            stages.append({'job_id': sel, 'stage': 'select', 'job': job,
                           'depends_on': [], 'status': 'planned', 'attempts': 0})
            deps = [sel]
        sid = f'rollout.{job["model"]}.{job["quant"]}.{job["suite"]}'
        stages.append({'job_id': sid, 'stage': 'rollout', 'job': job,
                       'depends_on': deps, 'status': 'planned', 'attempts': 0})
    # a remote model's latency is the round trip recorded with every query; nothing to measure here
    for model in [m for m, row in config['models'].items() if row.get('family') != 'remote'] \
            if config['resource'].get('measure', True) else ():
        for method in config['enabled_methods']:
            deps = [s['job_id'] for s in stages if s['stage'] == 'rollout'
                    and s['job']['model'] == model and s['job']['quant'] == method]
            stages.append({'job_id': f'resource.{model}.{method}', 'stage': 'resource',
                           'model': model, 'method': method, 'depends_on': deps,
                           'status': 'planned', 'attempts': 0})
    deps = [s['job_id'] for s in stages]
    stages.append({'job_id': 'report', 'stage': 'report', 'depends_on': deps,
                   'status': 'planned', 'attempts': 0})
    source = Path(config['resource']['fixed_input_manifest'])
    if not source.is_absolute():
        source = ROOT / source
    plan = {'schema': SCHEMA, 'run_id': run_id, 'config': config, 'jobs': jobs,
            'stages': [{k: v for k, v in s.items() if k not in {'status', 'attempts'}} for s in stages],
            'resource_inputs_source': str(source.resolve()),
            'episode_source': str(ROOT / 'results/baseline_unified_v3_20260919/episode_manifest.json')}
    _atomic(root / 'plan.json', plan)
    state = {'schema': SCHEMA, 'run_id': run_id, 'phase': 'planned',
             'created': time.strftime('%FT%T%z'), 'plan_sha256': digest(root / 'plan.json'),
             'jobs': stages}
    _atomic(root / 'run.json', state)
    return root, state


@contextlib.contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'lock_busy:{path}') from exc
        yield f


def gpu_processes(gpu):
    result = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                             '--format=csv,noheader,nounits'],
                            text=True, capture_output=True, timeout=15, check=True)
    return [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]


def pipeline_preflight(plan):
    reasons = []
    for job in plan['jobs']:
        reasons.extend(f'{job["model"]}/{job["suite"]}: {r}' for r in preflight_job(job))
        if job.get('family') != 'remote' and (not job.get('repo_root') or not Path(job['repo_root']).is_dir()):
            reasons.append(f'{job["model"]}: repo_root missing')
    for key in ('resource_inputs_source', 'episode_source'):
        if not Path(plan[key]).is_file():
            reasons.append(f'{key} missing: {plan[key]}')
    return sorted(set(reasons))


def _model_code_dirs(plan):
    for job in plan['jobs']:
        if job.get('family') == 'remote':
            continue   # its code runs where it is served
        repo = Path(job['repo_root'])
        dirs = ('src', 'configs', 'experiments') if job['model'] == 'fastwam' else ('prismatic', 'experiments', 'vla-scripts')
        yield from (repo / d for d in dirs)


def _code_roots(plan):
    """Directories whose .py/.yaml files are code (as opposed to weights and data inputs)."""
    roots = [ROOT / 'src', ROOT / 'tools', ROOT.parent / 'LIBERO' / 'libero', *_model_code_dirs(plan)]
    return [r.resolve() for r in roots]


def _source_files(plan):
    files = set((ROOT / 'src').rglob('*.py')) | set((ROOT / 'tools').glob('*.py'))
    files.add(ROOT / 'pyproject.toml')
    for directory in _model_code_dirs(plan):
        files.update(p for p in directory.rglob('*') if p.is_file() and p.suffix in {'.py', '.yaml', '.yml'})
    files.update((ROOT.parent / 'LIBERO' / 'libero').rglob('*.py'))
    return {p.resolve() for p in files if '__pycache__' not in p.parts}


def _is_code(path, plan):
    path = Path(path)
    return path == (ROOT / 'pyproject.toml').resolve() or (
        path.suffix in {'.py', '.yaml', '.yml'} and any(path.is_relative_to(r) for r in _code_roots(plan)))


# Machine-wide state; the environment overrides let a test run (and its child
# controllers) stay out of the locks and cache a real evaluation is using.
HASH_CACHE = Path(os.environ.get('EMBODIQ_HASH_CACHE') or ROOT / 'results' / '.hash_cache.json')
GPU_LOCKS = Path(os.environ.get('EMBODIQ_GPU_LOCKS_DIR') or ROOT / 'results' / '.gpu_locks')


class HashCache:
    """SHA-256 of large inputs, reused while a file is provably the same file.

    The key is the real path; a hit also needs the same size, mtime_ns and
    inode, the test git and rsync use to skip unchanged files. It turns the
    multi-minute rehash of ~100 GB of checkpoints on every launch/resume into a
    stat per file. A file rewritten in place with its mtime restored would be
    missed, so ``EMBODIQ_REHASH=1`` forces full hashing (and refreshes the
    cache) for a run that must not rely on it.

    Files modified within the last ``RACY_S`` seconds are hashed but not
    cached: a same-size rewrite inside one timestamp tick would otherwise keep
    its old mtime and hit a stale entry (git's "racily clean" case).
    """

    RACY_S = 2.0

    def __init__(self, path=None):
        self.path = Path(path or HASH_CACHE)
        self.force = os.environ.get('EMBODIQ_REHASH') == '1'
        try:
            self.entries = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.entries = {}
        self.dirty = {}

    def digest(self, path):
        """(sha256, from_cache)"""
        real = os.path.realpath(path)
        st = os.stat(real)
        key = {'size': st.st_size, 'mtime_ns': st.st_mtime_ns, 'ino': st.st_ino}
        hit = self.entries.get(real)
        if not self.force and hit and all(hit.get(k) == v for k, v in key.items()):
            return hit['sha256'], True
        value = digest(real)
        if time.time_ns() - st.st_mtime_ns >= self.RACY_S * 1e9:
            self.entries[real] = self.dirty[real] = {**key, 'sha256': value}
        return value, False

    def save(self):
        """Merge new entries into the file under a lock; concurrent runs may share it."""
        if not self.dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix('.lock'), 'a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                current = json.loads(self.path.read_text())
            except (OSError, ValueError):
                current = {}
            current.update(self.dirty)
            _atomic(self.path, current)
        self.dirty = {}


CODE_CHANGED = 'code_changed'


def bind_inputs(root, plan, *, stop=lambda: False, progress=None, cache=None,
                accept_code_change=False, on_code_change=None):
    """Hash real inputs on launch/resume; never trust path-only identity.

    ``progress(done_bytes, total_bytes, cached_bytes, files_done, files_total)``
    is called as files are verified, so a launch can show where it is.

    Inputs must never change within a run. Code may, but only when the resume asks
    for it (``accept_code_change``): the previous identity is archived and
    ``on_code_change({'previous': digest, 'changed_files': [...]})`` is called so the
    controller can redo unfinished stages under the new code.
    """
    cache = cache or HashCache()
    manifest = read(plan['resource_inputs_source'])
    actual = hashlib.sha256(json.dumps(manifest['tasks'], sort_keys=True).encode()).hexdigest()
    if manifest.get('manifest_sha256') != actual:
        raise ValueError('resource manifest content mismatch')
    files = _source_files(plan)
    uploaded_hashes = {}
    for asset_id, source in plan['config'].get('uploaded_assets', {}).items():
        metadata = Path(source['manifest']).resolve()
        uploaded = read(metadata)
        identity = hashlib.sha256(json.dumps(uploaded['files'], sort_keys=True).encode()).hexdigest()
        if uploaded['id'] != asset_id or uploaded['status'] != 'ready' or identity != source['sha256']:
            raise ValueError('uploaded checkpoint manifest changed; upload a new checkpoint')
        files.add(metadata)
        upload_root = (metadata.parent / 'files').resolve()
        for row in uploaded['files']:
            target = (upload_root / row['path']).resolve()
            if not target.is_relative_to(upload_root):
                raise ValueError('uploaded checkpoint path escaped its directory')
            files.add(target)
            uploaded_hashes[target] = row['sha256']
    for key in ('resource_inputs_source', 'episode_source'):
        files.add(Path(plan[key]))
    for job in plan['jobs']:
        if job.get('quant_calibration'):
            files.add(Path(job['quant_calibration']))
        if job.get('artifact_generate') or job.get('keep_generate'):
            # the calibration frames decide the generated artifact / keep list
            obs = Path(job['calibration_observations']) / job['suite']
            files.update(p for p in obs.rglob('*') if p.is_file() and p.suffix in {'.json', '.npz'})
        elif job['quant'] in {'awq', 'hsa'}:
            files.add(Path(job['artifact']))
        if job.get('family') == 'remote':
            continue   # served elsewhere: the run records what the server reports about itself
        ckpt = Path(job['checkpoint'])
        weights = {ckpt} if ckpt.is_file() else {
            p for p in ckpt.rglob('*') if p.is_file() and
            p.suffix in {'.safetensors', '.bin', '.pt', '.pth', '.json', '.model', '.py'}
            and '.cache' not in p.parts and '.git' not in p.parts}
        if not weights:
            raise ValueError(f'checkpoint has no model files: {ckpt}')
        files.update(weights)
        if job.get('dataset_stats'):
            files.add(Path(job['dataset_stats']))
    # Observations and initial states have recorded hashes to check against;
    # they are verified in the single hashing pass below, not hashed twice.
    expected = {}
    selected_suites = set(plan['config']['benchmark']['suites'])
    for task in manifest['tasks']:
        if task['suite'] in selected_suites:
            for row in task['observations']:
                p = ROOT / row['path']
                expected[p] = (row['sha256'], f'resource observation changed: {p}')
                files.add(p)
    for job in plan['jobs']:
        if job.get('benchmark') == 'liberoplus':
            # the frozen subset and every BDDL / init-state file it names, against its hashes
            from embodiq.benchmarks.liberoplus import load_manifest
            files.add(Path(job['benchmark_manifest']))
            lib = Path(job['liberoplus_root']) / 'libero/libero'
            for t in load_manifest(job['benchmark_manifest'])['tasks']:
                if t['suite'] == job['suite']:
                    for name, sha in ((t['bddl'], t['bddl_sha256']), (t['init_file'], t['init_sha256'])):
                        expected[lib / name] = (sha, f'LIBERO-plus file changed: {name}')
                        files.add(lib / name)
    episodes = read(plan['episode_source'])
    for task in episodes['tasks']:
        if task['suite'] in selected_suites:
            p = Path(task['initial_state_path'])
            expected[p] = (task['initial_state_file_sha256'], f'initial states changed: {p}')
            files.add(p)
    ordered = sorted(files)
    sizes = {p: p.stat().st_size for p in ordered}
    total, done, cached = sum(sizes.values()), 0, 0
    hashes = {}
    try:
        for i, p in enumerate(ordered):
            if stop():
                raise InterruptedError('stop requested during input hashing')
            hashes[str(p)], hit = cache.digest(p)
            done += sizes[p]
            cached += sizes[p] if hit else 0
            if progress is not None:
                progress(done, total, cached, i + 1, len(ordered))
            if p in expected and hashes[str(p)] != expected[p][0]:
                raise ValueError(expected[p][1])
            if p in uploaded_hashes and hashes[str(p)] != uploaded_hashes[p]:
                raise ValueError(f'uploaded checkpoint file changed: {p.name}; upload a new checkpoint')
    finally:
        cache.save()
    envs = {}
    code = "import importlib.metadata as m,json,sys; print(json.dumps({'python':sys.version,'packages':sorted((d.metadata.get('Name',''),d.version) for d in m.distributions())}))"
    for binary in sorted({j['python'] for j in plan['jobs']}):
        envs[binary] = json.loads(subprocess.check_output([binary, '-c', code], text=True))
    doc = {'files': hashes, 'environments': envs, 'plan_sha256': digest(root / 'plan.json')}
    target = root / 'input_identity.json'
    if target.exists() and read(target) != doc:
        old = read(target)
        changed = sorted(k for k in set(old['files']) | set(doc['files'])
                         if old['files'].get(k) != doc['files'].get(k))
        code_only = (old['environments'] == doc['environments'] and old['plan_sha256'] == doc['plan_sha256']
                     and changed and all(_is_code(k, plan) for k in changed))
        if not code_only:
            raise ValueError('inputs or environments changed; create a new run instead of mixing results')
        if not accept_code_change:
            raise ValueError(f'{CODE_CHANGED}: {len(changed)} source files changed since this run started; '
                             'resume with the new code (completed stages are kept, the rest is redone) '
                             'or create a new run')
        history = root / 'input_identity_history'
        history.mkdir(exist_ok=True)
        previous = digest(target)
        _atomic(history / f'{previous}.json', old)
        if on_code_change is not None:
            on_code_change({'previous': previous, 'changed_files': changed})
    _atomic(target, doc)
    (root / 'resource_bench').mkdir(exist_ok=True)
    _atomic(root / 'resource_bench/inputs_v1.json', manifest)
    _atomic(root / 'episode_manifest.json', episodes)
    return digest(target)


def stage_command(root, plan, stage, gpu):
    if stage['stage'] == 'quantize':
        j = stage['job']
        _, env = command_for_job(dict(j, quant='fp16'), output=root, gpu=gpu)
        return [j['python'], str(ROOT / 'tools/generate_awq_reference.py'), '--model', j['model'],
                '--suite', j['suite'], '--checkpoint', j['checkpoint'], '--repo-root', j['repo_root'],
                '--observations', j['calibration_observations'], '--scopes', ','.join(j['scopes']),
                '--out', j['artifact'], '--cache', str(AWQ_CACHE),
                *(['--dataset-stats', j['dataset_stats']] if j.get('dataset_stats') else [])], env
    if stage['stage'] == 'select':
        j = stage['job']
        _, env = command_for_job(dict(j, quant='fp16'), output=root, gpu=gpu)
        return [j['python'], str(ROOT / 'tools/layer_sensitivity.py'), '--model', j['model'],
                '--suite', j['suite'], '--method', 'rtn', '--checkpoint', j['checkpoint'],
                '--repo-root', j['repo_root'], '--observations', j['calibration_observations'],
                '--exclude-inputs', str(root / 'resource_bench/inputs_v1.json'),
                '--budget', str(j['keep_budget']), '--label', j['quant'],
                '--out', j['keep_file'], '--cache', str(KEEP_CACHE),
                *(['--dataset-stats', j['dataset_stats']] if j.get('dataset_stats') else [])], env
    if stage['stage'] == 'rollout':
        j = stage['job']
        out = root / 'results' / j['quant'] / j['model'] / j['suite']
        return command_for_job(j, output=out, gpu=gpu)
    job = next(j for j in plan['jobs'] if stage['stage'] == 'report' or
               (j['model'] == stage['model'] and j['quant'] == stage['method']))
    _, env = command_for_job(job, output=root, gpu=gpu)
    if stage['stage'] == 'report':
        return [job['python'], '-m', 'embodiq.pipeline_report', str(root)], env
    cmd = [job['python'], str(ROOT / 'tools/run_resource_bench.py'),
           '--model', stage['model'], '--quant', stage['method'], '--gpu', str(gpu),
           '--job-plan', str(root / 'plan.json'),
           '--inputs', str(root / 'resource_bench/inputs_v1.json'),
           '--suites', ','.join(plan['config']['benchmark']['suites']),
           '--out', str(root / 'resource_bench' / f'{stage["model"]}_{stage["method"]}.json')]
    return cmd, env


def terminate_group(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    except ProcessLookupError:
        proc.wait()


def run_child(cmd, env, log, *, stop, fds=(), gpu=None, on_start=lambda pid: None):
    with Path(log).open('a') as stream:
        stream.write(json.dumps({'command': cmd, 'started': time.strftime('%FT%T%z')}) + '\n')
        stream.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True, pass_fds=tuple(fds))
        last_gpu_check = 0.0
        try:
            on_start(proc.pid)
            while proc.poll() is None:
                if stop():
                    terminate_group(proc)
                    return 130
                if gpu is not None and time.monotonic() - last_gpu_check >= 2:
                    last_gpu_check = time.monotonic()
                    foreign = []
                    for pid in gpu_processes(gpu):
                        try:
                            if os.getpgid(pid) != proc.pid:
                                foreign.append(pid)
                        except ProcessLookupError:
                            pass
                    if foreign:
                        terminate_group(proc)
                        raise RuntimeError(f'GPU contention during execution: {foreign}')
                time.sleep(.5)
            return proc.returncode
        finally:
            terminate_group(proc)


def request_stop(root):
    root = Path(root).resolve()
    state = read(root / 'run.json')
    if state['schema'] != SCHEMA:
        raise ValueError('not a pipeline run')
    (root / 'STOP_REQUESTED').touch()
    return {'run_id': state['run_id'], 'phase': state['phase'], 'stop_requested': True}


# Timing, memory and power need the machine to themselves: these stages start only
# when nothing else of the run is executing, and nothing starts beside them.
EXCLUSIVE_STAGES = {'resource'}
# The other stages may share a GPU with other users' processes (success rates do not depend
# on it; the evaluator records the contention). They only need this much free memory:
GPU_NEED_GIB = {'vla_adapter': 10, 'openvla': 20, 'fastwam': 34, 'remote': 2}   # remote: rendering only
# A stage stopped by someone else's process (measurement) or by running out of GPU memory
# next to one (the others) waits for the GPU and starts again, up to this many times.
MAX_RETRIES = 10
OOM_MARKERS = ('CUDA out of memory', 'OutOfMemoryError', 'CUBLAS_STATUS_ALLOC_FAILED')


def gpu_free_gib(gpu):
    result = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                            text=True, capture_output=True, timeout=15, check=True)
    return float(result.stdout.strip().splitlines()[0]) / 1024


def _stage_model(stage):
    return (stage.get('job') or {}).get('model') or stage.get('model')


def _retryable(stage, shard):
    """Why a finished child may simply run again (another user's process), else None."""
    kind, detail = shard['result']
    if kind == 'error' and 'GPU contention' in str(detail) and stage['stage'] in EXCLUSIVE_STAGES:
        return 'another process appeared on the GPU during the measurement'
    if kind == 'code' and detail not in (0, 130) and stage['stage'] not in EXCLUSIVE_STAGES:
        try:
            with open(shard['log'], 'rb') as f:
                f.seek(max(0, f.seek(0, 2) - 65536))
                tail = f.read().decode('utf-8', errors='replace')
        except OSError:
            return None
        if any(m in tail for m in OOM_MARKERS):
            return 'ran out of GPU memory next to other processes'
    return None


def _done_tasks(root, job):
    """Tasks of a rollout with a final result file; the evaluator skips them on resume."""
    out = root / 'results' / job['quant'] / job['model'] / job['suite'] / job['suite']
    return {t for t in job['task_ids'] if (out / f'gpu0_task{t}_results.json').is_file()}


def _left_tasks(root, job):
    return [t for t in job['task_ids'] if t not in _done_tasks(root, job)]


def _shards(stage, root, n, shared):
    """Task lists for ``n`` evaluators of one stage; [None] runs the stage as planned.

    With several GPUs (``shared``) a rollout's evaluators all get the unfinished
    tasks, each list starting at a different place, and claim tasks as they go
    (evaluator --claim-tasks): long tasks balance out, and a GPU that frees up
    later can join a running rollout.
    """
    if stage['stage'] != 'rollout' or not shared:
        return [None]
    left = _left_tasks(root, stage['job']) or stage['job']['task_ids'][:1]
    n = min(n, len(left))
    return [left[i * len(left) // n:] + left[:i * len(left) // n] for i in range(n)]


def _schedule(root, plan, state, save, controller_lock, stop, gpus, wait_seconds):
    """Start every stage whose dependencies are complete on a free GPU, until all are done.

    A rollout takes as many free GPUs as are not needed by other ready stages and
    splits its unfinished tasks across them (one evaluator per GPU, same output
    directory, one result file per task). Each child holds its GPU's lock and is
    stopped if a foreign process appears on that GPU. The first failure stops the
    other children; their stages become interrupted and resume where they were.
    """
    import threading
    mutex = threading.Lock()
    abort = threading.Event()
    child_stop = lambda: stop() or abort.is_set()
    active = {}       # job_id -> [shard]; shard = dict(gpu, tasks, log, thread, result, lock)

    def locked_save():
        with mutex:
            save()

    def launch(stage, gpu, tasks, gpu_lock, gpu_fd, shared=False):
        suffix = '' if tasks is None else f'.gpu{gpu}'
        log = root / 'logs' / f'{stage["job_id"]}{suffix}.log'
        log.parent.mkdir(exist_ok=True)
        local = stage if tasks is None else dict(stage, job=dict(stage['job'], task_ids=tasks))
        cmd, env = stage_command(root, plan, local, gpu)
        if tasks is not None:
            cmd = cmd + ['--claim-tasks']
        shard = {'gpu': gpu, 'tasks': tasks, 'log': str(log), 'lock': gpu_lock, 'result': None}
        record = {'gpu': gpu, 'tasks': tasks, 'log': str(log), 'command': cmd}
        if shared:
            record['shared_gpu'] = True  # other users' processes were on this GPU when it started
        stage.setdefault('shards', []).append(record)
        stage.setdefault('log', str(log))
        stage.setdefault('command', cmd)

        def started(pid):
            with mutex:
                record['pid'] = pid
                if len(stage['shards']) == 1:
                    stage['pid'] = pid
                save()

        def body():
            try:
                exclusive = stage['stage'] in EXCLUSIVE_STAGES
                shard['result'] = ('code', run_child(
                    cmd, env, log, stop=child_stop, gpu=gpu if gpu_fd is not None and exclusive else None,
                    fds=[f.fileno() for f in (controller_lock, gpu_fd) if f is not None], on_start=started))
            except Exception as exc:  # contention or launch failure; reported by the main loop
                shard['result'] = ('error', exc)
        shard['thread'] = threading.Thread(target=body, daemon=True)
        active.setdefault(stage['job_id'], []).append(shard)
        shard['thread'].start()

    def acquire(gpu, stage):
        """(lock stack, fd, shared) if this stage may start on the GPU now, else None.

        A measurement needs the GPU to itself; other stages need enough free memory.
        """
        stack = contextlib.ExitStack()
        try:
            fd = stack.enter_context(lock(GPU_LOCKS / f'gpu{gpu}.lock'))
            active_pids = gpu_processes(gpu)
            if active_pids and stage['stage'] in EXCLUSIVE_STAGES:
                raise RuntimeError(f'gpu_busy:{gpu}: {active_pids}')
            need = GPU_NEED_GIB.get((stage.get('job') or {}).get('family') or _stage_model(stage), 20)
            if active_pids and gpu_free_gib(gpu) < need:
                raise RuntimeError(f'gpu_busy:{gpu}: less than {need} GiB free')
            return stack, fd, bool(active_pids)
        except (RuntimeError, subprocess.SubprocessError):
            stack.close()
            return None

    try:
        return _schedule_loop(root, plan, state, stop, gpus, wait_seconds, active, mutex, abort,
                              locked_save, launch, acquire)
    except BaseException:
        abort.set()
        for shards in active.values():
            for sh in shards:
                sh['thread'].join()
                sh['lock'].close()
        for job_id in active:  # children stopped because of another stage's error
            stage = next(s for s in state['jobs'] if s['job_id'] == job_id)
            stage.update(status='interrupted', error='stopped after another stage failed')
            stage.pop('pid', None)
        raise


def _schedule_loop(root, plan, state, stop, gpus, wait_seconds, active, mutex, abort, locked_save, launch, acquire):
    failure = None    # first (stage, kind, detail) to end the run
    deadline = time.monotonic() + wait_seconds
    busy_reason = None
    while True:
        # A failed child stops all others at once, including shards of its own stage.
        for job_id, shards in active.items():
            stage = next(s for s in state['jobs'] if s['job_id'] == job_id)
            if any(sh['result'] is not None and (sh['result'][0] == 'error' or sh['result'][1] not in (0, 130))
                   and not _retryable(stage, sh) for sh in shards):
                abort.set()
        # Reap stages whose children have all exited.
        for job_id in [j for j, shards in active.items() if all(not s['thread'].is_alive() for s in shards)]:
            shards = active.pop(job_id)
            for sh in shards:
                sh['lock'].close()
            stage = next(s for s in state['jobs'] if s['job_id'] == job_id)
            results = [sh['result'] for sh in shards]
            codes = [r[1] for r in results if r[0] == 'code']
            stage['returncode'] = max(codes, key=abs) if codes else None
            stage.pop('pid', None)
            for record in stage.get('shards', []):
                record.pop('pid', None)
            retry = [why for sh in shards if (why := _retryable(stage, sh))]
            if retry and not abort.is_set() and not stop() and stage['attempts'] < MAX_RETRIES:
                # someone else's process got in the way: wait for the GPU and start this stage again
                stage.update(status='planned', error=f'retrying: {retry[0]}')
                stage.setdefault('retries', []).append({'at': time.strftime('%FT%T%z'), 'why': retry[0]})
                print(f'[{state["run_id"]}] {job_id}: {retry[0]}; will run again', flush=True)
                locked_save()
                continue
            errors = [r[1] for r in results if r[0] == 'error']
            bad = [c for c in codes if c not in (0, 130)]
            if errors:
                failure = failure or (stage, 'error', errors[0])
            elif bad:
                stage['returncode'] = bad[0]
                failure = failure or (stage, 'failed', bad[0])
            elif any(c == 130 for c in codes) or stop():
                stage.update(status='interrupted', error='worker stopped')
            else:  # finished before any abort: keep it
                from embodiq.pipeline_report import validate_stage
                outputs = validate_stage(root, plan, stage)  # raises: stage stays running -> blocked
                stage.update(status='complete', outputs={str(p): digest(p) for p in outputs},
                             input_identity_sha256=state['input_identity_sha256'])
            locked_save()
        if failure and not active:
            stage, kind, detail = failure
            if kind == 'error':
                raise detail
            stage.update(status='failed', error=f'worker exited {detail}; see {stage["log"]}')
            state['phase'] = 'failed'
            locked_save()
            return detail
        if stop():
            abort.set()
            if not active:
                raise InterruptedError('stop requested')
        if all(s['status'] == 'complete' for s in state['jobs']):
            state['phase'] = 'complete'
            locked_save()
            return 0
        if not failure and not stop() and not abort.is_set():
            done = {s['job_id'] for s in state['jobs'] if s['status'] == 'complete'}
            ready = [s for s in state['jobs'] if s['status'] != 'complete' and s['job_id'] not in active
                     and set(s['depends_on']).issubset(done)]
            used = {sh['gpu'] for shards in active.values() for sh in shards}
            free = [g for g in gpus if g not in used]
            started_any = False
            for i, stage in enumerate(ready):
                exclusive = stage['stage'] in EXCLUSIVE_STAGES
                if active and (exclusive or any(
                        next(s for s in state['jobs'] if s['job_id'] == j)['stage'] in EXCLUSIVE_STAGES
                        for j in active)):
                    break  # an exclusive stage waits for the others to finish, and runs alone
                if stage['stage'] == 'report':
                    if active:
                        break
                    held = [(contextlib.ExitStack(), None)]
                else:
                    # leave one GPU for each other ready non-exclusive stage behind this one
                    others = sum(1 for s in ready[i + 1:] if s['stage'] not in EXCLUSIVE_STAGES | {'report'})
                    want = 1 if exclusive else max(1, len(free) - others)
                    held = []
                    for g in list(free):
                        if len(held) == want:
                            break
                        got = acquire(g, stage)
                        if got is not None:
                            held.append((got[0], got[1], g, got[2]))
                            free.remove(g)
                    if not held:
                        busy_reason = f'gpu_busy: no free GPU among {gpus}'
                        break
                shards = _shards(stage, root, len(held), len(gpus) > 1)
                for extra in held[len(shards):]:
                    extra[0].close()
                    free.append(extra[2])
                held = held[:len(shards)]
                for (stack, fd, *g), tasks in zip(held, shards):
                    shared = g[1] if len(g) > 1 else False
                    g = g[:1]
                    with mutex:
                        if stage['status'] != 'running':
                            stage.update(status='running', attempts=stage['attempts'] + 1, started=time.time())
                            for key in ('error', 'shards', 'log', 'command', 'returncode'):
                                stage.pop(key, None)
                        state.pop('preflight', None)
                        state['phase'] = 'running'
                    launch(stage, g[0] if g else gpus[0], tasks, stack, fd, shared)
                on = [str(x[2]) for x in held if len(x) > 2]
                print(f'[{state["run_id"]}] {stage["job_id"]}' + (f' on GPU {", ".join(on)}' if on else ''), flush=True)
                locked_save()
                started_any = True
                if exclusive:
                    break
            # GPUs nobody else needs join running rollouts that still have unfinished tasks
            for job_id, shards in list(active.items()):
                stage = next(s for s in state['jobs'] if s['job_id'] == job_id)
                if stage['stage'] != 'rollout' or shards[0]['tasks'] is None or not free:
                    continue
                left = _left_tasks(root, stage['job'])
                live = sum(sh['thread'].is_alive() for sh in shards)
                while free and live < len(left):  # one evaluator per unfinished task at most
                    g = free.pop(0)
                    got = acquire(g, stage)
                    if got is None:
                        continue
                    k = live * len(left) // (live + 1)
                    launch(stage, g, left[k:] + left[:k], *got)
                    live += 1
                    print(f'[{state["run_id"]}] {job_id} +GPU {g}', flush=True)
                    locked_save()
            if not active and not started_any and ready:
                if time.monotonic() >= deadline:
                    reason = busy_reason or 'no stage could start'
                    ready[0].update(status='blocked', error=f'RuntimeError: {reason}')
                    raise RuntimeError(reason)
                if state['phase'] != 'waiting_for_gpu':
                    state['phase'] = 'waiting_for_gpu'
                    locked_save()
            elif active or started_any:
                deadline = time.monotonic() + wait_seconds
        time.sleep(.2)


def _stage_outputs(root, plan, stage):
    """Everything a stage writes, for moving aside when it has to be redone."""
    if stage['stage'] == 'rollout':
        j = stage['job']
        return [root / 'results' / j['quant'] / j['model'] / j['suite']]
    if stage['stage'] in ('quantize', 'select'):
        out = Path(stage['job']['artifact' if stage['stage'] == 'quantize' else 'keep_file'])
        return [out, out.with_name(out.name + '.json')]
    if stage['stage'] == 'resource':
        stem = root / 'resource_bench' / f'{stage["model"]}_{stage["method"]}'
        return [stem.with_suffix('.json'), stem.with_suffix('.actions.npz')]
    return [root / 'report']


def _supersede(root, plan, state, change):
    """Code changed on an explicit resume: keep completed stages, redo the rest from scratch.

    Partial outputs of unfinished stages were made by the old code; the evaluator
    would refuse to mix them with new results, so they move to
    ``superseded/<old identity>/`` (kept, not deleted) and those stages start over.
    """
    aside = root / 'superseded' / change['previous'][:12]
    redone = []
    for stage in state['jobs']:
        if stage['status'] == 'complete':
            stage.setdefault('input_identity_sha256', change['previous'])
            continue
        for path in _stage_outputs(root, plan, stage):
            if path.exists():
                target = aside / path.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(path, target)
        for key in ('shards', 'log', 'command', 'returncode', 'error'):
            stage.pop(key, None)
        stage['status'] = 'planned'
        redone.append(stage['job_id'])
    state.setdefault('code_changes', []).append({
        'at': time.strftime('%FT%T%z'), 'previous_identity': change['previous'],
        'changed_files': change['changed_files'], 'kept': [s['job_id'] for s in state['jobs'] if s['status'] == 'complete'],
        'redone': redone, 'superseded': str(aside)})


def execute_pipeline(root, *, gpu=0, gpus=None, resume=False, wait_seconds=0, accept_code_change=False):
    """Run a pipeline's stages on ``gpus`` (default: just ``gpu``); see ``_schedule``.

    ``accept_code_change`` lets a resume continue after source files changed; see
    ``bind_inputs`` and ``_supersede``.
    """
    gpus = list(dict.fromkeys(gpus)) if gpus else [gpu]
    root = Path(root).resolve()
    with lock(root / '.controller.lock') as controller_lock:
        state = read(root / 'run.json')
        if state['schema'] != SCHEMA:
            raise ValueError('not a pipeline run')
        if digest(root / 'plan.json') != state['plan_sha256']:
            raise ValueError('plan was edited; create a new run')
        plan = read(root / 'plan.json')
        build_plan(plan['config'])  # Reject obsolete or incomplete evaluation protocols.
        definitions = plan['stages']
        if len(definitions) != len(state['jobs']) or any(
                any(s.get(k) != v for k, v in expected.items())
                for s, expected in zip(state['jobs'], definitions)):
            raise ValueError('stage definitions differ from immutable plan')
        if (root / 'STOP_REQUESTED').exists() and not resume:
            state['phase'] = 'stopped'
            _atomic(root / 'run.json', state)
            return 130
        if resume:
            (root / 'STOP_REQUESTED').unlink(missing_ok=True)
        stop = lambda: (root / 'STOP_REQUESTED').exists()
        previous_handlers = {}
        def handle_stop(signum, frame):
            (root / 'STOP_REQUESTED').touch()
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.signal(sig, handle_stop)
        def save():
            state['updated'] = time.strftime('%FT%T%z')
            state['summary'] = {s: sum(j['status'] == s for j in state['jobs'])
                                for s in ('planned', 'running', 'complete', 'blocked', 'failed', 'interrupted')}
            _atomic(root / 'run.json', state)
        try:
            reasons = pipeline_preflight(plan)
            if reasons:
                state.update(phase='blocked', reasons=reasons)
                save()
                return 2
            state.update(phase='preflight', gpu=gpus[0], gpus=gpus, controller_pid=os.getpid())
            state.pop('reasons', None)
            save()
            print(f'[{state["run_id"]}] verifying checkpoint, input and source hashes', flush=True)
            last_save = [0.0]

            def hashing(done, total, cached, files_done, files_total):
                state['preflight'] = {'done_bytes': done, 'total_bytes': total, 'cached_bytes': cached,
                                      'files_done': files_done, 'files_total': files_total}
                now = time.monotonic()
                if now - last_save[0] >= 2 or files_done == files_total:
                    last_save[0] = now
                    save()
            changes = []
            identity = bind_inputs(root, plan, stop=stop, progress=hashing,
                                   accept_code_change=accept_code_change, on_code_change=changes.append)
            if changes:
                _supersede(root, plan, state, changes[0])
            elif state.get('input_identity_sha256') not in (None, identity):
                raise ValueError('input identity file changed')
            state['input_identity_sha256'] = identity
            # Completed stages are only reusable if their saved outputs still match.
            for stage in state['jobs']:
                if stage['status'] == 'complete':
                    if not stage.get('outputs') or any(not Path(p).is_file() or digest(p) != h
                                                     for p, h in stage['outputs'].items()):
                        raise ValueError(f'completed stage output changed: {stage["job_id"]}')
                elif stage['status'] == 'running':
                    stage['status'] = 'interrupted'
            return _schedule(root, plan, state, save, controller_lock, stop, gpus, wait_seconds)
        except InterruptedError as exc:
            for stage in state['jobs']:
                if stage['status'] == 'running':
                    stage.update(status='interrupted', error=str(exc))
                    stage.pop('pid', None)
            state['phase'] = 'stopped'
            save()
            return 130
        except Exception as exc:
            for stage in state['jobs']:
                if stage['status'] == 'running':
                    stage.update(status='blocked', error=f'{type(exc).__name__}: {exc}')
                    stage.pop('pid', None)
            state.update(phase='blocked', reasons=[f'{type(exc).__name__}: {exc}'])
            save()
            print(state['reasons'][0], file=sys.stderr, flush=True)
            return 2
        finally:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
