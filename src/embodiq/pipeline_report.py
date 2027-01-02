"""Reports bound to one immutable run; historical result roots are never read."""
from __future__ import annotations

import csv
import dataclasses
import importlib.util
import json
from pathlib import Path
import sys

from embodiq.core.admission import finite_positive, model_name
from embodiq.core.fidelity import compare_actions, headroom_verdict
from embodiq.core.protocol import PROTOCOLS
from embodiq.pipeline import ROOT, digest, read
from embodiq.quant.catalog import STANDARD_METHODS


def matrix_module():
    spec = importlib.util.spec_from_file_location('pipeline_matrix', ROOT / 'tools/report_matrix.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def robustness_module():
    spec = importlib.util.spec_from_file_location('pipeline_robustness', ROOT / 'tools/report_robustness.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rollout_root(root, job):
    return root / 'results' / job['quant'] / job['model'] / job['suite']


def rollout_records(root, job):
    return sorted(rollout_root(root, job).rglob('*_results.json'))


def validate_rollout(root, plan, job):
    paths = rollout_records(root, job)
    calibration_hash = digest(job['quant_calibration']) if job.get('quant_calibration') else None
    ids = []
    plus = job.get('benchmark') == 'liberoplus'
    if plus:
        # one episode per perturbed task, identified by the frozen subset manifest
        from embodiq.benchmarks.liberoplus import load_manifest
        subset = load_manifest(job['benchmark_manifest'])
        frozen = {(t['suite'], t['task_id']): t for t in subset['tasks']}
    else:
        frozen = {(t['suite'], t['task_id']): t for t in read(root / 'episode_manifest.json')['tasks']}
    expected = dataclasses.asdict(dataclasses.replace(PROTOCOLS[job['protocol']],
                               num_trials_per_task=job['trials'], seed_base=job['seed'],
                               save_videos=job.get('save_videos', False),
                               record=job.get('record') or ('all' if job.get('save_videos') else 'off')))
    expected = json.loads(json.dumps(expected))
    conditions = set()
    matrix = matrix_module()
    for path in paths:
        d = read(path)
        task = d['task_id']
        ids.append(task)
        if d['task_suite'] != job['suite'] or model_name(d['policy']) != job['model']:
            raise ValueError(f'wrong model/suite in {path}')
        if (d['policy']['checkpoint'] != job['checkpoint'] if job.get('family') == 'remote' else
                Path(d['policy']['checkpoint']).resolve() != Path(job['checkpoint']).resolve()):
            raise ValueError(f'checkpoint mismatch in {path}')
        if d['quant']['method'] != job['quant'] or d['protocol'] != expected:
            raise ValueError(f'quantization/protocol mismatch in {path}')
        scope = [] if job['quant'] == 'fp16' else job['scopes']
        if set(d['quant'].get('scope', [])) != set(scope):
            raise ValueError(f'quantization scope mismatch in {path}')
        if job['quant'] in ('rtn', 'rtn_mixed') and (d['quant'].get('mode'), d['quant'].get('w_bits'), d['quant'].get('group_size')) != ('packed', 4, 128):
            raise ValueError(f'RTN precision/backend mismatch in {path}')
        if calibration_hash and d['quant'].get('calibration_sha256') != calibration_hash:
            raise ValueError(f'calibration mismatch in {path}')
        if (d['quant'].get('keep_selection') or {}).get('sha256') != keep_sha256(job):
            raise ValueError(f'keep list mismatch in {path}')
        if job['quant'] in {'awq', 'hsa'} and (d['quant'].get('artifact') or {}).get('artifact_sha256') != artifact_sha256(job):
            raise ValueError(f'{job["quant"]} artifact mismatch in {path}')
        determinism = ((d.get('run') or {}).get('versions') or {}).get('determinism') or {}
        if bool(determinism.get('deterministic')) != bool(job.get('deterministic')):
            raise ValueError(f'deterministic mode differs from the plan in {path}')
        conditions.add(matrix.condition_identity(d['policy'], d['quant'], d['protocol']))
        episodes = d['episodes']
        if len(episodes) != job['trials'] or [e['episode_idx'] for e in episodes] != list(range(job['trials'])):
            raise ValueError(f'incomplete/duplicate episodes in {path}')
        f = frozen[(job['suite'], task)]
        for ep in episodes:
            aux = ep.get('aux') or {}
            if plus:
                same = (ep['seed'] == job['seed'] and aux.get('initial_state_file_sha256') == f['init_sha256']
                        and (aux.get('liberoplus') or {}).get('manifest_sha256') == subset['sha256'])
            else:
                ref = f['episodes'][ep['episode_idx']]
                same = ep['seed'] == ref['seed'] and aux.get('initial_state_sha256') == ref['state_sha256']
            if not same:
                raise ValueError(f'episode identity mismatch in {path}')
            if ep['status'] not in {'success', 'timeout'}:
                raise ValueError(f'error/invalid episode in {path}')
        m = d['metrics']
        counts = {'n_episodes': len(episodes), 'n_success': sum(e['status'] == 'success' for e in episodes),
                  'n_timeout': sum(e['status'] == 'timeout' for e in episodes),
                  'n_error': 0, 'n_invalid': 0, 'n_policy_error': 0}
        if any(m.get(k) != value for k, value in counts.items()):
            raise ValueError(f'metric/episode mismatch in {path}')
        if d.get('run', {}).get('status') != 'ok':
            raise ValueError(f'run not finalized in {path}')
    if sorted(ids) != sorted(job['task_ids']) or len(conditions) != 1:
        raise ValueError(f'missing/extra/duplicate tasks or mixed conditions: {job["model"]}/{job["suite"]}')
    if plan['config']['profile'] == 'formal' and not plus:
        cells, problems = matrix.load_cells({job['quant']: [str(rollout_root(root, job))]})
        matrix.validate_episode_manifest(cells, problems, root / 'episode_manifest.json')
        cell = cells.get((job['model'], job['quant'], job['suite']))
        if problems or cell is None or not cell['complete']:
            raise ValueError(f'formal admission failed: {problems}')
    return paths


RESOURCE_SCHEMAS = {'embodiq/resource_bench/1', 'embodiq/resource_bench/2'}


def load_actions(root, bench):
    """The fixed-input actions a /2 resource result carries, digest-checked; None for /1."""
    meta = bench.get('actions')
    if not meta:
        return None
    path = root / 'resource_bench' / meta['file']
    if Path(meta['file']).name != meta['file'] or digest(path) != meta['sha256']:
        raise ValueError(f'resource actions changed or misplaced: {path}')
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def fidelity_rows(root, resources):
    """Per (model, method, suite) action fidelity against the same model's FP16 run.

    Unavailable rather than guessed when FP16 was not measured in this run or a
    side predates /2: the comparison is only meaningful on identical inputs.
    """
    out = {}
    models = {m for m, _ in resources}
    for model in models:
        ref_doc = resources.get((model, 'fp16'))
        ref = load_actions(root, ref_doc) if ref_doc else None
        for (m, method), doc in resources.items():
            if m != model or method == 'fp16':
                continue
            variant = load_actions(root, doc)
            if ref is None or variant is None:
                out[(model, method)] = None
                continue
            groups = {k: k.split('__', 1)[0] for k in variant}
            summary = compare_actions(ref, variant, groups)
            summary['verdict'] = headroom_verdict(model, summary)['verdict']
            out[(model, method)] = summary
    return out


def validate_resource(root, plan, model, method):
    path = root / 'resource_bench' / f'{model}_{method}.json'
    d = read(path)
    manifest = read(root / 'resource_bench/inputs_v1.json')
    if d.get('schema') not in RESOURCE_SCHEMAS or d.get('phase') != 'complete':
        raise ValueError('resource result incomplete')
    load_actions(root, d)
    if (d.get('model'), d.get('quant')) != (model, method):
        raise ValueError('resource model/method mismatch')
    if d.get('contended') is not False or d.get('contended_before') or d.get('contended_after'):
        raise ValueError('resource measurement was contended')
    if d.get('validation_only') is not False:
        raise ValueError('resource profile mismatch')
    if d.get('plan_sha256') != digest(root / 'plan.json'):
        raise ValueError('resource plan mismatch')
    if d.get('inputs_manifest_sha256') != manifest['manifest_sha256']:
        raise ValueError('resource input manifest mismatch')
    if d.get('warmup_queries') != 20 or d.get('measured_passes') != 3:
        raise ValueError('resource warmup/pass mismatch')
    if set(d['suites']) != set(plan['config']['benchmark']['suites']):
        raise ValueError('resource suites incomplete')
    for suite, b in d['suites'].items():
        job = next(j for j in plan['jobs'] if (j['model'], j['quant'], j['suite']) == (model, method, suite))
        p = read(rollout_records(root, job)[0])
        if Path(b['checkpoint']).resolve() != Path(job['checkpoint']).resolve():
            raise ValueError('resource checkpoint mismatch')
        if b['n_inputs'] != 50 or b['n_queries_measured'] != 150:
            raise ValueError('resource measurement count mismatch')
        if b['passes'] != 3:
            raise ValueError('resource passes mismatch')
        if b['chunk_size'] != p['policy']['chunk_size'] or b['replan_steps'] != p['policy']['default_replan_steps']:
            raise ValueError('resource action schedule mismatch')
        for key in ('model_id', 'torch_dtype'):
            if b['policy'][key] != p['policy'][key]:
                raise ValueError(f'resource policy {key} mismatch')
        if bool((b['policy'].get('extra') or {}).get('cuda_graphs')) != bool(job.get('cuda_graphs')):
            raise ValueError('resource CUDA-graph setting differs from the plan')
        if bool((d.get('determinism') or {}).get('deterministic')) != bool(job.get('deterministic')):
            raise ValueError('resource deterministic mode differs from the plan')
        if model == 'fastwam':
            for key in ('action_infer_mode', 'dataset_stats_sha256', 'compile_action_infer', 'sigma_shift', 'num_inference_steps', 'input_hw'):
                if b['policy']['extra'].get(key) != p['policy']['extra'].get(key):
                    raise ValueError(f'resource temporal/runtime {key} mismatch')
        if b['quant']['method'] != method or set(b['quant']['scope']) != set(p['quant']['scope']):
            raise ValueError('resource quant scope mismatch')
        if method != 'fp16' and b['quant']['spec_hash'] != p['quant']['spec_hash']:
            raise ValueError('resource quant spec mismatch')
        if b['quant'].get('calibration_sha256') != p['quant'].get('calibration_sha256'):
            raise ValueError('resource calibration mismatch')
        if method in {'awq', 'hsa'} and (b['quant'].get('artifact') or {}).get('artifact_sha256') != artifact_sha256(job):
            raise ValueError('resource artifact mismatch')
        if (b['quant'].get('keep_selection') or {}).get('sha256') != keep_sha256(job):
            raise ValueError('resource keep list mismatch')
        if any(not finite_positive(b['memory'].get(k)) for k in ('weights_bytes', 'peak_alloc_bytes', 'nvml_peak_bytes', 'load_peak_alloc_bytes')):
            raise ValueError('invalid resource memory metrics')
        if not finite_positive(b['latency']['query_s'].get('mean')) or not finite_positive(b['latency'].get('per_env_step_s')):
            raise ValueError('invalid resource latency metrics')
    return [path]


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or d.get(k) is None:
            return None
        d = d[k]
    return d


def efficiency_fields(bench):
    """Fixed-input efficiency columns; None wherever the source did not measure it."""
    q = _get(bench, 'latency', 'query_s') or {}
    acct = _get(bench, 'quant', 'accounting') or {}
    decisions = acct.get('by_decision') or {}
    total = acct.get('total_params')
    power = _get(bench, 'power') or {}
    ms = lambda v: None if v is None else v * 1000
    return {
        'query_p50_ms': ms(q.get('p50')), 'query_p95_ms': ms(q.get('p95')), 'query_p99_ms': ms(q.get('p99')),
        'inference_bound_hz': _get(bench, 'latency', 'control_freq_hz'),
        'mean_power_w': power.get('mean_w') if power.get('available') else None,
        'energy_per_action_mj': power['energy_per_action_j'] * 1000 if power.get('available') else None,
        'bits_per_param_in_scope': acct.get('bits_per_param_in_scope'),
        'compression_in_scope': acct.get('compression_in_scope'),
        'quantized_param_fraction': acct.get('quantized_param_fraction'),
        'int4_param_fraction': (decisions.get('int4', {}).get('params', 0) / total) if total else None,
        'int8_fallback_param_fraction': (decisions.get('int8', {}).get('params', 0) / total) if total else None,
        'checkpoint_disk_gib': bench['checkpoint_disk_bytes'] / 2**30 if bench and bench.get('checkpoint_disk_bytes') else None,
    }


def fidelity_fields(summary, suite):
    part = (summary or {}).get('by_group', {}).get(suite) or {}
    return {'action_mean_abs_err': part.get('mean_abs_err'),
            'action_mean_cos': part.get('mean_cos'),
            'gripper_agreement': part.get('gripper_agreement'),
            'fidelity_verdict': summary.get('verdict') if summary else None}


def artifact_sha256(job):
    """The artifact a quantized job must run with; None for FP16/RTN."""
    return digest(job['artifact']) if job['quant'] in {'awq', 'hsa'} else None


def keep_sha256(job):
    """The keep list a mixed-precision job must run with; None otherwise."""
    return digest(job['keep_file']) if job['quant'] == 'rtn_mixed' else None


def validate_quantize(root, plan, job, key='artifact'):
    """A generated artifact or keep list: present, matching its sidecar, for this model/suite."""
    out = Path(job[key])
    meta_path = out.with_name(out.name + '.json')
    if not out.is_file() or not meta_path.is_file():
        raise ValueError(f'quantize stage wrote no artifact: {out}')
    meta = read(meta_path)
    if meta.get('artifact_sha256') != digest(out):
        raise ValueError(f'artifact does not match its sidecar: {out}')
    if (meta.get('method'), meta.get('model_family'), meta.get('suite')) != (job['quant'], job['model'], job['suite']):
        raise ValueError(f'artifact is for another model/suite: {out}')
    return [out, meta_path]


def validate_stage(root, plan, stage):
    if stage['stage'] == 'quantize':
        return validate_quantize(root, plan, stage['job'])
    if stage['stage'] == 'select':
        return validate_quantize(root, plan, stage['job'], key='keep_file')
    if stage['stage'] == 'rollout':
        return validate_rollout(root, plan, stage['job'])
    if stage['stage'] == 'resource':
        return validate_resource(root, plan, stage['model'], stage['method'])
    names = (('report.json', 'report.md') if plan['config']['benchmark']['name'] == 'liberoplus' else
             ('report.json', 'report.md', 'cells.csv', 'tradeoffs.png', 'tradeoffs.svg'))
    paths = [root / 'report' / name for name in names]
    d = read(paths[0])
    if d['run_id'] != plan['run_id'] or d['problems'] or not d['complete']:
        raise ValueError('report did not pass admission')
    if d['plan_sha256'] != digest(root / 'plan.json'):
        raise ValueError('report plan mismatch')
    if not all(p.is_file() for p in paths):
        raise ValueError('report outputs missing')
    return paths


AGGREGATED_FIELDS = ('query_p95_ms', 'energy_per_action_mj', 'mean_power_w', 'bits_per_param_in_scope',
                     'compression_in_scope', 'action_mean_abs_err', 'gripper_agreement')


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


method_names_zh = {'rtn': 'RTN', 'rtn_mixed': 'RTN+敏感层bf16', 'awq': 'AWQ', 'hsa': 'HSA'}


def generate_report(root):
    root = Path(root).resolve()
    state, plan = read(root / 'run.json'), read(root / 'plan.json')
    if plan['config'].get('profile', 'formal') != 'formal':
        raise ValueError('only formal evaluation reports are supported')
    if state['plan_sha256'] != digest(root / 'plan.json'):
        raise ValueError('plan mismatch')
    if state.get('input_identity_sha256') != digest(root / 'input_identity.json'):
        raise ValueError('input identity mismatch')
    if plan['config']['benchmark']['name'] == 'liberoplus':
        return generate_robustness_report(root, state, plan)
    problems, rows = [], []
    if plan['config']['profile'] == 'formal':
        matrix = matrix_module()
        sources = {m: [str(root / 'results' / m)] for m in plan['config']['enabled_methods']}
        cells, issues = matrix.load_cells(sources)
        matrix.validate_episode_manifest(cells, issues, root / 'episode_manifest.json')
        expected_keys = {(j['model'], j['quant'], j['suite']) for j in plan['jobs']}
        if set(cells) != expected_keys or not all(c['complete'] for c in cells.values()):
            issues.append('requested formal cells are missing, extra or incomplete')
        problems.extend(issues)
    resources = {}
    for stage in state['jobs']:
        if stage['stage'] == 'report':
            continue
        try:
            if stage['status'] != 'complete':
                raise ValueError(f'stage status is {stage["status"]}')
            paths = validate_stage(root, plan, stage)
            if any(stage.get('outputs', {}).get(str(p)) != digest(p) for p in paths):
                raise ValueError('stage output changed after completion')
            if stage['stage'] == 'resource':
                resources[(stage['model'], stage['method'])] = read(paths[0])
        except (ValueError, KeyError, OSError, TypeError) as exc:
            problems.append(f'{stage["job_id"]}: {exc}')
    try:
        fidelity = fidelity_rows(root, resources)
    except (ValueError, KeyError, OSError) as exc:
        problems.append(f'fidelity: {exc}')
        fidelity = {}
    for job in plan['jobs']:
        files = rollout_records(root, job)
        episodes = []
        for path in files:
            try:
                episodes.extend(read(path)['episodes'])
            except (ValueError, KeyError, TypeError, OSError) as exc:
                problems.append(f'{path}: unreadable episodes: {exc}')
        n, ok = len(episodes), sum(ep['status'] == 'success' for ep in episodes)
        bench = resources.get((job['model'], job['quant']), {}).get('suites', {}).get(job['suite'])
        rows.append({'model': job['model'], 'method': job['quant'], 'suite': job['suite'],
                     'n_episodes': n, 'n_success': ok, 'success_rate': ok / n if n and not problems else None,
                     'query_ms': bench['latency']['query_s']['mean'] * 1000 if bench else None,
                     'per_action_ms': bench['latency']['per_env_step_s'] * 1000 if bench else None,
                     'steady_nvml_gib': bench['memory']['nvml_peak_bytes'] / 2**30 if bench else None,
                     'steady_alloc_gib': bench['memory']['peak_alloc_bytes'] / 2**30 if bench else None,
                     'load_alloc_gib': bench['memory']['load_peak_alloc_bytes'] / 2**30 if bench else None,
                     **efficiency_fields(bench),
                     **fidelity_fields(fidelity.get((job['model'], job['quant'])), job['suite']),
                     'result_files': [str(p) for p in files]})
    aggregates = []
    for model in plan['config']['models']:
        for method in plan['config']['enabled_methods']:
            selected = [r for r in rows if r['model'] == model and r['method'] == method]
            if not selected:
                continue   # e.g. a remote model, evaluated only as served
            good = not problems and all(r['success_rate'] is not None for r in selected)
            avg = sum(r['success_rate'] for r in selected) / len(selected) if good else None
            full = len(selected) == 4 and plan['config']['profile'] == 'formal'
            aggregates.append({'model': model, 'method': method,
                               'selected_suites_success_rate': avg,
                               'four_suite_macro_success_rate': avg if full else None,
                               # None for a remote model: nothing of it runs here to be measured
                               'steady_nvml_gib': max((r['steady_nvml_gib'] for r in selected
                                                       if r['steady_nvml_gib'] is not None), default=None) if good else None,
                               'query_ms': _mean([r['query_ms'] for r in selected]) if good else None,
                               'per_action_ms': _mean([r['per_action_ms'] for r in selected]) if good else None,
                               **{k: _mean([r[k] for r in selected]) if good else None for k in AGGREGATED_FIELDS}})
    for row in aggregates:
        base = next((r for r in aggregates if r['model'] == row['model'] and r['method'] == 'fp16'), None)
        row['delta_pp_vs_fp16'] = (100 * (row['selected_suites_success_rate'] - base['selected_suites_success_rate'])
                                    if base and row['selected_suites_success_rate'] is not None and base['selected_suites_success_rate'] is not None else None)
    doc = {'schema': 'embodiq/pipeline-report/1', 'run_id': plan['run_id'],
           'benchmark': plan['config']['benchmark']['name'], 'seed': plan['config']['seed'],
           'profile': plan['config']['profile'], 'formal': plan['config']['profile'] == 'formal' and not problems,
           'complete': not problems, 'plan_sha256': digest(root / 'plan.json'),
           'input_identity_sha256': digest(root / 'input_identity.json'),
           'n_episodes': sum(r['n_episodes'] for r in rows), 'cells': rows,
           'aggregates': aggregates, 'problems': problems,
           'pending_methods': [m for m in ('awq', 'hsa') if m not in plan['config']['enabled_methods']],
           'caveats': ['原精度配置名 fp16，实际模型使用 BF16。',
                       '只有四个集合的正式评测全部完成，才报告四集合平均成功率。',
                       '资源输入取自成功训练演示的开发观测，不代表失败状态分布。',
                       '动作步摊销推理耗时不是机器人端到端响应时间。',
                       '功耗为 NVML 整卡功耗，仅在独占显卡时可归因；能耗按固定输入的计时轮次积分。',
                       '动作误差与夹爪一致率为同一固定输入上量化模型相对原始精度的配对比较（不计时轮次），缺少原始精度测量时不报告。',
                       '量化方法的存储格式与执行内核各异，单次推理耗时可能高于原始精度。',
                       '推理耗时与功耗受同一服务器上其他用户 CPU 负载影响（独占的只是显卡）；同一评测内的方法之间可直接比较，'
                       '不同时间的评测之间不宜直接比较耗时。资源专测记录了测量前后的负载。',
                       '权重、输入与源码在启动/恢复时校验，外部文件运行期间必须保持不变。']}
    for change in state.get('code_changes', []):
        doc['caveats'].append(f'评测进行中更新过代码（{change["at"][:16].replace("T", " ")}，{len(change["changed_files"])} 个源码文件）：'
                              f'已完成的 {len(change["kept"])} 个阶段保留旧代码的结果，其余 {len(change["redone"])} 个阶段用新代码从头重跑；'
                              '各阶段对应的代码版本记录在 run.json。')
    shared = sorted({f"{j['model']}/{j['quant']}/{j['suite']}" for j in plan['jobs']
                     if any((read(f).get('run') or {}).get('contended') for f in rollout_records(root, j))})
    if shared:
        doc['caveats'].append(f'{len(shared)} 个组合的闭环评测与其他用户的进程共用过显卡（{"、".join(shared[:4])}'
                              f'{" 等" if len(shared) > 4 else ""}）：速度、显存与功耗只取自独占显卡的资源专测。'
                              '共用显卡时，约 1% 的回合会因微小数值差异走出不同轨迹（实测均为成功回合、完成步数不同），'
                              '成功率不受影响，但逐回合结果不保证与其他评测完全一致。')
    if plan['config'].get('runtime', {}).get('cuda_graphs'):
        doc['caveats'].append('VLA-Adapter 以 CUDA 图运行固定形状的模块（视觉编码器、投影层、语言模型各层、动作头）：'
                              '动作与常规执行逐位一致，推理耗时与功耗明显降低；其他模型按常规执行。')
    if plan['config'].get('runtime', {}).get('deterministic'):
        doc['caveats'].append('确定性模式：评测进程只使用确定性的 CUDA 算法（embodiq.core.determinism），'
                              '同一显卡型号、驱动与库版本下重复评测的逐回合结果应一致；'
                              '与非确定性模式下的结果相比，个别回合的完成步数可能不同。')
    triton = [m for m in plan['config']['enabled_methods']
              if m != 'fp16' and plan['config']['quantization'].get(m, {}).get('kernel') == 'triton']
    if triton:
        doc['caveats'].append(f'{"、".join(method_names_zh.get(m, m) for m in triton)} 使用融合 Triton 四位内核（embodiq.quant.triton_w4），'
                              '与默认 tinygemm 内核的量化方式相同、运算次序不同，结果按不同条件记录。')
    if 'rtn_mixed' in plan['config']['enabled_methods']:
        budget = plan['config']['quantization']['rtn_mixed'].get('budget', 0.02)
        doc['caveats'].append(f'RTN+敏感层bf16：每个模型与任务集合用开发帧（不含资源专测的固定输入）逐组评估量化敏感度，'
                              f'在 {budget:.0%} 参数预算内把最敏感的层保留为 bf16；保留层计入量化范围的比特/参数。')
    if 'awq' in plan['config']['enabled_methods']:
        doc['caveats'].append('AWQ 按官方算法（mit-han-lab/llm-awq）在训练演示校准帧上生成量化参数；'
                              '为适应稀疏激活，每通道激活统计设下限（最大值的 1%）。')
    out = root / 'report'
    out.mkdir(exist_ok=True)
    (out / 'report.json').write_text(json.dumps(doc, indent=2, ensure_ascii=False) + '\n')
    fields = [k for k in rows[0] if k != 'result_files']
    with (out / 'cells.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    title = 'EmbodiQ 评测结果' if doc['formal'] else '评测结果未完成'
    md = [f'# {title}', '', f'本次评测共 {doc["n_episodes"]:,} 回合。', '',
          '| 模型 | 方法 | 所选集合平均成功率 | 相对原始精度变化（百分点） | 运行峰值显存（GiB） | 单次推理耗时（毫秒） | P95 单次推理耗时（毫秒） | 每动作能耗（毫焦） | 量化范围比特/参数 | 动作平均绝对误差 | 夹爪一致率 |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    model_names = {'openvla': 'OpenVLA', 'vla_adapter': 'VLA-Adapter', 'fastwam': 'FastWAM'}
    method_names = {m: spec['label'] for m, spec in STANDARD_METHODS.items()}
    method_names.update(method_names_zh, fp16='原始精度')
    def fmt(x, multiplier=1):
        return '—' if x is None else f'{x * multiplier:.2f}'
    def fmt4(x):
        return '—' if x is None else f'{x:.4f}'
    for r in aggregates:
        md.append(f'| {model_names.get(r["model"], r["model"])} | {method_names.get(r["method"], r["method"])} | {fmt(r["selected_suites_success_rate"],100)} | {fmt(r["delta_pp_vs_fp16"])} | {fmt(r["steady_nvml_gib"])} | {fmt(r["query_ms"])} '
                  f'| {fmt(r["query_p95_ms"])} | {fmt(r["energy_per_action_mj"])} | {fmt(r["bits_per_param_in_scope"])} | {fmt4(r["action_mean_abs_err"])} | {fmt(r["gripper_agreement"],100)} |')
    md.extend(['', '成功率以百分比表示。单次推理耗时宜在同一模型内比较；运行峰值与加载峰值分别统计。',
               '', '![性能与资源对比](tradeoffs.png)', '', '## 数据说明', '',
               *[f'- {text}' for text in doc['caveats']], '',
               *([f'{"、".join(m.upper() for m in doc["pending_methods"])} 不包含在本次评测中。'] if doc['pending_methods'] else []),
               '', '<details><summary>实验编号</summary>', '', f'`{plan["run_id"]}`', '', '</details>'])
    if problems:
        md.extend(['', '需要处理的问题：', '', *[f'- {problem}' for problem in problems]])
    (out / 'report.md').write_text('\n'.join(md) + '\n')
    if not problems:
        plot(doc, out)
    return doc


def plot(doc, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = [('steady_nvml_gib', 'Steady-state NVML peak (GiB)'),
              ('per_action_ms', 'Inference cost per action step (ms)')]
    if any(r.get('energy_per_action_mj') is not None for r in doc['aggregates']):
        panels.append(('energy_per_action_mj', 'Energy per action (mJ, board power)'))
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), layout='constrained')
    colors = {'openvla': '#3567a7', 'vla_adapter': '#c36b27', 'fastwam': '#21866b'}
    for r in doc['aggregates']:
        for ax, (key, _) in zip(axes, panels):
            if r.get(key) is None:
                continue
            ax.scatter(r[key], r['selected_suites_success_rate'] * 100,
                       color=colors[r['model']], marker='o' if r['method'] == 'fp16' else 's',
                       label=f'{r["model"]} / {r["method"]}')
    for ax in axes:
        ax.set_ylabel('Selected-suite mean success (%)')
        ax.set_ylim(-3, 103)
        ax.grid(alpha=.2)
    for ax, (_, label) in zip(axes, panels):
        ax.set_xlabel(label)
    axes[-1].legend(fontsize=7)
    fig.suptitle('Managed evaluation')
    for ext in ('png', 'svg'):
        fig.savefig(out / f'tradeoffs.{ext}', dpi=160)
    plt.close(fig)


def _admitted_stages(root, plan, state, problems):
    for stage in state['jobs']:
        if stage['stage'] == 'report':
            continue
        try:
            if stage['status'] != 'complete':
                raise ValueError(f'stage status is {stage["status"]}')
            paths = validate_stage(root, plan, stage)
            if any(stage.get('outputs', {}).get(str(p)) != digest(p) for p in paths):
                raise ValueError('stage output changed after completion')
        except (ValueError, KeyError, OSError, TypeError) as exc:
            problems.append(f'{stage["job_id"]}: {exc}')


def generate_robustness_report(root, state, plan):
    """LIBERO-plus run: per model, the scene-robustness report (tools/report_robustness.py)."""
    from embodiq.benchmarks.liberoplus import load_manifest
    problems = []
    _admitted_stages(root, plan, state, problems)
    cfg = plan['config']
    suites = cfg['benchmark']['suites']
    manifest = load_manifest(plan['jobs'][0]['benchmark_manifest'])
    baseline_path = cfg['benchmark'].get('baseline')
    baseline = read(ROOT / baseline_path if not Path(baseline_path).is_absolute() else baseline_path) \
        if baseline_path else None
    rr = robustness_module()
    out_dir = root / 'report'
    out_dir.mkdir(exist_ok=True)
    reports, sections = {}, []
    if not problems:
        for model in cfg['models']:
            runs = {}
            for method in cfg['enabled_methods']:
                q = cfg['quantization'][method]
                name = method + (f"@{q.get('budget', 0.02):g}" if method == 'rtn_mixed' else '')
                runs[name] = [rollout_root(root, j) for j in plan['jobs'] if (j['model'], j['quant']) == (model, method)]
            try:
                doc = rr.report(manifest, model, runs, baseline, suites)
            except (ValueError, KeyError) as exc:
                problems.append(f'{model}: {exc}')
                continue
            (out_dir / f'robustness_{model}.json').write_text(json.dumps(doc, ensure_ascii=False, indent=1) + '\n')
            reports[model] = f'robustness_{model}.json'
            sections.append(rr.markdown(doc))
    doc = {'schema': 'embodiq/robustness-run/1', 'run_id': plan['run_id'], 'plan_sha256': state['plan_sha256'],
           'input_identity_sha256': state['input_identity_sha256'], 'benchmark': 'liberoplus',
           'manifest': manifest['name'], 'manifest_sha256': manifest['sha256'], 'suites': suites,
           'baseline': baseline['name'] if baseline else None, 'reports': reports,
           'problems': problems, 'complete': not problems}
    (out_dir / 'report.md').write_text('\n'.join(sections) if sections else
                                       '# Robustness report incomplete\n\n' + '\n'.join(f'- {p}' for p in problems) + '\n')
    (out_dir / 'report.json').write_text(json.dumps(doc, ensure_ascii=False, indent=1) + '\n')
    return doc


if __name__ == '__main__':
    result = generate_report(Path(sys.argv[1]))
    print(f'report: {Path(sys.argv[1]) / "report/report.md"}; problems={result["problems"]}')
    raise SystemExit(0 if result['complete'] else 1)
