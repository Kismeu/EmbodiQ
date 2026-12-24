"""User-facing command line entry point for the unified evaluation harness.

The project script is intentionally a thin dispatcher.  Model-specific
evaluation remains in :mod:`embodiq.entry.evaluate`, while environment checks
remain in :mod:`embodiq.ctl.doctor`; this keeps the CLI independent from any
particular quantizer implementation.
"""

from __future__ import annotations

import argparse
import sys

from embodiq.quant.registry import METHODS


def gpu_list(text: str) -> list[int]:
    """'0' or '0,1,3' -> distinct nonnegative GPU indices, in the given order."""
    try:
        gpus = [int(x) for x in text.split(',') if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('GPU 编号需为整数，多张用逗号分隔') from exc
    if not gpus or any(g < 0 for g in gpus) or len(set(gpus)) != len(gpus):
        raise argparse.ArgumentTypeError('GPU 编号需为不重复的非负整数')
    return gpus


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embodiq",
        description="统一 VLA/WAM 适配、量化评测和环境检查入口",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    web = sub.add_parser('web', help='启动本地 Web/API 评测工作台')
    web.add_argument('--config', default='configs/stage_fp16_rtn.json')
    web.add_argument('--runs-root', default='results/platform')
    web.add_argument('--port', type=int, default=8765)

    share = sub.add_parser('share', help='通过公网地址启动真实评测工作台')
    share.add_argument('--config', default='configs/stage_fp16_rtn.json')
    share.add_argument('--runs-root', default='results/platform')
    share.add_argument('--port', type=int, default=8770)
    share.add_argument('--state-dir', default='results/share')
    share_access = share.add_mutually_exclusive_group()
    share_access.add_argument('--password-file', default=None)
    share_access.add_argument('--no-password', action='store_true', help='允许访客免登录提交和管理评测任务')
    share.add_argument('--cloudflared', default=None, help='cloudflared 可执行文件路径')

    sub.add_parser('capabilities', help='列出自动评测已支持和待接入的方法')
    launch = sub.add_parser('launch', help='一键执行：预检、闭环评测、资源专测、报告')
    launch.add_argument('path', help='实验配置 JSON/YAML')
    launch.add_argument('--models', nargs='+', choices=('openvla', 'vla_adapter', 'fastwam'))
    launch.add_argument('--methods', nargs='+', choices=tuple(sorted({'fp16', 'rtn_mixed', 'awq-llm', 'rtn-llm', 'rtn-all'} | set(METHODS))))
    launch.add_argument('--suites', nargs='+')
    launch.add_argument('--profile', choices=('formal',), default=None)
    launch.add_argument('--gpu', type=gpu_list, default=[0], help='显卡编号；多张用逗号分隔，如 0,1')
    launch.add_argument('--record', choices=('off', 'failures', 'all'), default=None,
                        help='诊断录制：为回合保存视频与可重放轨迹（failures 仅保留失败回合）')
    launch.add_argument('--wait-seconds', type=float, default=0, help='GPU 忙碌时最多等待秒数；超时保留可恢复状态')
    launch.add_argument('--out-root', default=None)
    launch.add_argument('--name', default=None, help='评测名称（显示在工作台的任务列表中）')
    launch.add_argument('--dry-run', action='store_true', help='只显示计划，不创建运行或占用 GPU')
    resume_run = sub.add_parser('resume-run', help='恢复整个一键评测流程，跳过已校验完成阶段')
    resume_run.add_argument('path')
    resume_run.add_argument('--gpu', type=gpu_list, default=[0], help='显卡编号；多张用逗号分隔，如 0,1')
    resume_run.add_argument('--wait-seconds', type=float, default=0)
    resume_run.add_argument('--accept-code-change', action='store_true',
                            help='源码改动后继续：已完成阶段保留，未完成阶段用新代码从头重跑')
    rescue = sub.add_parser('rescue', help='差分测试：在量化失败回合中由原始精度接管，定位关键失败点')
    rescue.add_argument('path', help='一键评测运行目录（需开启诊断录制）')
    rescue.add_argument('--model', required=True, choices=('openvla', 'vla_adapter', 'fastwam'))
    rescue.add_argument('--method', default='rtn', choices=tuple(sorted(set(METHODS) | {'rtn_mixed', 'awq-llm', 'rtn-llm', 'rtn-all'})))
    rescue.add_argument('--suite', required=True)
    rescue.add_argument('--gpu', type=int, default=0)
    rescue.add_argument('--tasks', default='', help='逗号分隔的任务编号，默认全部')
    rescue.add_argument('--mode', default='backward', choices=('backward', 'scan'))
    rescue.add_argument('--stride', type=int, default=None, help='采样间隔（默认 backward 为 4，scan 为 1）')
    rescue.add_argument('--record-branch', action='store_true', help='录制关键点处原始精度接管的分支')
    rescue.add_argument('--allow-shared-gpu', action='store_true', help='显卡上有其他进程时仍然运行')
    rescue.add_argument('--dry-run', action='store_true')

    bk = sub.add_parser("bench-kernel", help="实测本机 CUDA 设备 batch=1 量化核延迟与峰值显存")
    bk.add_argument("--checkpoint", default="/workspace/emb_env/checkpoints/LIBERO-Long-Pro")
    bk.add_argument("--model", default="vla_adapter")
    bk.add_argument("--warmup", type=int, default=10)
    bk.add_argument("--iters", type=int, default=40)
    bk.add_argument("--out", default=None)

    doctor = sub.add_parser("doctor", help="运行模型环境预检")
    doctor.add_argument("--family", required=True,
                        choices=("openvla", "adapter", "fastwam"))
    doctor.add_argument("--json", type=str, default=None)

    # Disable the dispatcher-level help flag for this pass-through command so
    # ``embodiq evaluate --help`` reaches the real evaluator and shows its full
    # model/quantization options.
    config = sub.add_parser("validate-config", help="校验统一实验配置")
    config.add_argument("path")

    plan = sub.add_parser("plan", help="展开配置为可执行任务清单")
    plan.add_argument("path")
    plan.add_argument("--out", default=None)

    run = sub.add_parser("run", help="创建带状态的实验运行目录")
    run.add_argument("path")
    run.add_argument("--out-root", default=None)

    status = sub.add_parser("status", help="查看实验运行状态")
    status.add_argument("path")

    preflight = sub.add_parser("preflight", help="检查运行计划的模型、权重和量化工件")
    preflight.add_argument("path")

    execute = sub.add_parser("execute", help="执行运行中的一个任务")
    execute.add_argument("path")
    execute.add_argument("--job-id", required=True)
    execute.add_argument("--gpu", type=int, default=0)

    resume = sub.add_parser("resume", help="恢复并执行运行中的一个任务")
    resume.add_argument("path")
    resume.add_argument("--job-id", required=True)
    resume.add_argument("--gpu", type=int, default=0)

    stop = sub.add_parser("stop", help="请求停止一个托管运行")
    stop.add_argument("path")

    report = sub.add_parser("report", help="从逐任务结果生成统一矩阵报告")
    report.add_argument("--out", default=None)
    report.add_argument('--run', default=None, help='只汇总指定自动评测运行')

    compare = sub.add_parser("compare", help="配对比较两份逐回合运行记录")
    validate = sub.add_parser("validate", help="校验两份运行记录的可比性")
    for cmd in (compare, validate):
        cmd.add_argument("baseline")
        cmd.add_argument("variant")
        cmd.add_argument("--baseline-model", "--base-model", dest="baseline_model")
        cmd.add_argument("--baseline-method", "--base-method", dest="baseline_method")
        cmd.add_argument("--baseline-variant")
        cmd.add_argument("--variant-model")
        cmd.add_argument("--variant-method")
        cmd.add_argument("--variant-variant")
        cmd.add_argument("--json", action="store_true", dest="json_output")
        cmd.add_argument("--out")
    compare.add_argument("--max-n10-rate", type=float, default=0.05)

    diagnose = sub.add_parser("diagnose", help="统一精度、核、漂移、时延和逐局诊断")
    diagnose.add_argument("--provider", required=True, help="Python module:callable returning run_diagnosis kwargs")
    diagnose.add_argument("--methods", nargs="+", help="选择注册的量化方法")
    diagnose.add_argument("--out", default=None)
    diagnose.add_argument("--json", action="store_true", dest="json_output")

    evaluate = sub.add_parser(
        "evaluate",
        help="运行统一 LIBERO 评测；其余参数原样传给评测入口",
        add_help=False,
    )
    evaluate.add_argument("args", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # The evaluator owns a large, model-specific argument surface.  Dispatch
    # it before the small top-level parser so its ``--help`` and all option
    # validation are preserved verbatim.
    import json
    if raw and raw[0] == "evaluate":
        from embodiq.entry.evaluate import main as evaluate_main

        return int(evaluate_main(raw[1:]))

    args = _parser().parse_args(raw)
    if args.command in ("compare", "validate"):
        from pathlib import Path
        from embodiq.core.compare import compare_sources, render_markdown
        from embodiq.core.validator import validate_sources
        kwargs = {k: v for k, v in vars(args).items() if k.startswith(("baseline_", "variant_"))}
        if args.command == "validate":
            result = validate_sources(args.baseline, args.variant, **kwargs)
            text = "\n".join([result["status"], *result["errors"], *result["warnings"]])
        else:
            result = compare_sources(args.baseline, args.variant, max_n10_rate=args.max_n10_rate, **kwargs)
            text = render_markdown(result)
        if args.json_output:
            text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
        return int(result.get("status") == "INVALID")
    if args.command == "diagnose":
        from importlib import import_module
        from pathlib import Path
        from embodiq.core.diagnose import render_json, render_markdown, run_diagnosis
        module, function = args.provider.split(":", 1)
        payload = getattr(import_module(module), function)()
        if args.methods:
            payload["methods"] = args.methods
        report = run_diagnosis(**payload)
        text = render_json(report) if args.json_output else render_markdown(report)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    if args.command == 'share':
        from embodiq.web.share import serve_shared
        return serve_shared(args.config, args.runs_root, port=args.port, state_dir=args.state_dir,
                            secret_file=args.password_file, cloudflared=args.cloudflared,
                            no_password=args.no_password)
    if args.command == 'web':
        from embodiq.web.server import serve
        serve(args.config, args.runs_root, args.port)
        return 0
    if args.command == 'rescue':
        import subprocess
        from pathlib import Path
        from embodiq.pipeline import gpu_processes, read
        from embodiq.runner import rescue_command
        root = Path(args.path)
        plan = read(root / 'plan.json')
        job = next((j for j in plan['jobs'] if (j['model'], j['quant'], j['suite']) == (args.model, args.method, args.suite)), None)
        if job is None:
            raise ValueError(f'run has no {args.model}/{args.method}/{args.suite} rollout')
        if plan['config'].get('record', 'off') == 'off':
            raise ValueError('run was not recorded; launch with --record failures to enable rescue')
        cmd, env = rescue_command(job, rollout=root / 'results' / args.method / args.model / args.suite,
                                  gpu=args.gpu, mode=args.mode, stride=args.stride, tasks=args.tasks,
                                  record_branch=args.record_branch)
        if args.dry_run:
            print(json.dumps({'command': cmd}, ensure_ascii=False, indent=2))
            return 0
        others = gpu_processes(args.gpu)
        if others and not args.allow_shared_gpu:
            print(f'GPU {args.gpu} is used by {len(others)} other process(es); choose an idle GPU '
                  f'or pass --allow-shared-gpu', file=sys.stderr)
            return 2
        return subprocess.run(cmd, env=env, check=False).returncode
    if args.command in {'capabilities', 'launch', 'resume-run'}:
        from embodiq.pipeline import (capabilities, prepare_config, create_pipeline, execute_pipeline)
        if args.command == 'capabilities':
            print(json.dumps(capabilities(), ensure_ascii=False, indent=2))
            return 0
        if args.wait_seconds < 0:
            raise ValueError('wait-seconds must be nonnegative')
        if args.command == 'resume-run':
            return execute_pipeline(args.path, gpus=args.gpu, resume=True, wait_seconds=args.wait_seconds,
                                    accept_code_change=args.accept_code_change)
        config = prepare_config(args.path, models=args.models, methods=args.methods,
                                suites=args.suites, profile=args.profile, record=args.record)
        if args.dry_run:
            from embodiq.config import build_plan
            jobs = build_plan(config)
            print(json.dumps({'profile': config['profile'], 'rollout_jobs': len(jobs),
                              'resource_jobs': (len(config['models']) * len(config['enabled_methods'])
                                                if config['resource'].get('measure', True) else 0),
                              'report_jobs': 1, 'jobs': jobs}, ensure_ascii=False, indent=2))
            return 0
        from embodiq.web.server import APIError, clean_name
        try:
            name = clean_name(args.name)  # checked before the run exists
        except APIError as exc:
            raise SystemExit(f'--name: {exc.message}') from None
        path, state = create_pipeline(config, args.out_root)
        if name:
            from embodiq.runner import _atomic
            _atomic(path / 'meta.json', {'name': name})
        print(f'run: {path}', flush=True)
        return execute_pipeline(path, gpus=args.gpu, wait_seconds=args.wait_seconds)
    if args.command == "validate-config":
        from embodiq.config import validate_file
        config = validate_file(args.path)
        print(f"valid: {args.path} ({config.get('name', 'unnamed')})")
        return 0

    if args.command == "run":
        from embodiq.runner import create_run
        run_dir, state = create_run(args.path, args.out_root)
        print(f"created: {run_dir}")
        print(f"planned jobs: {len(state['jobs'])}")
        return 0

    if args.command in {"execute", "resume"}:
        from embodiq.runner import execute_job, load_run
        if load_run(args.path).get('schema') == 'embodiq/pipeline/1':
            raise ValueError('use resume-run to resume an automatic pipeline')
        return int(execute_job(args.path, args.job_id, gpu=args.gpu, resume=(args.command == "resume")))

    if args.command == "stop":
        from embodiq.pipeline import SCHEMA, read, request_stop
        from pathlib import Path
        if read(Path(args.path) / 'run.json').get('schema') == SCHEMA:
            print(json.dumps(request_stop(args.path), ensure_ascii=False))
            return 0
        from embodiq.runner import stop_run
        state = stop_run(args.path)
        print(json.dumps({"run_id": state.get("run_id"), "phase": state.get("phase")}, ensure_ascii=False))
        return 0

    if args.command == "report":
        import subprocess
        from pathlib import Path
        root = Path(__file__).resolve().parents[3]
        if args.run:
            if args.out:
                raise ValueError('--run reports are written inside that run; do not use --out')
            from embodiq.pipeline import read, lock, digest
            run = Path(args.run).resolve()
            with lock(run / '.controller.lock'):
                state = read(run / 'run.json')
                plan = read(run / 'plan.json')
                if state['plan_sha256'] != digest(run / 'plan.json'):
                    raise ValueError('plan changed')
                if state['phase'] == 'complete':
                    for stage in state['jobs']:
                        if not stage.get('outputs') or any(not Path(p).is_file() or digest(p) != h
                                                         for p, h in stage['outputs'].items()):
                            raise ValueError('saved outputs changed; report is not verified')
                    print(str(run / 'report/report.md'))
                    return 0
                from embodiq.runner import command_for_job
                _, env = command_for_job(plan['jobs'][0], output=run, gpu=0)
                return subprocess.run([plan['jobs'][0]['python'], '-m', 'embodiq.pipeline_report', str(run)],
                                      env=env, cwd=root).returncode
        cmd = [sys.executable, str(root / "tools" / "report_matrix.py")]
        if args.out:
            cmd += ["--out", args.out]
        return int(subprocess.run(cmd, cwd=root).returncode)

    if args.command == "status":
        from embodiq.runner import load_run, summarize_run
        state = load_run(args.path)
        if state.get('schema') == 'embodiq/pipeline/1':
            from pathlib import Path
            print(json.dumps({'run_id': state['run_id'], 'phase': state['phase'],
                              'stop_requested': (Path(args.path) / 'STOP_REQUESTED').exists(),
                              'reasons': state.get('reasons', []),
                              'summary': summarize_run(state),
                              'jobs': [{k: j[k] for k in ('job_id', 'status', 'attempts', 'log', 'error') if k in j}
                                       for j in state['jobs']]}, ensure_ascii=False, indent=2))
            return 0
        print(json.dumps({"run_id": state.get("run_id"), "phase": state.get("phase"), "summary": summarize_run(state)}, ensure_ascii=False))
        return 0

    if args.command == "preflight":
        from embodiq.runner import load_run, preflight_job
        state = load_run(args.path)
        if state.get('schema') == 'embodiq/pipeline/1':
            from pathlib import Path
            from embodiq.pipeline import read, pipeline_preflight
            reasons = pipeline_preflight(read(Path(args.path) / 'plan.json'))
            print(json.dumps({'ready': not reasons, 'reasons': reasons}, ensure_ascii=False, indent=2))
            return 2 if reasons else 0
        rows = []
        for job in state.get("jobs", []):
            reasons = preflight_job(job)
            rows.append({"job_id": job["job_id"], "model": job["model"],
                         "suite": job["suite"], "quant": job["quant"],
                         "ready": not reasons, "reasons": reasons})
        payload = {"run_id": state.get("run_id"), "ready": sum(r["ready"] for r in rows),
                   "blocked": sum(not r["ready"] for r in rows), "jobs": rows}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["blocked"] == 0 else 2

    if args.command == "plan":
        import json
        from embodiq.config import build_plan, validate_file
        config = validate_file(args.path)
        jobs = build_plan(config)
        payload = {"schema": "embodiq/experiment-plan/1", "config": args.path, "jobs": jobs}
        text = json.dumps(payload, indent=2, ensure_ascii=False)
        if args.out:
            from pathlib import Path
            Path(args.out).write_text(text + "\n")
        else:
            print(text)
        print(f"planned jobs: {len(jobs)}", file=sys.stderr)
        return 0

    if args.command == "bench-kernel":
        import subprocess
        cmd = [sys.executable, str(Path(__file__).resolve().parents[3] / "tools" / "bench_kernel.py"),
               "--checkpoint", str(args.checkpoint), "--model", args.model,
               "--warmup", str(args.warmup), "--iters", str(args.iters)]
        if args.out:
            cmd += ["--out", str(args.out)]
        return subprocess.call(cmd)
    if args.command == "doctor":
        from embodiq.ctl.doctor import main as doctor_main

        forwarded = ["--family", args.family]
        if args.json is not None:
            forwarded.extend(["--json", args.json])
        return int(doctor_main(forwarded))

    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
