"""Share the real workbench through a Cloudflare Quick Tunnel."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time

from embodiq import pipeline as p
from embodiq.web.access import AccessPassword, password_file
from embodiq.web.server import Server, Workbench

URL = re.compile(r'https://[a-z0-9]+(?:-[a-z0-9]+)*\.trycloudflare\.com')


def tunnel_url(text):
    match = URL.search(text)
    return match.group(0) if match else None


def serve_shared(config, runs_root, *, port=8770, state_dir='results/share',
                 secret_file=None, cloudflared=None, no_password=False):
    if no_password and secret_file is not None:
        raise ValueError('免登录模式不能同时指定口令文件')
    binary = cloudflared or shutil.which('cloudflared')
    if binary is None:
        candidate = Path.home() / '.local/bin/cloudflared'
        if candidate.is_file():
            binary = str(candidate)
    if not binary or not Path(binary).is_file():
        raise ValueError('未找到 cloudflared，请先安装，或使用 --cloudflared 指定路径')
    state_dir = Path(state_dir).resolve()
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if no_password:
        access = None
    else:
        secret_file = password_file(secret_file or state_dir / 'access-password.txt')
        access = AccessPassword(secret_file)
    app = Workbench(config, runs_root)
    app.capabilities()  # Reject invalid configuration before exposing a service.
    stop = threading.Event()
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for number in (signal.SIGINT, signal.SIGTERM):
            previous[number] = signal.signal(number, lambda *_: stop.set())
    status = {'status': 'starting', 'url': None, 'pid': os.getpid(),
              'authentication': 'none' if no_password else 'password',
              'username': access.username if access else None,
              'password_file': str(secret_file) if access else None,
              'runs_root': str(app.root)}
    process = None
    try:
        with p.lock(state_dir / '.share.lock'), p.lock(app.root / '.web-server.lock'):
            p._atomic(state_dir / 'status.json', status)
            with Server(('127.0.0.1', port), app, access=access,
                        allow_unauthenticated=no_password) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                status['local_url'] = f'http://127.0.0.1:{server.server_port}'
                log_path = state_dir / 'tunnel.log'
                # Empty config prevents unrelated user tunnel settings from
                # changing the target, hostname, or the authentication boundary.
                tunnel_config = state_dir / 'tunnel-config.yml'
                tunnel_config.write_text('{}\n')
                try:
                    with log_path.open('w') as log:
                        process = subprocess.Popen([str(binary), 'tunnel', '--config', str(tunnel_config),
                            '--no-autoupdate', '--protocol', 'http2', '--edge-ip-version', '4',
                            '--url', status['local_url']], stdout=log, stderr=subprocess.STDOUT)
                        status['tunnel_pid'] = process.pid
                        print('正在连接公网评测工作台…', flush=True)
                        deadline = time.monotonic() + 90
                        while not stop.is_set():
                            if process.poll() is not None:
                                raise RuntimeError(f'公网隧道已退出，请查看 {log_path}')
                            contents = log_path.read_text(errors='replace')
                            found = tunnel_url(contents)
                            if found and not status['url']:
                                server.set_public_origin(found)
                                status['url'] = found
                            if status['url'] and 'Registered tunnel connection' in contents:
                                status['status'] = 'running'
                                p._atomic(state_dir / 'status.json', status)
                                print('公网工作台：' + status['url'] + '/#create', flush=True)
                                if access:
                                    print('登录账号：' + access.username, flush=True)
                                    print('访问口令保存在：' + str(secret_file), flush=True)
                                else:
                                    print('免登录访问：持有链接的人可以直接提交和管理评测任务。', flush=True)
                                print('这是实际评测入口，任务使用本机显卡。关闭共享服务不会自动停止已提交任务。', flush=True)
                                break
                            if time.monotonic() > deadline:
                                raise RuntimeError(f'公网隧道连接超时，请查看 {log_path}')
                            stop.wait(.5)
                        while not stop.wait(1):
                            if process.poll() is not None:
                                raise RuntimeError(f'公网隧道已退出，请查看 {log_path}')
                finally:
                    if process is not None and process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill(); process.wait()
                    server.shutdown()
                    thread.join(timeout=5)
            status['status'] = 'stopped'
            p._atomic(state_dir / 'status.json', status)
    except Exception as error:
        status.update(status='failed', error=str(error))
        # Do not replace another live instance's status when a lock is busy.
        if not str(error).startswith('lock_busy:'):
            p._atomic(state_dir / 'status.json', status)
        raise
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
    return 0
