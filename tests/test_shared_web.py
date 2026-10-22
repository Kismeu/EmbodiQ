"""Shared HTTP authorization and actual controller lifecycle (CPU fixtures)."""
import base64
from http.client import HTTPConnection
import json
from pathlib import Path
import threading

import pytest

from embodiq.web.access import AccessPassword, password_file, public_origin
from embodiq.web.server import Server
from embodiq.web.share import tunnel_url
from test_web import app, body, cpu_worker, wait_until


@pytest.fixture
def shared(app, tmp_path, request):
    no_password = getattr(request, 'param', False)
    secret_file = password_file(tmp_path / 'access.txt')
    secret = secret_file.read_text().strip()
    auth = 'Basic ' + base64.b64encode(('embodiq:' + secret).encode()).decode()
    server = Server(('127.0.0.1', 0), app,
                    access=None if no_password else AccessPassword(secret_file),
                    allow_unauthenticated=no_password)
    origin = 'https://real-evaluation.trycloudflare.com'
    server.set_public_origin(origin)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def request(path, payload=None, *, authenticated=not no_password, headers=None):
        connection = HTTPConnection('127.0.0.1', server.server_port, timeout=10)
        values = {'Host': 'real-evaluation.trycloudflare.com', 'Origin': origin,
                  'Content-Type': 'application/json', 'X-Embodiq-Token': app.token}
        if authenticated:
            values['Authorization'] = auth
        values.update(headers or {})
        try:
            connection.request('POST' if payload is not None else 'GET', path,
                               body=json.dumps(payload) if payload is not None else None, headers=values)
            response = connection.getresponse()
            data = response.read()
            return response.status, dict(response.getheaders()), (json.loads(data) if
                response.getheader('Content-Type', '').startswith('application/json') else data)
        finally:
            connection.close()
    yield request
    server.shutdown(); server.server_close(); thread.join(timeout=5)


@pytest.mark.parametrize('path,payload', [('/', None), ('/app.js', None), ('/style.css', None),
    ('/api/capabilities', None), ('/api/gpus', None), ('/api/gpu-memory', None),
    ('/api/runs', None), ('/api/runs', body()), ('/api/preview', body()),
    ('/api/runs/anything/cancel', {}), ('/api/runs/anything/report/report.md', None)])
def test_anonymous_cannot_read_or_control(shared, app, path, payload):
    status, headers, data = shared(path, payload, authenticated=False)
    assert status == 401
    assert headers['WWW-Authenticate'].startswith('Basic realm="EmbodiQ"')
    assert app.token not in json.dumps(data)
    assert list(app.root.iterdir()) == []


@pytest.mark.parametrize('headers,status', [
    ({'Authorization': 'Basic invalid'}, 401),
    ({'Authorization': 'Bearer not-the-password'}, 401),
    ({'Origin': 'https://attacker.invalid'}, 403),
    ({'Origin': 'http://real-evaluation.trycloudflare.com'}, 403),
    ({'Host': 'attacker.invalid', 'X-Forwarded-Host': 'real-evaluation.trycloudflare.com'}, 403),
    ({'X-Embodiq-Token': ''}, 403),
])
def test_authentication_does_not_replace_csrf_or_origin_checks(shared, app, headers, status):
    assert shared('/api/runs', body(), headers=headers)[0] == status
    assert list(app.root.iterdir()) == []


@pytest.mark.parametrize('shared', [False, True], indirect=True, ids=['password', 'no-password'])
def test_shared_requests_use_real_workbench(shared, app, cpu_worker):
    status, _, html = shared('/')
    assert status == 200 and '开始评测'.encode() in html
    assert b'demo-data' not in html and b'guide.js' not in html
    status, _, capabilities = shared('/api/capabilities')
    assert status == 200 and capabilities['csrf_token'] == app.token
    assert shared('/api/preview', body())[2]['episodes'] == 500
    status, _, run = shared('/api/runs', body())
    assert status == 202
    run_id = run['run_id']
    wait_until(lambda: app.status(run_id)['active'])
    assert shared('/api/runs/' + run_id + '/cancel', {})[0] == 202
    wait_until(lambda: not app.status(run_id)['active'])
    assert shared('/api/runs/' + run_id + '/resume', {'gpu': 0})[0] == 202
    wait_until(lambda: app.status(run_id)['phase'] == 'complete' and not app.status(run_id)['active'])
    assert shared('/api/runs/' + run_id + '/report')[0] == 200


@pytest.mark.parametrize('shared', [True], indirect=True)
def test_no_password_still_checks_origin_and_csrf(shared, app):
    status, headers, _ = shared('/')
    assert status == 200 and 'WWW-Authenticate' not in headers
    assert shared('/api/preview', body())[0] == 200
    assert shared('/api/runs', body(), headers={'Origin': 'https://attacker.invalid'})[0] == 403
    assert shared('/api/runs', body(), headers={'X-Embodiq-Token': ''})[0] == 403
    assert list(app.root.iterdir()) == []


def test_generated_password_is_private_stable_and_not_plaintext_in_auth_object(tmp_path):
    path = password_file(tmp_path / 'password')
    content = path.read_text()
    assert len(content.strip()) >= 24 and path.stat().st_mode & 0o777 == 0o600
    assert password_file(path).read_text() == content
    access = AccessPassword(path)
    assert content.strip() not in repr(vars(access))
    path.chmod(0o644)
    with pytest.raises(ValueError, match='600'):
        AccessPassword(path)


@pytest.mark.parametrize('value', ['http://public.test', 'https://user:pass@public.test',
    'https://public.test/path', 'https://public.test?token=1', 'https://public.test#x',
    'https://*.test', 'https://'])
def test_invalid_public_origin(value):
    with pytest.raises(ValueError):
        public_origin(value)


def test_local_server_cannot_be_shared_without_auth(app):
    with Server(('127.0.0.1', 0), app) as server:
        with pytest.raises(ValueError, match='口令'):
            server.set_public_origin('https://public.test')


def test_tunnel_parser_reads_only_generated_hostname():
    assert tunnel_url('INFO https://developers.cloudflare.com/tunnel') is None
    assert tunnel_url('| https://actual-live-workbench.trycloudflare.com |') == 'https://actual-live-workbench.trycloudflare.com'
