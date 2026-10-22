"""Password authentication for the explicitly shared workbench."""
from __future__ import annotations

import base64
import binascii
import hashlib
import os
from pathlib import Path
import re
import secrets
import stat
from urllib.parse import urlsplit


def public_origin(value: str) -> str:
    parsed = urlsplit(value)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
            or parsed.path not in ('', '/') or parsed.query or parsed.fragment
            or not re.fullmatch(r'[a-zA-Z0-9.-]+(?::[0-9]+)?', parsed.netloc)):
        raise ValueError('公网地址必须是 HTTPS 网址，不含路径、用户名或查询参数')
    return 'https://' + parsed.netloc.lower()


def password_file(path: str | Path) -> Path:
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(secrets.token_urlsafe(24) + '\n')
    if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('访问口令必须保存在普通文件中')
    if path.stat().st_mode & 0o077:
        raise ValueError(f'口令文件权限需为 600：chmod 600 {path}')
    return path


class AccessPassword:
    username = 'embodiq'

    def __init__(self, path: str | Path):
        secret = password_file(path).read_text().strip()
        if not 16 <= len(secret) <= 256 or any(ord(c) < 33 for c in secret):
            raise ValueError('访问口令需为 16–256 个非空白字符')
        self._expected = hashlib.sha256((self.username + ':' + secret).encode()).digest()

    def accepts(self, header: str | None) -> bool:
        if not header or len(header) > 1024:
            return False
        scheme, _, value = header.partition(' ')
        if scheme.lower() != 'basic':
            return False
        try:
            supplied = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error):
            return False
        return secrets.compare_digest(hashlib.sha256(supplied).digest(), self._expected)
