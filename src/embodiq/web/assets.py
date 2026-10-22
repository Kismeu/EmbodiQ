"""Disk-backed, resumable uploads. Uploaded code is stored, never imported.

Only a structurally complete checkpoint for a built-in adapter is selectable.
This check does not claim that tensor shapes or task performance are valid.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import time
import uuid

from embodiq import pipeline as p
from embodiq.config import MODELS, SUITES

CHUNK_BYTES = 4 * 1024 * 1024
MAX_FILES = 4096


class AssetError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def relative_name(value):
    if (not isinstance(value, str) or not value or len(value) > 512
            or '\\' in value or any(ord(c) < 32 for c in value)
            or any(part in {'', '.', '..'} or ':' in part for part in value.split('/'))
            or PurePosixPath(value).is_absolute()):
        raise AssetError('文件路径无效，请勿包含绝对路径或上级目录')
    return value


class AssetStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.limit = int(os.environ.get('EMBODIQ_UPLOAD_LIMIT_GIB', '100')) * 2**30
        if self.limit <= 0:
            raise ValueError('EMBODIQ_UPLOAD_LIMIT_GIB 必须大于零')

    def capabilities(self):
        return {'enabled': True, 'chunk_bytes': CHUNK_BYTES,
                'max_files': MAX_FILES, 'limit_bytes': self.limit}

    def path(self, asset_id):
        if not isinstance(asset_id, str) or not re.fullmatch(r'[0-9a-f]{32}', asset_id):
            raise AssetError('文件记录编号无效')
        path = self.root / asset_id
        if path.is_symlink() or not (path / 'asset.json').is_file():
            raise AssetError('找不到该文件记录', 404)
        return path

    def read(self, asset_id):
        return p.read(self.path(asset_id) / 'asset.json')

    def file_path(self, asset_id, row):
        root = self.path(asset_id) / 'files'
        target = root / relative_name(row['path'])
        if target.is_symlink() or not target.resolve().is_relative_to(root.resolve()):
            raise AssetError('文件路径无效')
        return target

    def describe(self, doc, *, details=False):
        result = {k: doc[k] for k in ('id', 'name', 'kind', 'family', 'suites', 'status',
                                      'total_bytes', 'created')}
        result.update(messages=doc.get('messages', []), sha256=doc.get('sha256'),
                      file_count=len(doc['files']))
        if details:
            result['files'] = [dict(row, uploaded=(self.file_path(doc['id'], row).stat().st_size
                               if self.file_path(doc['id'], row).exists() else 0)) for row in doc['files']]
        return result

    def listing(self):
        rows = []
        if self.root.exists():
            for path in sorted(self.root.glob('*/asset.json'), reverse=True):
                if path.parent.is_symlink():
                    continue
                doc = self.read(path.parent.name)
                if doc['status'] != 'cancelled':
                    rows.append(self.describe(doc))
        rows.sort(key=lambda row: (row['created'], row['id']), reverse=True)
        reserved = sum(row['total_bytes'] for row in rows)
        return {'assets': rows, **self.capabilities(), 'reserved_bytes': reserved,
                'available_bytes': max(0, self.limit - reserved)}

    def create(self, body):
        if not isinstance(body, dict) or set(body) - {'name', 'kind', 'family', 'suites', 'files'}:
            raise AssetError('上传信息包含未知字段')
        name, kind, family = body.get('name'), body.get('kind'), body.get('family')
        suites, files = body.get('suites', []), body.get('files')
        if not isinstance(name, str) or not name.strip() or len(name) > 100:
            raise AssetError('请填写文件名称（最多 100 字）')
        if kind not in {'checkpoint', 'model_code', 'quant_code'} or family not in MODELS | {'custom'}:
            raise AssetError('请选择文件类型和模型架构')
        if (not isinstance(suites, list) or any(not isinstance(s, str) for s in suites)
                or set(suites) - SUITES or len(suites) != len(set(suites))
                or (kind == 'checkpoint' and not suites)):
            raise AssetError('权重需指定适用的任务集合')
        if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
            raise AssetError(f'一次请选择 1–{MAX_FILES} 个文件')
        clean = []
        for row in files:
            if not isinstance(row, dict) or set(row) != {'path', 'size'}:
                raise AssetError('文件清单格式无效')
            path, size = relative_name(row['path']), row['size']
            if type(size) is not int or not 0 <= size <= self.limit:
                raise AssetError('文件大小超出上限')
            clean.append({'path': path, 'size': size})
        paths = {r['path'] for r in clean}
        if len(paths) != len(clean) or any(str(parent) in paths for name in paths
                                          for parent in PurePosixPath(name).parents if str(parent) != '.'):
            raise AssetError('文件清单含重复或相互冲突的路径')
        size = sum(r['size'] for r in clean)
        self.root.mkdir(parents=True, exist_ok=True)
        with p.lock(self.root / '.registry.lock'):
            reserved = sum(p.read(f)['total_bytes'] for f in self.root.glob('*/asset.json')
                           if p.read(f)['status'] != 'cancelled')
            if reserved + size > self.limit:
                raise AssetError('上传空间不足，请取消未完成的上传或联系管理员扩容', 413)
            if shutil.disk_usage(self.root).free < size + 2**30:
                raise AssetError('服务器磁盘空间不足', 413)
            asset_id = uuid.uuid4().hex
            root = self.root / asset_id
            (root / 'files').mkdir(parents=True)
            doc = dict(id=asset_id, name=name.strip(), kind=kind, family=family, suites=suites,
                       status='uploading', total_bytes=size, files=clean,
                       created=time.strftime('%FT%T%z'))
            p._atomic(root / 'asset.json', doc)
        return self.describe(doc, details=True)

    def append(self, asset_id, index, offset, stream, length):
        root = self.path(asset_id)
        if type(index) is not int or type(offset) is not int or offset < 0:
            raise AssetError('分片位置无效')
        if not 0 < length <= CHUNK_BYTES:
            raise AssetError('每个上传分片需为 1 字节至 4 MiB', 413)
        with p.lock(root / '.upload.lock'):
            doc = self.read(asset_id)
            if doc['status'] != 'uploading':
                raise AssetError('上传已封存或取消，不能修改', 409)
            if not 0 <= index < len(doc['files']):
                raise AssetError('文件编号无效')
            row = doc['files'][index]
            path = self.file_path(asset_id, row)
            current = path.stat().st_size if path.exists() else 0
            if offset != current or offset + length > row['size']:
                raise AssetError('上传位置不一致，请读取进度后重试', 409)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Truncated chunks are rolled back: retry always starts at an acknowledged offset.
            with path.open('ab') as target:
                try:
                    remaining = length
                    while remaining:
                        block = stream.read(min(remaining, 256 * 1024))
                        if not block:
                            raise AssetError('上传中断，请重试')
                        target.write(block)
                        remaining -= len(block)
                    target.flush()
                except (OSError, AssetError):
                    target.truncate(offset)
                    raise
        return {'uploaded': offset + length}

    def small_json(self, asset_id, name):
        path = self.file_path(asset_id, {'path': name})
        if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
            raise AssetError(f'{name} 缺失或过大')
        value = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value, dict):
            raise AssetError(f'{name} 应为 JSON 对象')
        return value

    def validate_checkpoint(self, doc):
        names = {r['path'] for r in doc['files']}
        family, asset_id = doc['family'], doc['id']
        if family == 'custom':
            return ['新模型架构尚未适配：需对接图像、指令、机器人状态、动作输出和量化范围。'], {}
        if family == 'fastwam':
            weights = [n for n in names if Path(n).suffix in {'.pt', '.pth', '.ckpt'}]
            stats = [n for n in names if n.endswith(('_dataset_stats.json', 'dataset_statistics.json', 'dataset_stats.json'))]
            if len(weights) != 1 or len(stats) != 1:
                return ['FastWAM 需包含一个 .pt/.pth/.ckpt 权重和一个 dataset_stats.json 归一化文件。'], {}
            self.small_json(asset_id, stats[0])
            return [], {'checkpoint': weights[0], 'dataset_stats': stats[0]}
        required = {'config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'dataset_statistics.json'}
        missing = sorted(required - names)
        if missing:
            return ['缺少文件：' + '、'.join(missing) + '。请选择完整的权重目录。'], {}
        cfg = self.small_json(asset_id, 'config.json')
        self.small_json(asset_id, 'preprocessor_config.json')
        self.small_json(asset_id, 'tokenizer_config.json')
        if cfg.get('model_type') != 'openvla' or cfg.get('quantization_config'):
            return ['当前适配要求原始精度的 OpenVLA / VLA-Adapter 权重，暂不支持不同架构或预量化格式。'], {}
        if not names & {'tokenizer.json', 'tokenizer.model', 'vocab.json'}:
            return ['缺少分词器文件：tokenizer.json、tokenizer.model 或 vocab.json。'], {}
        if not any(Path(n).suffix == '.safetensors' for n in names):
            return ['主模型权重请使用 safetensors 格式；其他格式可保存，但暂不自动运行。'], {}
        if not names & {'model.safetensors', 'model.safetensors.index.json'}:
            return ['缺少 model.safetensors 或 model.safetensors.index.json，请使用完整的标准权重目录。'], {}
        # HF index paths must never point outside this immutable upload.
        for index in (n for n in names if n.endswith('.safetensors.index.json')):
            mapping = self.small_json(asset_id, index).get('weight_map', {})
            if not isinstance(mapping, dict) or not mapping:
                return ['权重分片索引缺少 weight_map。'], {}
            for shard in mapping.values():
                if relative_name(shard) not in names or not shard.endswith('.safetensors'):
                    return ['权重分片索引引用了缺失或不支持的文件。'], {}
        stats = self.small_json(asset_id, 'dataset_statistics.json')
        if family == 'openvla' and any(s not in stats and s + '_no_noops' not in stats for s in doc['suites']):
            return ['归一化统计未覆盖所选任务集合，请检查 dataset_statistics.json 或缩小适用范围。'], {}
        if family == 'vla_adapter':
            for component in ('action_head', 'proprio_projector'):
                if sum('/' not in n and component in n and 'checkpoint' in n and n.endswith('.pt') for n in names) != 1:
                    return [f'VLA-Adapter Pro 需包含一个 {component}--checkpoint.pt 文件。'], {}
        return [], {'checkpoint': '.'}

    def complete(self, asset_id):
        root = self.path(asset_id)
        with p.lock(root / '.upload.lock'):
            doc = self.read(asset_id)
            if doc['status'] in {'ready', 'pending', 'incomplete'}:
                return self.describe(doc)
            if doc['status'] != 'uploading':
                raise AssetError('上传已取消', 409)
            for row in doc['files']:
                path = self.file_path(asset_id, row)
                if row['size'] == 0:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch(exist_ok=True)
                if not path.is_file() or path.stat().st_size != row['size']:
                    raise AssetError('尚有文件未上传完成，请继续上传', 409)
            if doc['kind'] == 'checkpoint':
                try:
                    messages, entry = self.validate_checkpoint(doc)
                except (ValueError, UnicodeError) as exc:
                    messages, entry = [f'配置检查未通过：{exc}'], {}
                status = 'ready' if entry else ('pending' if doc['family'] == 'custom' else 'incomplete')
            else:
                messages = (['代码已保存，尚未执行。需实现模型的加载、重置与动作输出接口，并确认图像、指令、机器人状态和量化范围。']
                            if doc['kind'] == 'model_code' else
                            ['代码已保存，尚未执行。需对接量化回调、校准输入及量化范围，输出量化记录并通过任务验证。'])
                entry, status = {}, 'pending'
            for row in doc['files']:
                row['sha256'] = p.digest(self.file_path(asset_id, row))
            identity = hashlib.sha256(json.dumps(doc['files'], sort_keys=True).encode()).hexdigest()
            doc.update(status=status, messages=messages, entry=entry, sha256=identity)
            p._atomic(root / 'asset.json', doc)
            return self.describe(doc)

    def cancel(self, asset_id):
        root = self.path(asset_id)
        with p.lock(self.root / '.registry.lock'), p.lock(root / '.upload.lock'):
            doc = self.read(asset_id)
            if doc['status'] not in {'uploading', 'pending', 'incomplete'}:
                raise AssetError('已封存的文件不能在网页删除，以免影响已有评测', 409)
            doc['status'] = 'cancelled'
            p._atomic(root / 'asset.json', doc)
            shutil.rmtree(root / 'files')
        return {'id': asset_id, 'status': 'cancelled'}

    def apply(self, cfg, weights):
        if not isinstance(weights, dict) or set(weights) - set(cfg['models']):
            raise AssetError('权重来源必须属于本次所选模型')
        identities = {}
        for family, suites in weights.items():
            if not isinstance(suites, dict) or set(suites) - set(cfg['benchmark']['suites']):
                raise AssetError('权重来源必须属于本次所选任务集合')
            for suite, asset_id in suites.items():
                doc = self.read(asset_id)
                if doc['status'] != 'ready' or doc['kind'] != 'checkpoint' or doc['family'] != family or suite not in doc['suites']:
                    raise AssetError('所选权重尚不可用，或与模型、任务集合不匹配')
                base = self.path(asset_id) / 'files'
                cfg['models'][family].setdefault('checkpoints', {})[suite] = str((base / doc['entry']['checkpoint']).resolve())
                if doc['entry'].get('dataset_stats'):
                    cfg['models'][family].setdefault('dataset_stats_by_suite', {})[suite] = str(base / doc['entry']['dataset_stats'])
                identities[asset_id] = {'name': doc['name'], 'sha256': doc['sha256'],
                                        'manifest': str(self.path(asset_id) / 'asset.json')}
        if identities:
            cfg['uploaded_assets'] = identities
            cfg['uploaded_weight_sources'] = {family: dict(suites) for family, suites in weights.items()}
            # Applies to both rollouts and resource workers, including a mixed run.
            for row in cfg['models'].values():
                row['safe_weight_loading'] = True
