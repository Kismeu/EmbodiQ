"""Artifact-level comparability. Missing legacy declarations are warnings."""
from __future__ import annotations

import json
from pathlib import Path

from embodiq.core.compare import _key, _records

FACTORS = ("quantizer", "scope", "format", "group_size", "calibration_source", "kernel")


def _count(decisions):
    return sum(d["n"] for k, d in decisions.items() if k != "bf16")


def _coverage(meta, report):
    """Compare layer identities, or counts for compact QuantReport accounting."""
    expected = meta.get("declared_layers", report.get("declared_layers"))
    artifact_count = meta.get("artifact", {}).get("n_layers")
    if expected is None and "by_decision" in meta:
        expected = _count(meta["by_decision"])
    actual = report.get("actual_layers", report.get("matched_layers", report.get("quantized_layers")))
    # The native artifact covers INT4 only, unlike the report which includes INT8 fallback.
    int4 = report.get("by_decision", {}).get("int4", {}).get("n")
    if "layers" in report:
        hits = [r for r in report["layers"] if r["decision"] != "bf16"]
        actual = [r["name"] for r in hits]
        int4 = sum(r["decision"] == "int4" for r in hits)
        scopes = {r["scope"] for r in hits if "scope" in r}
        declared = meta.get("scope")
        if scopes and declared and scopes != ({declared} if isinstance(declared, str) else set(declared)):
            return "quant_report scope mismatch"
    if actual is None:
        actual = _count(report.get("by_decision", {}))
    if not actual and meta.get("quantizer") not in ("fp16", "bf16", "none"):
        return "zero quantization coverage"
    if artifact_count is not None and artifact_count != (int4 if int4 is not None else _size(actual)):
        return "artifact INT4 layer count mismatch"
    if expected is not None:
        normalize = set if not isinstance(expected, int) and not isinstance(actual, int) else _size
        if normalize(expected) != normalize(actual):
            return "declared_layers mismatch"


def _size(value):
    return value if isinstance(value, int) else len(value)


def _ids(ids):
    return {json.dumps(i, sort_keys=True) for i in ([ids] if isinstance(ids, str) else ids)}


def validate_pair(baseline_meta, variant_meta, baseline_episodes, variant_episodes):
    """Accept key mappings, key sequences or JSONL-style rows; audit SHA per suite."""
    errors, warnings = [], []
    keys, hashes, tune, test = [], {}, set(), set()
    checks = {"factors": {}, "coverage": {}}
    unknown = False
    for side, meta, episodes in (("baseline", baseline_meta, baseline_episodes),
                                  ("variant", variant_meta, variant_episodes)):
        raw = [_key(k) if isinstance(k, dict) else k for k in episodes]
        valid = {k for k in raw if k and len(k) == 3 and None not in k}
        if len(raw) != len(valid):
            errors.append(f"{side}: duplicate or missing episode key")
        keys.append(valid)
        suites = {key[0] for key in valid}
        missing, audited = set(), 0
        for record in (meta if isinstance(meta, list) else [meta or {}]):
            m = {**record, **record.get("meta", {})}
            m = {**m.get("policy", {}), **m.get("quant", {}), **m, **m.get("factors", {})}
            artifact = m.get("artifact", {})
            sha = {v for v in (m.get("checkpoint_sha256"), artifact.get("source_checkpoint_sha256")) if v}
            unknown |= not sha
            suite = m.get("suite", m.get("task_suite", m.get("suite_name")))
            for s in [suite] if suite else suites:
                hashes.setdefault(s, set()).update(sha)
            m.setdefault("quantizer", m.get("method", artifact.get("method")))
            bits = m.get("w_bits", m.get("w_bit", artifact.get("w_bit")))
            if bits:
                m.setdefault("format", f"W{bits}")
            calib = artifact.get("calibration", {})
            m.setdefault("calibration_source", calib.get("source") or calib.get("manifest_sha256") or m.get("calibration_sha256"))
            for field in ("scope", "group_size"):
                m.setdefault(field, artifact.get(field))
            fields = {key: m.get(key) for key in FACTORS}
            checks["factors"][side] = fields
            missing.update(key for key, value in fields.items() if value is None)

            split = m.get("split", {})
            for name, ids in split.items():
                name = name.removesuffix("_ids")
                if name in ("calibration", "calib", "selection", "select", "tuning"):
                    tune.update(_ids(ids))
                elif name in ("test", "final_test"):
                    test.update(_ids(ids))
            report = m.get("quant_report", m if "by_decision" in m else None)
            if report is not None:
                audited += 1
                problem = _coverage(m, report)
                if problem:
                    errors.append(f"{side}: {problem}")
        if missing:
            warnings.append(f"{side}: unknown factors {', '.join(sorted(missing))}")
        checks["coverage"][side] = audited

    a, b = keys
    checks["unpaired_count"] = len(a ^ b)
    if a != b or not a:
        errors.append(f"episode keys: unpaired_count={len(a ^ b)}, paired={len(a & b)}")
    mismatch = [s for s, values in hashes.items() if len(values) > 1]
    checks["checkpoint_sha256"] = "mismatch" if mismatch else "unknown" if unknown else "match"
    if mismatch:
        errors.append(f"checkpoint_sha256 mismatch: {sorted(mismatch)}")
    if unknown:
        warnings.append("checkpoint_sha256 unknown")
    checks["split_overlap"] = len(tune & test)
    if tune & test:
        errors.append(f"split leakage: {len(tune & test)} calibration/selection IDs in test")
    return {"status": "INVALID" if errors else "VALID", "errors": list(dict.fromkeys(errors)),
            "warnings": warnings, "checks": checks, "unpaired_count": len(a ^ b)}


def _load(source, model, method, variant):
    path = Path(source)
    sidecar = path / "meta.json" if path.is_dir() else path.with_suffix(".meta.json")
    common = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    metas, pairs, reports = [], [], {}
    last = None
    for record, key, ok in _records(path, model, method, variant):
        if ok is not None:
            pairs.append((key, ok))
        if record is last:
            continue
        last = record
        m = {**common, **record}
        if "_report_path" in record:
            report = record["_report_path"]
            if report not in reports and report.is_file():
                reports[report] = json.loads(report.read_text())
            if report in reports:
                m["quant_report"] = reports[report]
        metas.append(m)
    return metas or [common], pairs


def _validated_pair(baseline, variant, baseline_model=None, baseline_method=None,
                    baseline_variant=None, variant_model=None, variant_method=None, variant_variant=None):
    left, a = _load(baseline, baseline_model, baseline_method, baseline_variant)
    right, b = _load(variant, variant_model, variant_method, variant_variant)
    result = validate_pair(left, right, (k for k, _ in a), (k for k, _ in b))
    return {k: v for k, v in a if k}, {k: v for k, v in b if k}, result


def validate_sources(baseline, variant, **kwargs):
    return _validated_pair(baseline, variant, **kwargs)[2]
