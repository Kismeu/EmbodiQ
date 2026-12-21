"""Build a validated embodiq/quant-artifact/1 AWQ W4G128 artifact from a shared ActivationCollector file."""
import hashlib, json, sys, time
from pathlib import Path
import torch

sys.path.insert(0, "/workspace/emb_env/VLA-Adapter")
sys.path.insert(0, "/workspace/embodiq/src")

from embodiq.quant.artifact import FORMAT, tensor_sha256
from embodiq.quant.awq_search import IMPLEMENTATION, search_input_scale
from embodiq.quant.spec import QuantSpec
from embodiq.quant.walker import plan_quantization, find_linear_leaves
from embodiq.entry.run_adapter import MODEL_SCOPES
from experiments.robot.libero.run_libero_eval import GenerateConfig, initialize_model, check_unnorm_key

CHECKPOINT = Path("/workspace/emb_env/checkpoints/LIBERO-Long-Pro")
CALIB = Path("/workspace/embodiq/results/vla_adapter_long_calib_512.pt")
OUT = Path("/workspace/embodiq/results/vla_adapter_long_awq_512.pt")


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    cfg = GenerateConfig(
        model_family="openvla",
        pretrained_checkpoint=str(CHECKPOINT),
        task_suite_name="libero_10",
        num_images_in_input=2,
        num_open_loop_steps=1,
        use_l1_regression=True,
        use_minivlm=True,
        use_pro_version=True,
        env_img_res=256,
    )
    model, action_head, proprio, _, _ = initialize_model(cfg)
    check_unnorm_key(cfg, model)
    roots = {"model": model, "action_head": action_head, "proprio_projector": proprio}
    scopes = set(MODEL_SCOPES["vla_adapter"])
    spec = QuantSpec(method="awq", group_size=128)
    report = plan_quantization(roots, "vla_adapter", spec, enabled_scopes=scopes)
    targets = [r for r in report.layers if r.decision == "int4"]
    modules = {}
    for rn, r in roots.items():
        if r is not None:
            for ln, m in find_linear_leaves(r).items():
                modules[f"{rn}.{ln}"] = m

    calib = torch.load(CALIB, map_location="cpu", weights_only=True)
    layers = {}
    scaled_count = 0
    for i, rec in enumerate(targets, 1):
        layer = modules[rec.name]
        if rec.name in calib and calib[rec.name]["samples"].shape[0] >= 4:
            samp = calib[rec.name]["samples"]
            half = max(1, samp.shape[0] // 2)
            act = {"samples": samp[:half], "mean_abs": samp[:half].float().abs().mean(0)}
            xv = samp[half:]
            res = search_input_scale(layer.weight, act, group_size=128, validation=xv)
            scale = res["scale"].detach().cpu().float()
            if res["ratio"] != 0:
                scaled_count += 1
        else:
            scale = torch.ones(layer.in_features, dtype=torch.float32)
        layers[rec.name] = {
            "weight_sha256": tensor_sha256(layer.weight),
            "bias_sha256": tensor_sha256(layer.bias),
            "input_scale": scale,
            "clip_max": None,
        }
        if i % 100 == 0:
            print(f"  AWQ searched {i}/{len(targets)} (non-RTN={scaled_count})", flush=True)

    ckpt_hash = hashlib.sha256(json.dumps({p.name: sha_file(p) for p in sorted(CHECKPOINT.rglob("*")) if p.is_file() and ".back." not in p.name}, sort_keys=True).encode()).hexdigest()
    payload = {
        "format": FORMAT,
        "method": "awq",
        "implementation": IMPLEMENTATION,
        "implementation_version": "2-calib512",
        "producer_code_sha256": sha_file(Path(__file__)),
        "model_family": "vla_adapter",
        "suite": "libero_10",
        "w_bit": 4,
        "group_size": 128,
        "source_checkpoint_sha256": ckpt_hash,
        "calibration": {"manifest_sha256": sha_file(CALIB), "n_calibration": 256, "n_development": 256, "source": str(CALIB)},
        "scope": sorted(scopes),
        "layers": layers,
        "created": time.strftime("%FT%T%z"),
    }
    torch.save(payload, OUT)
    print(f"SAVED AWQ ARTIFACT {OUT} layers={len(layers)} non_rtn={scaled_count}", flush=True)


if __name__ == "__main__":
    main()
