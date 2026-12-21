# 扩展量化与 Benchmark

在诊断 provider 或应用入口导入注册模块，装饰器就会生效。下面两个例子共 10 行。

```python
from embodiq.quant.registry import register_method
@register_method("static_e4m3", w_bit=8, format="fp8")
def static_e4m3(layer, spec, inputs):
    from embodiq.quant.fp8 import FP8Linear
    return FP8Linear(layer, inputs, dynamic=False, simulated=spec.simulated)
from embodiq.benchmarks.registry import register_benchmark
@register_benchmark("pick")
def episodes(rows):
    for task, idx, reward in rows:
        yield "pick", task, idx, reward > 0
```

构造器收到原始 Linear、QuantSpec 和校准输入，返回带 dequantized() 的线性层。
spec.simulated 为真时走独立数值参考路径。注册项默认 W4，format 区分 FP8 和 INT8。
原生环境工厂可用 register_benchmark(BenchmarkAdapter(name, episodes, factory, protocol))。
get_benchmark("pick").write_jsonl(path, rows) 生成可直接传给 embodiq compare 的逐局记录。

## 一次跑完整诊断

将注册代码和下面的函数存为 demo.py。例子中的分数仅用于演示接口。

```python
def case():
    import torch
    model = torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.Linear(128, 64))
    x = torch.randn(32, 128)
    name = "static_e4m3"
    return dict(model=model.eval(), groups={"A": ["0"], "B": ["1"]}, inputs=x, calibration=x / 2,
                methods=[name], benchmark="pick", paired={name: ([(0, 0, 1)], [(0, 0, 0)])},
                latency_cells={name: dict(fp_fp=.9, q_fp=.8, fp_q=.85, q_q=.7)})
```

```sh
PYTHONPATH=. embodiq diagnose --provider demo:case --out diagnosis.md
PYTHONPATH=. embodiq diagnose --provider demo:case --json --out diagnosis.json
PYTHONPATH=tools embodiq diagnose --provider pi05_cross_module_probe:case --methods fp8
```

groups 指定模块名到线性层路径的映射。inputs 和 calibration 可为张量、位置参数元组或关键字字典。
drift_inputs 增加扰动输入，probes 选择对照 FP 校准输出峰值的层。
options 按方法传参，layer_kwargs 按方法和层传入 AWQ 等已校准的参数。
paired 的值也可用 compare_sources 的关键字字典来读取运行目录、JSONL 或基线切片。
measure(models, inputs) 可返回各方法的毫秒 p50，FP 基准键为 fp16。
延迟矩阵四格按策略、时延命名。只有提供实测闭环分数才会计算成功率效应。
