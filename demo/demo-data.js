window.EMBODIQ_DEMO = {
  "capabilities": {
    "models": [
      "openvla",
      "vla_adapter",
      "fastwam"
    ],
    "methods": {
      "fp16": "ready",
      "rtn": "ready",
      "rtn_mixed": "ready",
      "awq": "ready",
      "hsa": "pending"
    },
    "awq_generated_for": [
      "fastwam",
      "openvla",
      "vla_adapter"
    ],
    "benchmark": "libero",
    "profiles": [
      "formal"
    ],
    "execution": "local, sequential, exclusive GPU",
    "fastwam_mode": "first_frame",
    "suites": [
      "libero_spatial",
      "libero_object",
      "libero_goal",
      "libero_10"
    ],
    "csrf_token": "read-only-demo",
    "default_gpu": 0
  },
  "runs": [
    {
      "run_id": "formal_history_v3",
      "phase": "complete",
      "saved_phase": "complete",
      "active": false,
      "source": "archive",
      "created": "LIBERO 四类任务",
      "profile": "formal",
      "models": [
        "openvla",
        "vla_adapter",
        "fastwam"
      ],
      "methods": [
        "fp16",
        "rtn"
      ],
      "suites": [
        "libero_spatial",
        "libero_object",
        "libero_goal",
        "libero_10"
      ],
      "n_episodes": 12000,
      "reasons": [],
      "stop_requested": false,
      "completed": 0,
      "total": 0,
      "jobs": []
    }
  ],
  "reports": {
    "formal_history_v3": {
      "schema": "embodiq/showcase-report/1",
      "run_id": "formal_history_v3",
      "profile": "formal",
      "formal": true,
      "complete": true,
      "n_episodes": 12000,
      "cells": [
        {
          "model": "fastwam",
          "method": "fp16",
          "suite": "libero_10",
          "n_episodes": 500,
          "n_success": 468,
          "success_rate": 0.936,
          "query_ms": 326.95943222691614,
          "per_action_ms": 32.69594322269161,
          "steady_nvml_gib": 24.013671875,
          "steady_alloc_gib": 23.256680965423584,
          "load_alloc_gib": 23.132872104644775
        },
        {
          "model": "fastwam",
          "method": "fp16",
          "suite": "libero_goal",
          "n_episodes": 500,
          "n_success": 487,
          "success_rate": 0.974,
          "query_ms": 314.38731418301666,
          "per_action_ms": 31.43873141830166,
          "steady_nvml_gib": 24.013671875,
          "steady_alloc_gib": 23.256680965423584,
          "load_alloc_gib": 23.132872104644775
        },
        {
          "model": "fastwam",
          "method": "fp16",
          "suite": "libero_object",
          "n_episodes": 500,
          "n_success": 496,
          "success_rate": 0.992,
          "query_ms": 300.91055020689964,
          "per_action_ms": 30.091055020689964,
          "steady_nvml_gib": 24.013671875,
          "steady_alloc_gib": 23.256680965423584,
          "load_alloc_gib": 23.132872104644775
        },
        {
          "model": "fastwam",
          "method": "fp16",
          "suite": "libero_spatial",
          "n_episodes": 500,
          "n_success": 485,
          "success_rate": 0.97,
          "query_ms": 305.10620728755987,
          "per_action_ms": 30.510620728755992,
          "steady_nvml_gib": 24.017578125,
          "steady_alloc_gib": 23.258222103118896,
          "load_alloc_gib": 23.126478672027588
        },
        {
          "model": "fastwam",
          "method": "rtn",
          "suite": "libero_10",
          "n_episodes": 500,
          "n_success": 472,
          "success_rate": 0.944,
          "query_ms": 370.7182419858873,
          "per_action_ms": 37.07182419858873,
          "steady_nvml_gib": 16.744140625,
          "steady_alloc_gib": 15.246236324310303,
          "load_alloc_gib": 30.957090854644775
        },
        {
          "model": "fastwam",
          "method": "rtn",
          "suite": "libero_goal",
          "n_episodes": 500,
          "n_success": 485,
          "success_rate": 0.97,
          "query_ms": 374.4408661437531,
          "per_action_ms": 37.444086614375315,
          "steady_nvml_gib": 16.744140625,
          "steady_alloc_gib": 15.246236324310303,
          "load_alloc_gib": 30.957090854644775
        },
        {
          "model": "fastwam",
          "method": "rtn",
          "suite": "libero_object",
          "n_episodes": 500,
          "n_success": 497,
          "success_rate": 0.994,
          "query_ms": 367.0784846382836,
          "per_action_ms": 36.70784846382836,
          "steady_nvml_gib": 16.744140625,
          "steady_alloc_gib": 15.246236324310303,
          "load_alloc_gib": 30.957090854644775
        },
        {
          "model": "fastwam",
          "method": "rtn",
          "suite": "libero_spatial",
          "n_episodes": 500,
          "n_success": 483,
          "success_rate": 0.966,
          "query_ms": 369.0317499823868,
          "per_action_ms": 36.90317499823868,
          "steady_nvml_gib": 16.720703125,
          "steady_alloc_gib": 15.244054317474365,
          "load_alloc_gib": 30.950697422027588
        },
        {
          "model": "openvla",
          "method": "fp16",
          "suite": "libero_10",
          "n_episodes": 500,
          "n_success": 261,
          "success_rate": 0.522,
          "query_ms": 203.82643000533182,
          "per_action_ms": 203.82643000533182,
          "steady_nvml_gib": 15.01171875,
          "steady_alloc_gib": 14.424176216125488,
          "load_alloc_gib": 14.098716735839844
        },
        {
          "model": "openvla",
          "method": "fp16",
          "suite": "libero_goal",
          "n_episodes": 500,
          "n_success": 391,
          "success_rate": 0.782,
          "query_ms": 204.6856214913229,
          "per_action_ms": 204.6856214913229,
          "steady_nvml_gib": 14.97265625,
          "steady_alloc_gib": 14.412747859954834,
          "load_alloc_gib": 14.098716735839844
        },
        {
          "model": "openvla",
          "method": "fp16",
          "suite": "libero_object",
          "n_episodes": 500,
          "n_success": 446,
          "success_rate": 0.892,
          "query_ms": 208.7239444690446,
          "per_action_ms": 208.7239444690446,
          "steady_nvml_gib": 15.01171875,
          "steady_alloc_gib": 14.415369510650635,
          "load_alloc_gib": 14.098716735839844
        },
        {
          "model": "openvla",
          "method": "fp16",
          "suite": "libero_spatial",
          "n_episodes": 500,
          "n_success": 441,
          "success_rate": 0.882,
          "query_ms": 212.06911441559592,
          "per_action_ms": 212.06911441559592,
          "steady_nvml_gib": 15.01171875,
          "steady_alloc_gib": 14.422394752502441,
          "load_alloc_gib": 14.090496063232422
        },
        {
          "model": "openvla",
          "method": "rtn",
          "suite": "libero_10",
          "n_episodes": 500,
          "n_success": 249,
          "success_rate": 0.498,
          "query_ms": 324.1944394508998,
          "per_action_ms": 324.1944394508998,
          "steady_nvml_gib": 6.701171875,
          "steady_alloc_gib": 5.567902565002441,
          "load_alloc_gib": 15.07809829711914
        },
        {
          "model": "openvla",
          "method": "rtn",
          "suite": "libero_goal",
          "n_episodes": 500,
          "n_success": 378,
          "success_rate": 0.756,
          "query_ms": 312.30028878276545,
          "per_action_ms": 312.30028878276545,
          "steady_nvml_gib": 6.701171875,
          "steady_alloc_gib": 5.555878639221191,
          "load_alloc_gib": 15.07809829711914
        },
        {
          "model": "openvla",
          "method": "rtn",
          "suite": "libero_object",
          "n_episodes": 500,
          "n_success": 439,
          "success_rate": 0.878,
          "query_ms": 315.218724993368,
          "per_action_ms": 315.218724993368,
          "steady_nvml_gib": 6.701171875,
          "steady_alloc_gib": 5.559164524078369,
          "load_alloc_gib": 15.07809829711914
        },
        {
          "model": "openvla",
          "method": "rtn",
          "suite": "libero_spatial",
          "n_episodes": 500,
          "n_success": 413,
          "success_rate": 0.826,
          "query_ms": 323.4862208366394,
          "per_action_ms": 323.4862208366394,
          "steady_nvml_gib": 6.689453125,
          "steady_alloc_gib": 5.566346168518066,
          "load_alloc_gib": 15.070964813232422
        },
        {
          "model": "vla_adapter",
          "method": "fp16",
          "suite": "libero_10",
          "n_episodes": 500,
          "n_success": 477,
          "success_rate": 0.954,
          "query_ms": 65.38428232073784,
          "per_action_ms": 8.17303529009223,
          "steady_nvml_gib": 4.47265625,
          "steady_alloc_gib": 3.549811840057373,
          "load_alloc_gib": 3.3819541931152344
        },
        {
          "model": "vla_adapter",
          "method": "fp16",
          "suite": "libero_goal",
          "n_episodes": 500,
          "n_success": 487,
          "success_rate": 0.974,
          "query_ms": 62.769575876494244,
          "per_action_ms": 7.8461969845617805,
          "steady_nvml_gib": 4.458984375,
          "steady_alloc_gib": 3.5419511795043945,
          "load_alloc_gib": 3.3819541931152344
        },
        {
          "model": "vla_adapter",
          "method": "fp16",
          "suite": "libero_object",
          "n_episodes": 500,
          "n_success": 497,
          "success_rate": 0.994,
          "query_ms": 66.76925268645088,
          "per_action_ms": 8.34615658580636,
          "steady_nvml_gib": 4.111328125,
          "steady_alloc_gib": 3.5442442893981934,
          "load_alloc_gib": 3.3819541931152344
        },
        {
          "model": "vla_adapter",
          "method": "fp16",
          "suite": "libero_spatial",
          "n_episodes": 500,
          "n_success": 490,
          "success_rate": 0.98,
          "query_ms": 64.59930296366413,
          "per_action_ms": 8.074912870458016,
          "steady_nvml_gib": 4.119140625,
          "steady_alloc_gib": 3.550358295440674,
          "load_alloc_gib": 3.3735694885253906
        },
        {
          "model": "vla_adapter",
          "method": "rtn",
          "suite": "libero_10",
          "n_episodes": 500,
          "n_success": 468,
          "success_rate": 0.936,
          "query_ms": 83.41344796742003,
          "per_action_ms": 10.426680995927503,
          "steady_nvml_gib": 3.4921875,
          "steady_alloc_gib": 1.8549480438232422,
          "load_alloc_gib": 3.9898681640625
        },
        {
          "model": "vla_adapter",
          "method": "rtn",
          "suite": "libero_goal",
          "n_episodes": 500,
          "n_success": 438,
          "success_rate": 0.876,
          "query_ms": 83.02270049229264,
          "per_action_ms": 10.37783756153658,
          "steady_nvml_gib": 3.48046875,
          "steady_alloc_gib": 1.8471875190734863,
          "load_alloc_gib": 3.9898681640625
        },
        {
          "model": "vla_adapter",
          "method": "rtn",
          "suite": "libero_object",
          "n_episodes": 500,
          "n_success": 476,
          "success_rate": 0.952,
          "query_ms": 91.40771140034,
          "per_action_ms": 11.4259639250425,
          "steady_nvml_gib": 3.1328125,
          "steady_alloc_gib": 1.849452018737793,
          "load_alloc_gib": 3.9898681640625
        },
        {
          "model": "vla_adapter",
          "method": "rtn",
          "suite": "libero_spatial",
          "n_episodes": 500,
          "n_success": 493,
          "success_rate": 0.986,
          "query_ms": 86.7705771389107,
          "per_action_ms": 10.846322142363837,
          "steady_nvml_gib": 3.166015625,
          "steady_alloc_gib": 1.8538293838500977,
          "load_alloc_gib": 3.9813919067382812
        }
      ],
      "aggregates": [
        {
          "model": "openvla",
          "method": "fp16",
          "selected_suites_success_rate": 0.7695000000000001,
          "four_suite_macro_success_rate": 0.7695000000000001,
          "delta_pp_vs_fp16": 0.0,
          "query_ms": 207.3262775953238,
          "per_action_ms": 207.3262775953238,
          "steady_nvml_gib": 15.01171875
        },
        {
          "model": "openvla",
          "method": "rtn",
          "selected_suites_success_rate": 0.7395,
          "four_suite_macro_success_rate": 0.7395,
          "delta_pp_vs_fp16": -3.0000000000000027,
          "query_ms": 318.7999185159182,
          "per_action_ms": 318.7999185159182,
          "steady_nvml_gib": 6.701171875
        },
        {
          "model": "vla_adapter",
          "method": "fp16",
          "selected_suites_success_rate": 0.9755,
          "four_suite_macro_success_rate": 0.9755,
          "delta_pp_vs_fp16": 0.0,
          "query_ms": 64.88060346183677,
          "per_action_ms": 8.110075432729596,
          "steady_nvml_gib": 4.47265625
        },
        {
          "model": "vla_adapter",
          "method": "rtn",
          "selected_suites_success_rate": 0.9375,
          "four_suite_macro_success_rate": 0.9375,
          "delta_pp_vs_fp16": -3.8000000000000034,
          "query_ms": 86.15360924974084,
          "per_action_ms": 10.769201156217605,
          "steady_nvml_gib": 3.4921875
        },
        {
          "model": "fastwam",
          "method": "fp16",
          "selected_suites_success_rate": 0.968,
          "four_suite_macro_success_rate": 0.968,
          "delta_pp_vs_fp16": 0.0,
          "query_ms": 311.84087597609806,
          "per_action_ms": 31.184087597609807,
          "steady_nvml_gib": 24.017578125
        },
        {
          "model": "fastwam",
          "method": "rtn",
          "selected_suites_success_rate": 0.9684999999999999,
          "four_suite_macro_success_rate": 0.9684999999999999,
          "delta_pp_vs_fp16": 0.04999999999999449,
          "query_ms": 370.3173356875777,
          "per_action_ms": 37.03173356875777,
          "steady_nvml_gib": 16.744140625
        }
      ],
      "pending_methods": [
        "awq",
        "hsa"
      ],
      "display_note": "评测结果汇总 · 24 个组合 · 12,000 回合",
      "caveats": [
        "原始精度采用 BF16；RTN 使用 4 位权重，每组 128 个权重。",
        "展示已完成评测的汇总结果，不是实时运行。",
        "本组显存数据的采样间隔为 100 毫秒，可能遗漏短时峰值。",
        "本组资源记录包含权重路径与量化配置，未保存完整权重文件指纹。",
        "查询耗时宜在同一模型内比较；不同模型的动作块长度与重规划频率不同。",
        "资源观测来自训练演示，仅用于测量耗时和显存；成功率来自独立的 12,000 个正式任务回合。"
      ],
      "provenance": {
        "source_schema": "embodiq/result_matrix/2",
        "matrix_sha256": "680c3d6297b3a37e4086e81936144ab3d18cddc29322d7f67754b812d5a89393",
        "generated": "2026-10-10T15:26:25+0800",
        "resource_sha256": {
          "fastwam/fp16": "96e5cd5be09c66ad257f4c89bef5cc45bea4ccd0e5d6dcc8b6611fd8ec2c10f9",
          "fastwam/rtn": "eb31aeb153f04c228209ff35e941623e1fede5f1780787b972591c79492453e2",
          "openvla/fp16": "839df13247dd3042ddc73a04d984f67bb81a75978200f8210d79210c4c3ed768",
          "openvla/rtn": "db252e65a953fe8a2b9f4a26a20f00513bd5234f5f01ab818e7c98639566f4ae",
          "vla_adapter/fp16": "fa34c2d6376f2afad1bac4542745c54a1cb4b11e95c8441ecf74d5886a25c6f8",
          "vla_adapter/rtn": "9aadaf53fe26c7e43111e149a477ad4f46f9f37c915f87d04481bb36562a7699"
        }
      }
    }
  },
  "diagnostics": {
    "reports": [
      {
        "name": "pi05_cross_module_v1.json",
        "path": "results/pi05_cross_module_v1.json",
        "report": {
          "methods": {
            "rtn": {
              "bytes": 11593728,
              "conformance": {
                "fake": {
                  "mae": 0.004659939557313919,
                  "max_abs_err": 0.115234375,
                  "rel_l2": 0.01104948637223933,
                  "cos_sim": 0.9999428617093252
                },
                "real": {
                  "mae": 0.004656642209738493,
                  "max_abs_err": 0.11328125,
                  "rel_l2": 0.010819899417743037,
                  "cos_sim": 0.999945703107086
                },
                "real_vs_fake": {
                  "mae": 0.00036472087958827615,
                  "max_abs_err": 0.005859375,
                  "rel_l2": 0.0006852711017709356,
                  "cos_sim": 0.9999997586443173
                }
              },
              "factorial": {
                "groups": [
                  "Vision",
                  "LLM",
                  "Expert"
                ],
                "cells": [
                  {
                    "mask": 0,
                    "groups": [],
                    "error": 0.0
                  },
                  {
                    "mask": 1,
                    "groups": [
                      "Vision"
                    ],
                    "error": 0.0025110039860010147
                  },
                  {
                    "mask": 2,
                    "groups": [
                      "LLM"
                    ],
                    "error": 0.004182033706456423
                  },
                  {
                    "mask": 3,
                    "groups": [
                      "Vision",
                      "LLM"
                    ],
                    "error": 0.00477572251111269
                  },
                  {
                    "mask": 4,
                    "groups": [
                      "Expert"
                    ],
                    "error": 0.0007801546598784626
                  },
                  {
                    "mask": 5,
                    "groups": [
                      "Vision",
                      "Expert"
                    ],
                    "error": 0.002554750768467784
                  },
                  {
                    "mask": 6,
                    "groups": [
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0042382534593343735
                  },
                  {
                    "mask": 7,
                    "groups": [
                      "Vision",
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.004656642209738493
                  }
                ],
                "errors": {
                  "fp": 0.0,
                  "Vision": 0.0025110039860010147,
                  "LLM": 0.004182033706456423,
                  "Vision+LLM": 0.00477572251111269,
                  "Expert": 0.0007801546598784626,
                  "Vision+Expert": 0.002554750768467784,
                  "LLM+Expert": 0.0042382534593343735,
                  "Vision+LLM+Expert": 0.004656642209738493
                },
                "main_effects": {
                  "Vision": 0.0013244194124126807,
                  "LLM": 0.0030016856180736795,
                  "Expert": 0.00019026022346224636
                },
                "main_effects_at_fp": {
                  "Vision": 0.0025110039860010147,
                  "LLM": 0.004182033706456423,
                  "Expert": 0.0007801546598784626
                },
                "interactions": {
                  "Vision:LLM": -0.0016367612697649747,
                  "Vision:Expert": -0.0004558539658319205,
                  "LLM:Expert": -0.00044338099542073905
                },
                "interactions_at_fp": {
                  "Vision:LLM": -0.0019173151813447475,
                  "Vision:Expert": -0.0007364078774116933,
                  "LLM:Expert": -0.0007239349070005119
                },
                "non_monotonic": [
                  "Vision+LLM+Expert"
                ],
                "non_monotonic_details": [
                  {
                    "groups": [
                      "Vision",
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.004656642209738493,
                    "parents": [
                      0.0042382534593343735,
                      0.002554750768467784,
                      0.00477572251111269
                    ]
                  }
                ]
              },
              "drift": {
                "calibration": {
                  "head": {
                    "clip_rate": 3.178914388020833e-07,
                    "max_ratio": 1.0183028286189684,
                    "p99_ratio": 0.07778702163061564,
                    "calls": 1,
                    "elements": 12582912
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9856733524355301,
                    "p99_ratio": 0.37822349570200575,
                    "calls": 1,
                    "elements": 3145728
                  },
                  "expert.0.out": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9970149253731343,
                    "p99_ratio": 0.35074626865671643,
                    "calls": 1,
                    "elements": 1228800
                  }
                },
                "heldout": {
                  "expert.0.out": {
                    "clip_rate": 3.2552083333333335e-06,
                    "max_ratio": 1.008955223880597,
                    "p99_ratio": 0.3522388059701492,
                    "calls": 1,
                    "elements": 614400
                  },
                  "llm.0.kv": {
                    "clip_rate": 1.2715657552083333e-06,
                    "max_ratio": 1.0162368672397326,
                    "p99_ratio": 0.38013371537726837,
                    "calls": 1,
                    "elements": 1572864
                  },
                  "head": {
                    "clip_rate": 7.947285970052084e-07,
                    "max_ratio": 1.0249584026622296,
                    "p99_ratio": 0.07778702163061564,
                    "calls": 1,
                    "elements": 6291456
                  }
                },
                "wrist": {
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9916805324459235,
                    "p99_ratio": 0.0740432612312812,
                    "calls": 1,
                    "elements": 6291456
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.8557784145176696,
                    "p99_ratio": 0.3744030563514804,
                    "calls": 1,
                    "elements": 1572864
                  },
                  "expert.0.out": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9850746268656716,
                    "p99_ratio": 0.37910447761194027,
                    "calls": 1,
                    "elements": 614400
                  }
                }
              },
              "latency": null,
              "compare": null,
              "schedule": {
                "fp_fp": {
                  "policy": "fp",
                  "delay_ms": 25.734031677246094,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "fp_q": {
                  "policy": "fp",
                  "delay_ms": 26.415712356567383,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_fp": {
                  "policy": "q",
                  "delay_ms": 25.734031677246094,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_q": {
                  "policy": "q",
                  "delay_ms": 26.415712356567383,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                }
              }
            },
            "gptq": {
              "bytes": 11593728,
              "conformance": {
                "fake": {
                  "mae": 0.0015107241924852133,
                  "max_abs_err": 0.048828125,
                  "rel_l2": 0.0029322445111045797,
                  "cos_sim": 0.9999961762296242
                },
                "real": {
                  "mae": 0.0016343649476766586,
                  "max_abs_err": 0.060546875,
                  "rel_l2": 0.0033305431291527844,
                  "cos_sim": 0.9999950620004296
                },
                "real_vs_fake": {
                  "mae": 0.0003765647124964744,
                  "max_abs_err": 0.01171875,
                  "rel_l2": 0.0007928309908987958,
                  "cos_sim": 0.9999996657072624
                }
              },
              "factorial": {
                "groups": [
                  "Vision",
                  "LLM",
                  "Expert"
                ],
                "cells": [
                  {
                    "mask": 0,
                    "groups": [],
                    "error": 0.0
                  },
                  {
                    "mask": 1,
                    "groups": [
                      "Vision"
                    ],
                    "error": 0.0008635440608486533
                  },
                  {
                    "mask": 2,
                    "groups": [
                      "LLM"
                    ],
                    "error": 0.0011054847855120897
                  },
                  {
                    "mask": 3,
                    "groups": [
                      "Vision",
                      "LLM"
                    ],
                    "error": 0.0016202871920540929
                  },
                  {
                    "mask": 4,
                    "groups": [
                      "Expert"
                    ],
                    "error": 0.0003074962878599763
                  },
                  {
                    "mask": 5,
                    "groups": [
                      "Vision",
                      "Expert"
                    ],
                    "error": 0.0009187912219204009
                  },
                  {
                    "mask": 6,
                    "groups": [
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0011266848305240273
                  },
                  {
                    "mask": 7,
                    "groups": [
                      "Vision",
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0016343649476766586
                  }
                ],
                "errors": {
                  "fp": 0.0,
                  "Vision": 0.0008635440608486533,
                  "LLM": 0.0011054847855120897,
                  "Vision+LLM": 0.0016202871920540929,
                  "Expert": 0.0003074962878599763,
                  "Vision+Expert": 0.0009187912219204009,
                  "LLM+Expert": 0.0011266848305240273,
                  "Vision+LLM+Expert": 0.0016343649476766586
                },
                "main_effects": {
                  "Vision": 0.0006243303796509281,
                  "LLM": 0.0008492475462844595,
                  "Expert": 9.95053123915568e-05
                },
                "main_effects_at_fp": {
                  "Vision": 0.0008635440608486533,
                  "LLM": 0.0011054847855120897,
                  "Expert": 0.0003074962878599763
                },
                "interactions": {
                  "Vision:LLM": -0.00022617823560722172,
                  "Vision:Expert": -0.0001296857080888003,
                  "LLM:Expert": -0.00016373282414861023
                },
                "interactions_at_fp": {
                  "Vision:LLM": -0.00034874165430665016,
                  "Vision:Expert": -0.00025224912678822875,
                  "LLM:Expert": -0.0002862962428480387
                },
                "non_monotonic": [],
                "non_monotonic_details": []
              },
              "drift": {
                "calibration": {
                  "llm.0.kv": {
                    "clip_rate": 3.178914388020833e-07,
                    "max_ratio": 1.0009551098376313,
                    "p99_ratio": 0.37822349570200575,
                    "calls": 1,
                    "elements": 3145728
                  },
                  "head": {
                    "clip_rate": 2.384185791015625e-07,
                    "max_ratio": 1.004991680532446,
                    "p99_ratio": 0.07778702163061564,
                    "calls": 1,
                    "elements": 12582912
                  },
                  "expert.0.out": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9970149253731343,
                    "p99_ratio": 0.34776119402985073,
                    "calls": 1,
                    "elements": 1228800
                  }
                },
                "heldout": {
                  "expert.0.out": {
                    "clip_rate": 1.6276041666666668e-06,
                    "max_ratio": 1.0029850746268656,
                    "p99_ratio": 0.3492537313432836,
                    "calls": 1,
                    "elements": 614400
                  },
                  "llm.0.kv": {
                    "clip_rate": 1.2715657552083333e-06,
                    "max_ratio": 1.0391595033428844,
                    "p99_ratio": 0.38013371537726837,
                    "calls": 1,
                    "elements": 1572864
                  },
                  "head": {
                    "clip_rate": 3.178914388020833e-07,
                    "max_ratio": 1.0249584026622296,
                    "p99_ratio": 0.07778702163061564,
                    "calls": 1,
                    "elements": 6291456
                  }
                },
                "wrist": {
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9916805324459235,
                    "p99_ratio": 0.0740432612312812,
                    "calls": 1,
                    "elements": 6291456
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.8557784145176696,
                    "p99_ratio": 0.3763132760267431,
                    "calls": 1,
                    "elements": 1572864
                  },
                  "expert.0.out": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9791044776119403,
                    "p99_ratio": 0.3776119402985075,
                    "calls": 1,
                    "elements": 614400
                  }
                }
              },
              "latency": null,
              "compare": null,
              "schedule": {
                "fp_fp": {
                  "policy": "fp",
                  "delay_ms": 25.734031677246094,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "fp_q": {
                  "policy": "fp",
                  "delay_ms": 26.392704010009766,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_fp": {
                  "policy": "q",
                  "delay_ms": 25.734031677246094,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_q": {
                  "policy": "q",
                  "delay_ms": 26.392704010009766,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                }
              }
            },
            "smoothquant": {
              "bytes": 21946924,
              "conformance": {
                "fake": {
                  "mae": 0.001005383557640016,
                  "max_abs_err": 0.03515625,
                  "rel_l2": 0.0025030822875130817,
                  "cos_sim": 0.9999968853947588
                },
                "real": {
                  "mae": 0.000982589554041624,
                  "max_abs_err": 0.03515625,
                  "rel_l2": 0.0024483438649089565,
                  "cos_sim": 0.9999971194406155
                },
                "real_vs_fake": {
                  "mae": 0.0002229076490039006,
                  "max_abs_err": 0.005859375,
                  "rel_l2": 0.00044911100131407323,
                  "cos_sim": 0.9999999044839691
                }
              },
              "factorial": {
                "groups": [
                  "Vision",
                  "LLM",
                  "Expert"
                ],
                "cells": [
                  {
                    "mask": 0,
                    "groups": [],
                    "error": 0.0
                  },
                  {
                    "mask": 1,
                    "groups": [
                      "Vision"
                    ],
                    "error": 0.0006197859183885157
                  },
                  {
                    "mask": 2,
                    "groups": [
                      "LLM"
                    ],
                    "error": 0.0007936531328596175
                  },
                  {
                    "mask": 3,
                    "groups": [
                      "Vision",
                      "LLM"
                    ],
                    "error": 0.0009933017427101731
                  },
                  {
                    "mask": 4,
                    "groups": [
                      "Expert"
                    ],
                    "error": 0.00018822276615537703
                  },
                  {
                    "mask": 5,
                    "groups": [
                      "Vision",
                      "Expert"
                    ],
                    "error": 0.0006216439651325345
                  },
                  {
                    "mask": 6,
                    "groups": [
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0008003233815543354
                  },
                  {
                    "mask": 7,
                    "groups": [
                      "Vision",
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.000982589554041624
                  }
                ],
                "errors": {
                  "fp": 0.0,
                  "Vision": 0.0006197859183885157,
                  "LLM": 0.0007936531328596175,
                  "Vision+LLM": 0.0009933017427101731,
                  "Expert": 0.00018822276615537703,
                  "Vision+Expert": 0.0006216439651325345,
                  "LLM+Expert": 0.0008003233815543354,
                  "Vision+LLM+Expert": 0.000982589554041624
                },
                "main_effects": {
                  "Vision": 0.0003587804749258794,
                  "LLM": 0.0005350537903723307,
                  "Expert": 4.650971823139116e-05
                },
                "main_effects_at_fp": {
                  "Vision": 0.0006197859183885157,
                  "LLM": 0.0007936531328596175,
                  "Expert": 0.00018822276615537703
                },
                "interactions": {
                  "Vision:LLM": -0.0003356461675139144,
                  "Vision:Expert": -0.00010187357838731259,
                  "LLM:Expert": -9.70613764366135e-05
                },
                "interactions_at_fp": {
                  "Vision:LLM": -0.00042013730853796005,
                  "Vision:Expert": -0.00018636471941135824,
                  "LLM:Expert": -0.00018155251746065915
                },
                "non_monotonic": [
                  "Vision+LLM+Expert"
                ],
                "non_monotonic_details": [
                  {
                    "groups": [
                      "Vision",
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.000982589554041624,
                    "parents": [
                      0.0008003233815543354,
                      0.0006216439651325345,
                      0.0009933017427101731
                    ]
                  }
                ]
              },
              "drift": {
                "calibration": {
                  "head": {
                    "clip_rate": 7.947285970052083e-08,
                    "max_ratio": 1.0008319467554077,
                    "p99_ratio": 0.07783901830282862,
                    "calls": 1,
                    "elements": 12582912
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.37846227316141356,
                    "calls": 1,
                    "elements": 3145728
                  },
                  "expert.0.out": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.34776119402985073,
                    "calls": 1,
                    "elements": 1228800
                  }
                },
                "heldout": {
                  "expert.0.out": {
                    "clip_rate": 3.2552083333333335e-06,
                    "max_ratio": 1.0082089552238807,
                    "p99_ratio": 0.3490671641791045,
                    "calls": 1,
                    "elements": 614400
                  },
                  "llm.0.kv": {
                    "clip_rate": 1.2715657552083333e-06,
                    "max_ratio": 1.0429799426934097,
                    "p99_ratio": 0.37965616045845274,
                    "calls": 1,
                    "elements": 1572864
                  },
                  "head": {
                    "clip_rate": 4.76837158203125e-07,
                    "max_ratio": 1.0158069883527454,
                    "p99_ratio": 0.07794301164725458,
                    "calls": 1,
                    "elements": 6291456
                  }
                },
                "wrist": {
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9850249584026622,
                    "p99_ratio": 0.07414725457570716,
                    "calls": 1,
                    "elements": 6291456
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.8638968481375359,
                    "p99_ratio": 0.3755969436485196,
                    "calls": 1,
                    "elements": 1572864
                  },
                  "expert.0.out": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9805970149253731,
                    "p99_ratio": 0.3798507462686567,
                    "calls": 1,
                    "elements": 614400
                  }
                }
              },
              "latency": null,
              "compare": null,
              "schedule": {
                "fp_fp": {
                  "policy": "fp",
                  "delay_ms": 25.734031677246094,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "fp_q": {
                  "policy": "fp",
                  "delay_ms": 27.593631744384766,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_fp": {
                  "policy": "q",
                  "delay_ms": 25.734031677246094,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_q": {
                  "policy": "q",
                  "delay_ms": 27.593631744384766,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                }
              }
            },
            "fp8": {
              "bytes": 21882924,
              "conformance": {
                "fake": {
                  "mae": 0.0025077105965465307,
                  "max_abs_err": 0.0283203125,
                  "rel_l2": 0.0035218974835212005,
                  "cos_sim": 0.999997140382822
                },
                "real": {
                  "mae": 0.0026407975237816572,
                  "max_abs_err": 0.0390625,
                  "rel_l2": 0.0039952790942247305,
                  "cos_sim": 0.9999953405604559
                },
                "real_vs_fake": {
                  "mae": 0.0005433924961835146,
                  "max_abs_err": 0.025390625,
                  "rel_l2": 0.0014475657342306431,
                  "cos_sim": 0.9999989465839184
                }
              },
              "factorial": {
                "groups": [
                  "Vision",
                  "LLM",
                  "Expert"
                ],
                "cells": [
                  {
                    "mask": 0,
                    "groups": [],
                    "error": 0.0
                  },
                  {
                    "mask": 1,
                    "groups": [
                      "Vision"
                    ],
                    "error": 0.0009624049416743219
                  },
                  {
                    "mask": 2,
                    "groups": [
                      "LLM"
                    ],
                    "error": 0.0022763104643672705
                  },
                  {
                    "mask": 3,
                    "groups": [
                      "Vision",
                      "LLM"
                    ],
                    "error": 0.0025902939960360527
                  },
                  {
                    "mask": 4,
                    "groups": [
                      "Expert"
                    ],
                    "error": 0.0006902168970555067
                  },
                  {
                    "mask": 5,
                    "groups": [
                      "Vision",
                      "Expert"
                    ],
                    "error": 0.0012402908178046346
                  },
                  {
                    "mask": 6,
                    "groups": [
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0023340429179370403
                  },
                  {
                    "mask": 7,
                    "groups": [
                      "Vision",
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0026407975237816572
                  }
                ],
                "errors": {
                  "fp": 0.0,
                  "Vision": 0.0009624049416743219,
                  "LLM": 0.0022763104643672705,
                  "Vision+LLM": 0.0025902939960360527,
                  "Expert": 0.0006902168970555067,
                  "Vision+Expert": 0.0012402908178046346,
                  "LLM+Expert": 0.0023340429179370403,
                  "Vision+LLM+Expert": 0.0026407975237816572
                },
                "main_effects": {
                  "Vision": 0.0005333042499842122,
                  "LLM": 0.0017371330613968894,
                  "Expert": 0.00026908468862529844
                },
                "main_effects_at_fp": {
                  "Vision": 0.0009624049416743219,
                  "LLM": 0.0022763104643672705,
                  "Expert": 0.0006902168970555067
                },
                "interactions": {
                  "Vision:LLM": -0.0004458703624550253,
                  "Vision:Expert": -0.00020977997337467968,
                  "LLM:Expert": -0.0004299333959352225
                },
                "interactions_at_fp": {
                  "Vision:LLM": -0.0006484214100055397,
                  "Vision:Expert": -0.000412331020925194,
                  "LLM:Expert": -0.0006324844434857368
                },
                "non_monotonic": [],
                "non_monotonic_details": []
              },
              "drift": {
                "calibration": {
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9983361064891847,
                    "p99_ratio": 0.07768302828618968,
                    "calls": 1,
                    "elements": 12582912
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9961795606494747,
                    "p99_ratio": 0.3779847182425979,
                    "calls": 1,
                    "elements": 3145728
                  },
                  "expert.0.out": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9970149253731343,
                    "p99_ratio": 0.3453358208955224,
                    "calls": 1,
                    "elements": 1228800
                  }
                },
                "heldout": {
                  "expert.0.out": {
                    "clip_rate": 1.6276041666666668e-06,
                    "max_ratio": 1.0007462686567163,
                    "p99_ratio": 0.34682835820895525,
                    "calls": 1,
                    "elements": 614400
                  },
                  "llm.0.kv": {
                    "clip_rate": 1.2715657552083333e-06,
                    "max_ratio": 1.0248328557784145,
                    "p99_ratio": 0.37893982808022925,
                    "calls": 1,
                    "elements": 1572864
                  },
                  "head": {
                    "clip_rate": 1.5894571940104166e-07,
                    "max_ratio": 1.0149750415973378,
                    "p99_ratio": 0.07778702163061564,
                    "calls": 1,
                    "elements": 6291456
                  }
                },
                "wrist": {
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9825291181364393,
                    "p99_ratio": 0.07409525790349418,
                    "calls": 1,
                    "elements": 6291456
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.8543457497612226,
                    "p99_ratio": 0.3751193887297039,
                    "calls": 1,
                    "elements": 1572864
                  },
                  "expert.0.out": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9671641791044776,
                    "p99_ratio": 0.3781716417910448,
                    "calls": 1,
                    "elements": 614400
                  }
                }
              },
              "latency": null,
              "compare": null,
              "schedule": {
                "fp_fp": {
                  "policy": "fp",
                  "delay_ms": 25.734031677246094,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "fp_q": {
                  "policy": "fp",
                  "delay_ms": 27.37350368499756,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_fp": {
                  "policy": "q",
                  "delay_ms": 25.734031677246094,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_q": {
                  "policy": "q",
                  "delay_ms": 27.37350368499756,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                }
              }
            }
          },
          "fp_bytes": 43646976,
          "fp_drift": {
            "calibration": {
              "head": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.0778910149750416,
                "calls": 1,
                "elements": 12582912
              },
              "llm.0.kv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.37846227316141356,
                "calls": 1,
                "elements": 3145728
              },
              "expert.0.out": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.34832089552238804,
                "calls": 1,
                "elements": 1228800
              }
            },
            "heldout": {
              "expert.0.out": {
                "clip_rate": 1.6276041666666668e-06,
                "max_ratio": 1.0067164179104477,
                "p99_ratio": 0.3498134328358209,
                "calls": 1,
                "elements": 614400
              },
              "llm.0.kv": {
                "clip_rate": 1.2715657552083333e-06,
                "max_ratio": 1.0372492836676217,
                "p99_ratio": 0.37941738299904487,
                "calls": 1,
                "elements": 1572864
              },
              "head": {
                "clip_rate": 3.178914388020833e-07,
                "max_ratio": 1.0133111480865225,
                "p99_ratio": 0.07799500831946755,
                "calls": 1,
                "elements": 6291456
              }
            },
            "wrist": {
              "head": {
                "clip_rate": 0.0,
                "max_ratio": 0.9833610648918469,
                "p99_ratio": 0.07419925124792014,
                "calls": 1,
                "elements": 6291456
              },
              "llm.0.kv": {
                "clip_rate": 0.0,
                "max_ratio": 0.8615090735434575,
                "p99_ratio": 0.3753581661891118,
                "calls": 1,
                "elements": 1572864
              },
              "expert.0.out": {
                "clip_rate": 0.0,
                "max_ratio": 0.9798507462686568,
                "p99_ratio": 0.38078358208955226,
                "calls": 1,
                "elements": 614400
              }
            }
          },
          "timing": {
            "fp16": {
              "p10": 25.528063774108887,
              "p50": 25.734031677246094,
              "p90": 26.049445724487306
            },
            "rtn": {
              "p10": 26.1579833984375,
              "p50": 26.415712356567383,
              "p90": 26.673680686950682
            },
            "gptq": {
              "p10": 26.139849281311037,
              "p50": 26.392704010009766,
              "p90": 26.76941375732422
            },
            "smoothquant": {
              "p10": 27.412022972106932,
              "p50": 27.593631744384766,
              "p90": 27.995830154418947
            },
            "fp8": {
              "p10": 27.1703239440918,
              "p50": 27.37350368499756,
              "p90": 27.781378936767577
            }
          }
        }
      },
      {
        "name": "pi05_eggplant_cross_module_v1.json",
        "path": "results/pi05_eggplant_cross_module_v1.json",
        "report": {
          "methods": {
            "rtn": {
              "bytes": 11593728,
              "conformance": {
                "fake": {
                  "mae": 0.0039591314271092415,
                  "max_abs_err": 0.09619140625,
                  "rel_l2": 0.00886150436868144,
                  "cos_sim": 0.9999628147090611
                },
                "real": {
                  "mae": 0.004019687417894602,
                  "max_abs_err": 0.091796875,
                  "rel_l2": 0.008784031737603575,
                  "cos_sim": 0.9999636878878788
                },
                "real_vs_fake": {
                  "mae": 0.00037918295129202306,
                  "max_abs_err": 0.009063720703125,
                  "rel_l2": 0.0007066683477071645,
                  "cos_sim": 0.9999998873161839
                }
              },
              "factorial": {
                "groups": [
                  "Vision",
                  "LLM",
                  "Expert"
                ],
                "cells": [
                  {
                    "mask": 0,
                    "groups": [],
                    "error": 0.0
                  },
                  {
                    "mask": 1,
                    "groups": [
                      "Vision"
                    ],
                    "error": 0.002602751599624753
                  },
                  {
                    "mask": 2,
                    "groups": [
                      "LLM"
                    ],
                    "error": 0.002921624341979623
                  },
                  {
                    "mask": 3,
                    "groups": [
                      "Vision",
                      "LLM"
                    ],
                    "error": 0.004110046662390232
                  },
                  {
                    "mask": 4,
                    "groups": [
                      "Expert"
                    ],
                    "error": 0.0008108100155368447
                  },
                  {
                    "mask": 5,
                    "groups": [
                      "Vision",
                      "Expert"
                    ],
                    "error": 0.0027044618036597967
                  },
                  {
                    "mask": 6,
                    "groups": [
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.002958166180178523
                  },
                  {
                    "mask": 7,
                    "groups": [
                      "Vision",
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.004019687417894602
                  }
                ],
                "errors": {
                  "fp": 0.0,
                  "Vision": 0.002602751599624753,
                  "LLM": 0.002921624341979623,
                  "Vision+LLM": 0.004110046662390232,
                  "Expert": 0.0008108100155368447,
                  "Vision+Expert": 0.0027044618036597967,
                  "LLM+Expert": 0.002958166180178523,
                  "Vision+LLM+Expert": 0.004019687417894602
                },
                "main_effects": {
                  "Vision": 0.0016865867364685982,
                  "LLM": 0.0019728752959053963,
                  "Expert": 0.0002146757033187896
                },
                "main_effects_at_fp": {
                  "Vision": 0.002602751599624753,
                  "LLM": 0.002921624341979623,
                  "Expert": 0.0008108100155368447
                },
                "interactions": {
                  "Vision:LLM": -0.0011232299148105085,
                  "Vision:Expert": -0.00041800044709816575,
                  "LLM:Expert": -0.00048316881293430924
                },
                "interactions_at_fp": {
                  "Vision:LLM": -0.0014143292792141438,
                  "Vision:Expert": -0.000709099811501801,
                  "LLM:Expert": -0.0007742681773379445
                },
                "non_monotonic": [
                  "Vision+LLM+Expert"
                ],
                "non_monotonic_details": [
                  {
                    "groups": [
                      "Vision",
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.004019687417894602,
                    "parents": [
                      0.002958166180178523,
                      0.0027044618036597967,
                      0.004110046662390232
                    ]
                  }
                ]
              },
              "drift": {
                "calibration": {
                  "head": {
                    "clip_rate": 2.384185791015625e-07,
                    "max_ratio": 1.010664479081214,
                    "p99_ratio": 0.07629204265791632,
                    "calls": 1,
                    "elements": 12582912
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9831144465290806,
                    "p99_ratio": 0.37523452157598497,
                    "calls": 1,
                    "elements": 3145728
                  },
                  "expert.0.out": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.34880239520958084,
                    "calls": 1,
                    "elements": 1228800
                  }
                },
                "heldout": {
                  "expert.0.out": {
                    "clip_rate": 8.138020833333333e-06,
                    "max_ratio": 1.0119760479041917,
                    "p99_ratio": 0.3532934131736527,
                    "calls": 1,
                    "elements": 614400
                  },
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9909762100082035,
                    "p99_ratio": 0.07629204265791632,
                    "calls": 1,
                    "elements": 6291456
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9043151969981238,
                    "p99_ratio": 0.37523452157598497,
                    "calls": 1,
                    "elements": 1572864
                  }
                },
                "wrist": {
                  "expert.0.out": {
                    "clip_rate": 1.1393229166666667e-05,
                    "max_ratio": 1.0119760479041917,
                    "p99_ratio": 0.3772455089820359,
                    "calls": 1,
                    "elements": 614400
                  },
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9909762100082035,
                    "p99_ratio": 0.07383100902378999,
                    "calls": 1,
                    "elements": 6291456
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9343339587242027,
                    "p99_ratio": 0.36397748592870544,
                    "calls": 1,
                    "elements": 1572864
                  }
                }
              },
              "latency": null,
              "compare": null,
              "schedule": {
                "fp_fp": {
                  "policy": "fp",
                  "delay_ms": 26.59607982635498,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "fp_q": {
                  "policy": "fp",
                  "delay_ms": 27.37067222595215,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_fp": {
                  "policy": "q",
                  "delay_ms": 26.59607982635498,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_q": {
                  "policy": "q",
                  "delay_ms": 27.37067222595215,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                }
              }
            },
            "gptq": {
              "bytes": 11593728,
              "conformance": {
                "fake": {
                  "mae": 0.001419220701791346,
                  "max_abs_err": 0.025390625,
                  "rel_l2": 0.002789366303646277,
                  "cos_sim": 0.9999962309874644
                },
                "real": {
                  "mae": 0.0015877876430749893,
                  "max_abs_err": 0.025390625,
                  "rel_l2": 0.00285379783832153,
                  "cos_sim": 0.9999963132712845
                },
                "real_vs_fake": {
                  "mae": 0.000511485617607832,
                  "max_abs_err": 0.0068359375,
                  "rel_l2": 0.000811633223219027,
                  "cos_sim": 0.9999998110775952
                }
              },
              "factorial": {
                "groups": [
                  "Vision",
                  "LLM",
                  "Expert"
                ],
                "cells": [
                  {
                    "mask": 0,
                    "groups": [],
                    "error": 0.0
                  },
                  {
                    "mask": 1,
                    "groups": [
                      "Vision"
                    ],
                    "error": 0.0011839803773909807
                  },
                  {
                    "mask": 2,
                    "groups": [
                      "LLM"
                    ],
                    "error": 0.000827748968731612
                  },
                  {
                    "mask": 3,
                    "groups": [
                      "Vision",
                      "LLM"
                    ],
                    "error": 0.0015380247496068478
                  },
                  {
                    "mask": 4,
                    "groups": [
                      "Expert"
                    ],
                    "error": 0.000297171383863315
                  },
                  {
                    "mask": 5,
                    "groups": [
                      "Vision",
                      "Expert"
                    ],
                    "error": 0.0012330353492870927
                  },
                  {
                    "mask": 6,
                    "groups": [
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0009029735228978097
                  },
                  {
                    "mask": 7,
                    "groups": [
                      "Vision",
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0015877876430749893
                  }
                ],
                "errors": {
                  "fp": 0.0,
                  "Vision": 0.0011839803773909807,
                  "LLM": 0.000827748968731612,
                  "Vision+LLM": 0.0015380247496068478,
                  "Expert": 0.000297171383863315,
                  "Vision+Expert": 0.0012330353492870927,
                  "LLM+Expert": 0.0009029735228978097,
                  "Vision+LLM+Expert": 0.0015877876430749893
                },
                "main_effects": {
                  "Vision": 0.0008787335609667934,
                  "LLM": 0.0005355869434424676,
                  "Expert": 0.00011780345084844157
                },
                "main_effects_at_fp": {
                  "Vision": 0.0011839803773909807,
                  "LLM": 0.000827748968731612,
                  "Expert": 0.000297171383863315
                },
                "interactions": {
                  "Vision:LLM": -0.0003623772208811715,
                  "Vision:Expert": -0.00013678903633262962,
                  "LLM:Expert": -0.00011061945406254381
                },
                "interactions_at_fp": {
                  "Vision:LLM": -0.0004737045965157449,
                  "Vision:Expert": -0.000248116411967203,
                  "LLM:Expert": -0.0002219468296971172
                },
                "non_monotonic": [],
                "non_monotonic_details": []
              },
              "drift": {
                "calibration": {
                  "llm.0.kv": {
                    "clip_rate": 3.178914388020833e-07,
                    "max_ratio": 1.0056285178236397,
                    "p99_ratio": 0.37523452157598497,
                    "calls": 1,
                    "elements": 3145728
                  },
                  "head": {
                    "clip_rate": 7.947285970052083e-08,
                    "max_ratio": 1.0041017227235438,
                    "p99_ratio": 0.07670221493027071,
                    "calls": 1,
                    "elements": 12582912
                  },
                  "expert.0.out": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.34880239520958084,
                    "calls": 1,
                    "elements": 1228800
                  }
                },
                "heldout": {
                  "expert.0.out": {
                    "clip_rate": 1.1393229166666667e-05,
                    "max_ratio": 1.0119760479041917,
                    "p99_ratio": 0.3502994011976048,
                    "calls": 1,
                    "elements": 614400
                  },
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9844134536505332,
                    "p99_ratio": 0.07629204265791632,
                    "calls": 1,
                    "elements": 6291456
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9118198874296435,
                    "p99_ratio": 0.37523452157598497,
                    "calls": 1,
                    "elements": 1572864
                  }
                },
                "wrist": {
                  "expert.0.out": {
                    "clip_rate": 1.953125e-05,
                    "max_ratio": 1.0119760479041917,
                    "p99_ratio": 0.38023952095808383,
                    "calls": 1,
                    "elements": 614400
                  },
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9712879409351928,
                    "p99_ratio": 0.07383100902378999,
                    "calls": 1,
                    "elements": 6291456
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9530956848030019,
                    "p99_ratio": 0.36585365853658536,
                    "calls": 1,
                    "elements": 1572864
                  }
                }
              },
              "latency": null,
              "compare": null,
              "schedule": {
                "fp_fp": {
                  "policy": "fp",
                  "delay_ms": 26.59607982635498,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "fp_q": {
                  "policy": "fp",
                  "delay_ms": 27.32459259033203,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_fp": {
                  "policy": "q",
                  "delay_ms": 26.59607982635498,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_q": {
                  "policy": "q",
                  "delay_ms": 27.32459259033203,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                }
              }
            },
            "smoothquant": {
              "bytes": 21946924,
              "conformance": {
                "fake": {
                  "mae": 0.0010589080629870296,
                  "max_abs_err": 0.02734375,
                  "rel_l2": 0.0019991627213221353,
                  "cos_sim": 0.9999981751396184
                },
                "real": {
                  "mae": 0.0010393341071903706,
                  "max_abs_err": 0.017578125,
                  "rel_l2": 0.0018307420643929545,
                  "cos_sim": 0.99999858602645
                },
                "real_vs_fake": {
                  "mae": 0.0003065026248805225,
                  "max_abs_err": 0.009765625,
                  "rel_l2": 0.0007432983933089974,
                  "cos_sim": 0.9999997303527061
                }
              },
              "factorial": {
                "groups": [
                  "Vision",
                  "LLM",
                  "Expert"
                ],
                "cells": [
                  {
                    "mask": 0,
                    "groups": [],
                    "error": 0.0
                  },
                  {
                    "mask": 1,
                    "groups": [
                      "Vision"
                    ],
                    "error": 0.0007055749883875251
                  },
                  {
                    "mask": 2,
                    "groups": [
                      "LLM"
                    ],
                    "error": 0.0009308479493483901
                  },
                  {
                    "mask": 3,
                    "groups": [
                      "Vision",
                      "LLM"
                    ],
                    "error": 0.0010780461598187685
                  },
                  {
                    "mask": 4,
                    "groups": [
                      "Expert"
                    ],
                    "error": 0.00020027885329909623
                  },
                  {
                    "mask": 5,
                    "groups": [
                      "Vision",
                      "Expert"
                    ],
                    "error": 0.000731479492969811
                  },
                  {
                    "mask": 6,
                    "groups": [
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0008788731065578759
                  },
                  {
                    "mask": 7,
                    "groups": [
                      "Vision",
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0010393341071903706
                  }
                ],
                "errors": {
                  "fp": 0.0,
                  "Vision": 0.0007055749883875251,
                  "LLM": 0.0009308479493483901,
                  "Vision+LLM": 0.0010780461598187685,
                  "Expert": 0.00020027885329909623,
                  "Vision+Expert": 0.000731479492969811,
                  "LLM+Expert": 0.0008788731065578759,
                  "Vision+LLM+Expert": 0.0010393341071903706
                },
                "main_effects": {
                  "Vision": 0.0003861087097902782,
                  "LLM": 0.0005724419970647432,
                  "Expert": 3.3874115615617484e-05
                },
                "main_effects_at_fp": {
                  "Vision": 0.0007055749883875251,
                  "LLM": 0.0009308479493483901,
                  "Expert": 0.00020027885329909623
                },
                "interactions": {
                  "Vision:LLM": -0.00046455820847768337,
                  "Vision:Expert": -8.055577927734703e-05,
                  "LLM:Expert": -0.00015843512665014714
                },
                "interactions_at_fp": {
                  "Vision:LLM": -0.0005583767779171467,
                  "Vision:Expert": -0.00017437434871681035,
                  "LLM:Expert": -0.00025225369608961046
                },
                "non_monotonic": [
                  "LLM+Expert",
                  "Vision+LLM+Expert"
                ],
                "non_monotonic_details": [
                  {
                    "groups": [
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0008788731065578759,
                    "parents": [
                      0.00020027885329909623,
                      0.0009308479493483901
                    ]
                  },
                  {
                    "groups": [
                      "Vision",
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0010393341071903706,
                    "parents": [
                      0.0008788731065578759,
                      0.000731479492969811,
                      0.0010780461598187685
                    ]
                  }
                ]
              },
              "drift": {
                "calibration": {
                  "head": {
                    "clip_rate": 7.947285970052083e-08,
                    "max_ratio": 1.0016406890894176,
                    "p99_ratio": 0.07665094339622641,
                    "calls": 1,
                    "elements": 12582912
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.99812382739212,
                    "p99_ratio": 0.37453095684803,
                    "calls": 1,
                    "elements": 3145728
                  },
                  "expert.0.out": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9985029940119761,
                    "p99_ratio": 0.34861526946107785,
                    "calls": 1,
                    "elements": 1228800
                  }
                },
                "heldout": {
                  "expert.0.out": {
                    "clip_rate": 1.6276041666666666e-05,
                    "max_ratio": 1.0112275449101797,
                    "p99_ratio": 0.35086077844311375,
                    "calls": 1,
                    "elements": 614400
                  },
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.985233798195242,
                    "p99_ratio": 0.07644585726004922,
                    "calls": 1,
                    "elements": 6291456
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9179174484052532,
                    "p99_ratio": 0.37476547842401503,
                    "calls": 1,
                    "elements": 1572864
                  }
                },
                "wrist": {
                  "expert.0.out": {
                    "clip_rate": 1.3020833333333334e-05,
                    "max_ratio": 1.0097305389221556,
                    "p99_ratio": 0.37967814371257486,
                    "calls": 1,
                    "elements": 614400
                  },
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9762100082034455,
                    "p99_ratio": 0.0737284659557014,
                    "calls": 1,
                    "elements": 6291456
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.949812382739212,
                    "p99_ratio": 0.3651500938086304,
                    "calls": 1,
                    "elements": 1572864
                  }
                }
              },
              "latency": null,
              "compare": null,
              "schedule": {
                "fp_fp": {
                  "policy": "fp",
                  "delay_ms": 26.59607982635498,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "fp_q": {
                  "policy": "fp",
                  "delay_ms": 28.58576011657715,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_fp": {
                  "policy": "q",
                  "delay_ms": 26.59607982635498,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_q": {
                  "policy": "q",
                  "delay_ms": 28.58576011657715,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                }
              }
            },
            "fp8": {
              "bytes": 21882924,
              "conformance": {
                "fake": {
                  "mae": 0.002655164571478963,
                  "max_abs_err": 0.0380859375,
                  "rel_l2": 0.004152033980509661,
                  "cos_sim": 0.9999945987368165
                },
                "real": {
                  "mae": 0.00258338893763721,
                  "max_abs_err": 0.037109375,
                  "rel_l2": 0.0039725921124648,
                  "cos_sim": 0.9999951147323809
                },
                "real_vs_fake": {
                  "mae": 0.0005844434490427375,
                  "max_abs_err": 0.01953125,
                  "rel_l2": 0.0013292775240916761,
                  "cos_sim": 0.9999992434001373
                }
              },
              "factorial": {
                "groups": [
                  "Vision",
                  "LLM",
                  "Expert"
                ],
                "cells": [
                  {
                    "mask": 0,
                    "groups": [],
                    "error": 0.0
                  },
                  {
                    "mask": 1,
                    "groups": [
                      "Vision"
                    ],
                    "error": 0.0010580188827589154
                  },
                  {
                    "mask": 2,
                    "groups": [
                      "LLM"
                    ],
                    "error": 0.0023069283924996853
                  },
                  {
                    "mask": 3,
                    "groups": [
                      "Vision",
                      "LLM"
                    ],
                    "error": 0.002528289332985878
                  },
                  {
                    "mask": 4,
                    "groups": [
                      "Expert"
                    ],
                    "error": 0.0005742667126469314
                  },
                  {
                    "mask": 5,
                    "groups": [
                      "Vision",
                      "Expert"
                    ],
                    "error": 0.001291728694923222
                  },
                  {
                    "mask": 6,
                    "groups": [
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.0023411281872540712
                  },
                  {
                    "mask": 7,
                    "groups": [
                      "Vision",
                      "LLM",
                      "Expert"
                    ],
                    "error": 0.00258338893763721
                  }
                ],
                "errors": {
                  "fp": 0.0,
                  "Vision": 0.0010580188827589154,
                  "LLM": 0.0023069283924996853,
                  "Vision+LLM": 0.002528289332985878,
                  "Expert": 0.0005742667126469314,
                  "Vision+Expert": 0.001291728694923222,
                  "LLM+Expert": 0.0023411281872540712,
                  "Vision+LLM+Expert": 0.00258338893763721
                },
                "main_effects": {
                  "Vision": 0.0005597756389761344,
                  "LLM": 0.0017089301400119439,
                  "Expert": 0.00022431898105423898
                },
                "main_effects_at_fp": {
                  "Vision": 0.0010580188827589154,
                  "LLM": 0.0023069283924996853,
                  "Expert": 0.0005742667126469314
                },
                "interactions": {
                  "Vision:LLM": -0.0006559295870829374,
                  "Vision:Expert": -0.0001598285452928394,
                  "LLM:Expert": -0.0003593385627027601
                },
                "interactions_at_fp": {
                  "Vision:LLM": -0.0008366579422727227,
                  "Vision:Expert": -0.00034055690048262477,
                  "LLM:Expert": -0.0005400669178925455
                },
                "non_monotonic": [],
                "non_monotonic_details": []
              },
              "drift": {
                "calibration": {
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9991796554552912,
                    "p99_ratio": 0.07649712879409352,
                    "calls": 1,
                    "elements": 12582912
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9962476547842402,
                    "p99_ratio": 0.37359287054409007,
                    "calls": 1,
                    "elements": 3145728
                  },
                  "expert.0.out": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9925149700598802,
                    "p99_ratio": 0.3459955089820359,
                    "calls": 1,
                    "elements": 1228800
                  }
                },
                "heldout": {
                  "expert.0.out": {
                    "clip_rate": 4.8828125e-06,
                    "max_ratio": 1.0097305389221556,
                    "p99_ratio": 0.34824101796407186,
                    "calls": 1,
                    "elements": 614400
                  },
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9827727645611156,
                    "p99_ratio": 0.07629204265791632,
                    "calls": 1,
                    "elements": 6291456
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9141651031894934,
                    "p99_ratio": 0.37429643527204504,
                    "calls": 1,
                    "elements": 1572864
                  }
                },
                "wrist": {
                  "expert.0.out": {
                    "clip_rate": 3.2552083333333335e-06,
                    "max_ratio": 1.001497005988024,
                    "p99_ratio": 0.37780688622754494,
                    "calls": 1,
                    "elements": 614400
                  },
                  "head": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9737489745693191,
                    "p99_ratio": 0.0735746513535685,
                    "calls": 1,
                    "elements": 6291456
                  },
                  "llm.0.kv": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9554409005628518,
                    "p99_ratio": 0.36444652908067543,
                    "calls": 1,
                    "elements": 1572864
                  }
                }
              },
              "latency": null,
              "compare": null,
              "schedule": {
                "fp_fp": {
                  "policy": "fp",
                  "delay_ms": 26.59607982635498,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "fp_q": {
                  "policy": "fp",
                  "delay_ms": 28.328144073486328,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_fp": {
                  "policy": "q",
                  "delay_ms": 26.59607982635498,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                },
                "q_q": {
                  "policy": "q",
                  "delay_ms": 28.328144073486328,
                  "steps": 1,
                  "mode": "blocking",
                  "control_hz": 20.0,
                  "success_rate": null
                }
              }
            }
          },
          "fp_bytes": 43646976,
          "fp_drift": {
            "calibration": {
              "head": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.07665094339622641,
                "calls": 1,
                "elements": 12582912
              },
              "llm.0.kv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.37453095684803,
                "calls": 1,
                "elements": 3145728
              },
              "expert.0.out": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.34842814371257486,
                "calls": 1,
                "elements": 1228800
              }
            },
            "heldout": {
              "expert.0.out": {
                "clip_rate": 2.1158854166666667e-05,
                "max_ratio": 1.0127245508982037,
                "p99_ratio": 0.35067365269461076,
                "calls": 1,
                "elements": 614400
              },
              "head": {
                "clip_rate": 0.0,
                "max_ratio": 0.9860541427399507,
                "p99_ratio": 0.07644585726004922,
                "calls": 1,
                "elements": 6291456
              },
              "llm.0.kv": {
                "clip_rate": 0.0,
                "max_ratio": 0.9141651031894934,
                "p99_ratio": 0.37476547842401503,
                "calls": 1,
                "elements": 1572864
              }
            },
            "wrist": {
              "expert.0.out": {
                "clip_rate": 1.3020833333333334e-05,
                "max_ratio": 1.0104790419161678,
                "p99_ratio": 0.37967814371257486,
                "calls": 1,
                "elements": 614400
              },
              "head": {
                "clip_rate": 0.0,
                "max_ratio": 0.977850697292863,
                "p99_ratio": 0.07377973748974569,
                "calls": 1,
                "elements": 6291456
              },
              "llm.0.kv": {
                "clip_rate": 0.0,
                "max_ratio": 0.9474671669793621,
                "p99_ratio": 0.3651500938086304,
                "calls": 1,
                "elements": 1572864
              }
            }
          },
          "timing": {
            "fp16": {
              "p10": 26.35442199707031,
              "p50": 26.59607982635498,
              "p90": 26.990703773498534
            },
            "rtn": {
              "p10": 27.054584884643553,
              "p50": 27.37067222595215,
              "p90": 27.829059219360353
            },
            "gptq": {
              "p10": 27.046183013916014,
              "p50": 27.32459259033203,
              "p90": 27.789920043945312
            },
            "smoothquant": {
              "p10": 28.27116451263428,
              "p50": 28.58576011657715,
              "p90": 28.87558364868164
            },
            "fp8": {
              "p10": 28.023458862304686,
              "p50": 28.328144073486328,
              "p90": 28.641740798950195
            }
          }
        }
      },
      {
        "name": "pi05_vision_block0_v1.json",
        "path": "results/pi05_vision_block0_v1.json",
        "report": {
          "methods": {
            "rtn": {
              "bytes": 2829312,
              "conformance": {
                "fake": {
                  "mae": 0.014486337080597878,
                  "max_abs_err": 0.4140625,
                  "rel_l2": 0.055327930870763105,
                  "cos_sim": 0.9987553138886865
                },
                "real": {
                  "mae": 0.01411092933267355,
                  "max_abs_err": 0.4375,
                  "rel_l2": 0.053392504875408316,
                  "cos_sim": 0.9988515282915654
                },
                "real_vs_fake": {
                  "mae": 0.0007650959305465221,
                  "max_abs_err": 0.056640625,
                  "rel_l2": 0.0037968781865706453,
                  "cos_sim": 0.9999929177570436
                }
              },
              "factorial": {
                "groups": [
                  "query",
                  "key",
                  "value",
                  "out"
                ],
                "cells": [
                  {
                    "mask": 0,
                    "groups": [],
                    "error": 0.0
                  },
                  {
                    "mask": 1,
                    "groups": [
                      "query"
                    ],
                    "error": 0.001754624885506928
                  },
                  {
                    "mask": 2,
                    "groups": [
                      "key"
                    ],
                    "error": 0.010906843468546867
                  },
                  {
                    "mask": 3,
                    "groups": [
                      "query",
                      "key"
                    ],
                    "error": 0.011930393055081367
                  },
                  {
                    "mask": 4,
                    "groups": [
                      "value"
                    ],
                    "error": 0.0043438575230538845
                  },
                  {
                    "mask": 5,
                    "groups": [
                      "query",
                      "value"
                    ],
                    "error": 0.00496298773214221
                  },
                  {
                    "mask": 6,
                    "groups": [
                      "key",
                      "value"
                    ],
                    "error": 0.012560597620904446
                  },
                  {
                    "mask": 7,
                    "groups": [
                      "query",
                      "key",
                      "value"
                    ],
                    "error": 0.01344886515289545
                  },
                  {
                    "mask": 8,
                    "groups": [
                      "out"
                    ],
                    "error": 0.0026972724590450525
                  },
                  {
                    "mask": 9,
                    "groups": [
                      "query",
                      "out"
                    ],
                    "error": 0.003508051158860326
                  },
                  {
                    "mask": 10,
                    "groups": [
                      "key",
                      "out"
                    ],
                    "error": 0.011916054412722588
                  },
                  {
                    "mask": 11,
                    "groups": [
                      "query",
                      "key",
                      "out"
                    ],
                    "error": 0.012875537388026714
                  },
                  {
                    "mask": 12,
                    "groups": [
                      "value",
                      "out"
                    ],
                    "error": 0.005401581060141325
                  },
                  {
                    "mask": 13,
                    "groups": [
                      "query",
                      "value",
                      "out"
                    ],
                    "error": 0.005935203284025192
                  },
                  {
                    "mask": 14,
                    "groups": [
                      "key",
                      "value",
                      "out"
                    ],
                    "error": 0.013241450302302837
                  },
                  {
                    "mask": 15,
                    "groups": [
                      "query",
                      "key",
                      "value",
                      "out"
                    ],
                    "error": 0.01411092933267355
                  }
                ],
                "errors": {
                  "fp": 0.0,
                  "query": 0.001754624885506928,
                  "key": 0.010906843468546867,
                  "query+key": 0.011930393055081367,
                  "value": 0.0043438575230538845,
                  "query+value": 0.00496298773214221,
                  "key+value": 0.012560597620904446,
                  "query+key+value": 0.01344886515289545,
                  "out": 0.0026972724590450525,
                  "query+out": 0.003508051158860326,
                  "key+out": 0.011916054412722588,
                  "query+key+out": 0.012875537388026714,
                  "value+out": 0.005401581060141325,
                  "query+value+out": 0.005935203284025192,
                  "key+value+out": 0.013241450302302837,
                  "query+key+value+out": 0.01411092933267355
                },
                "main_effects": {
                  "query": 0.0009323668928118423,
                  "key": 0.009048386578797363,
                  "value": 0.0023020868975436315,
                  "out": 0.0012222387449583039
                },
                "main_effects_at_fp": {
                  "query": 0.001754624885506928,
                  "key": 0.010906843468546867,
                  "value": 0.0043438575230538845,
                  "out": 0.0026972724590450525
                },
                "interactions": {
                  "query:key": 5.655776476487517e-06,
                  "query:value": -0.00040948428795672953,
                  "query:out": -0.00027805232093669474,
                  "key:value": -0.0017376667528878897,
                  "key:out": -0.0007958414207678288,
                  "value:out": -0.000758049514843151
                },
                "interactions_at_fp": {
                  "query:key": -0.0007310752989724278,
                  "query:value": -0.0011354946764186025,
                  "query:out": -0.0009438461856916547,
                  "key:value": -0.0026901033706963062,
                  "key:out": -0.0016880615148693323,
                  "value:out": -0.001639548921957612
                },
                "non_monotonic": [],
                "non_monotonic_details": []
              },
              "drift": {
                "cal": {
                  "query.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.14030546933235077,
                    "calls": 1,
                    "elements": 7077888
                  },
                  "key.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.1389036314869929,
                    "calls": 1,
                    "elements": 7077888
                  },
                  "value.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.1165755418750848,
                    "calls": 1,
                    "elements": 7077888
                  },
                  "out.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.11152237206396728,
                    "calls": 1,
                    "elements": 7077888
                  }
                },
                "test": {
                  "query.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9788851523746576,
                    "p99_ratio": 0.14039021953546718,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "key.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9788851192951704,
                    "p99_ratio": 0.13891403992237564,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "value.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.11696535355059604,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "out.smoothed": {
                    "clip_rate": 1.4128508391203703e-06,
                    "max_ratio": 1.1424412841809861,
                    "p99_ratio": 0.1124714543981139,
                    "calls": 1,
                    "elements": 3538944
                  }
                },
                "wrist": {
                  "query.smoothed": {
                    "clip_rate": 4.012496383101852e-05,
                    "max_ratio": 1.3804831347271156,
                    "p99_ratio": 0.13268642957933247,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "key.smoothed": {
                    "clip_rate": 2.5996455439814815e-05,
                    "max_ratio": 1.2582912855100852,
                    "p99_ratio": 0.13389385496931253,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "value.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.1117315429736244,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "out.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9972634178229962,
                    "p99_ratio": 0.12848465766068945,
                    "calls": 1,
                    "elements": 3538944
                  }
                },
                "gain": {
                  "query.smoothed": {
                    "clip_rate": 0.00035377785011574077,
                    "max_ratio": 1.9577703047493151,
                    "p99_ratio": 0.28078043907093436,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "key.smoothed": {
                    "clip_rate": 0.0009358723958333334,
                    "max_ratio": 1.9577702385903408,
                    "p99_ratio": 0.2778280798447513,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "value.smoothed": {
                    "clip_rate": 3.108271846064815e-05,
                    "max_ratio": 2.0,
                    "p99_ratio": 0.23393070710119207,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "out.smoothed": {
                    "clip_rate": 0.008987709327980323,
                    "max_ratio": 4.278801865599836,
                    "p99_ratio": 0.9211825289070305,
                    "calls": 1,
                    "elements": 3538944
                  }
                }
              },
              "latency": null,
              "compare": null
            },
            "gptq": {
              "bytes": 2829312,
              "conformance": {
                "fake": {
                  "mae": 0.004009424243122339,
                  "max_abs_err": 0.28125,
                  "rel_l2": 0.015866164877530307,
                  "cos_sim": 0.9998984199029253
                },
                "real": {
                  "mae": 0.004384883679449558,
                  "max_abs_err": 0.3125,
                  "rel_l2": 0.017736158018626547,
                  "cos_sim": 0.9998721846554932
                },
                "real_vs_fake": {
                  "mae": 0.0007405290962196887,
                  "max_abs_err": 0.05859375,
                  "rel_l2": 0.003457194669856003,
                  "cos_sim": 0.9999942244368968
                }
              },
              "factorial": {
                "groups": [
                  "query",
                  "key",
                  "value",
                  "out"
                ],
                "cells": [
                  {
                    "mask": 0,
                    "groups": [],
                    "error": 0.0
                  },
                  {
                    "mask": 1,
                    "groups": [
                      "query"
                    ],
                    "error": 0.0006313308840617537
                  },
                  {
                    "mask": 2,
                    "groups": [
                      "key"
                    ],
                    "error": 0.002377365017309785
                  },
                  {
                    "mask": 3,
                    "groups": [
                      "query",
                      "key"
                    ],
                    "error": 0.0024545053020119667
                  },
                  {
                    "mask": 4,
                    "groups": [
                      "value"
                    ],
                    "error": 0.002079850295558572
                  },
                  {
                    "mask": 5,
                    "groups": [
                      "query",
                      "value"
                    ],
                    "error": 0.0021908574271947145
                  },
                  {
                    "mask": 6,
                    "groups": [
                      "key",
                      "value"
                    ],
                    "error": 0.003997161518782377
                  },
                  {
                    "mask": 7,
                    "groups": [
                      "query",
                      "key",
                      "value"
                    ],
                    "error": 0.004055985249578953
                  },
                  {
                    "mask": 8,
                    "groups": [
                      "out"
                    ],
                    "error": 0.0010563005926087499
                  },
                  {
                    "mask": 9,
                    "groups": [
                      "query",
                      "out"
                    ],
                    "error": 0.0013353256508708
                  },
                  {
                    "mask": 10,
                    "groups": [
                      "key",
                      "out"
                    ],
                    "error": 0.0028820147272199392
                  },
                  {
                    "mask": 11,
                    "groups": [
                      "query",
                      "key",
                      "out"
                    ],
                    "error": 0.002940082922577858
                  },
                  {
                    "mask": 12,
                    "groups": [
                      "value",
                      "out"
                    ],
                    "error": 0.0024798200465738773
                  },
                  {
                    "mask": 13,
                    "groups": [
                      "query",
                      "value",
                      "out"
                    ],
                    "error": 0.0025721299462020397
                  },
                  {
                    "mask": 14,
                    "groups": [
                      "key",
                      "value",
                      "out"
                    ],
                    "error": 0.004331519361585379
                  },
                  {
                    "mask": 15,
                    "groups": [
                      "query",
                      "key",
                      "value",
                      "out"
                    ],
                    "error": 0.004384883679449558
                  }
                ],
                "errors": {
                  "fp": 0.0,
                  "query": 0.0006313308840617537,
                  "key": 0.002377365017309785,
                  "query+key": 0.0024545053020119667,
                  "value": 0.002079850295558572,
                  "query+value": 0.0021908574271947145,
                  "key+value": 0.003997161518782377,
                  "query+key+value": 0.004055985249578953,
                  "out": 0.0010563005926087499,
                  "query+out": 0.0013353256508708,
                  "key+out": 0.0028820147272199392,
                  "query+key+out": 0.002940082922577858,
                  "value+out": 0.0024798200465738773,
                  "query+value+out": 0.0025721299462020397,
                  "key+value+out": 0.004331519361585379,
                  "query+key+value+out": 0.004384883679449558
                },
                "main_effects": {
                  "query": 0.0001701336877886206,
                  "key": 0.0018847378669306636,
                  "value": 0.0015519103035330772,
                  "out": 0.0005243776540737599
                },
                "main_effects_at_fp": {
                  "query": 0.0006313308840617537,
                  "key": 0.002377365017309785,
                  "value": 0.002079850295558572,
                  "out": 0.0010563005926087499
                },
                "interactions": {
                  "query:key": -0.00021656911121681333,
                  "query:value": -0.00018251483561471105,
                  "query:out": -9.888364002108574e-05,
                  "key:value": -4.602968692779541e-05,
                  "key:out": -0.00022201350657269359,
                  "value:out": -0.00032650603679940104
                },
                "interactions_at_fp": {
                  "query:key": -0.0005541905993595719,
                  "query:value": -0.000520323752425611,
                  "query:out": -0.0003523058257997036,
                  "key:value": -0.00046005379408597946,
                  "key:out": -0.0005516508826985955,
                  "value:out": -0.0006563308415934443
                },
                "non_monotonic": [],
                "non_monotonic_details": []
              },
              "drift": {
                "cal": {
                  "query.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.14030546933235077,
                    "calls": 1,
                    "elements": 7077888
                  },
                  "key.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.1389036314869929,
                    "calls": 1,
                    "elements": 7077888
                  },
                  "value.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.1165755418750848,
                    "calls": 1,
                    "elements": 7077888
                  },
                  "out.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.11152237206396728,
                    "calls": 1,
                    "elements": 7077888
                  }
                },
                "test": {
                  "query.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9788851523746576,
                    "p99_ratio": 0.14039021953546718,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "key.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9788851192951704,
                    "p99_ratio": 0.13891403992237564,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "value.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.11696535355059604,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "out.smoothed": {
                    "clip_rate": 1.4128508391203703e-06,
                    "max_ratio": 1.1424412841809861,
                    "p99_ratio": 0.1124714543981139,
                    "calls": 1,
                    "elements": 3538944
                  }
                },
                "wrist": {
                  "query.smoothed": {
                    "clip_rate": 4.012496383101852e-05,
                    "max_ratio": 1.3804831347271156,
                    "p99_ratio": 0.13268642957933247,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "key.smoothed": {
                    "clip_rate": 2.5996455439814815e-05,
                    "max_ratio": 1.2582912855100852,
                    "p99_ratio": 0.13389385496931253,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "value.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.1117315429736244,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "out.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9972634178229962,
                    "p99_ratio": 0.12848465766068945,
                    "calls": 1,
                    "elements": 3538944
                  }
                },
                "gain": {
                  "query.smoothed": {
                    "clip_rate": 0.00035377785011574077,
                    "max_ratio": 1.9577703047493151,
                    "p99_ratio": 0.28078043907093436,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "key.smoothed": {
                    "clip_rate": 0.0009358723958333334,
                    "max_ratio": 1.9577702385903408,
                    "p99_ratio": 0.2778280798447513,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "value.smoothed": {
                    "clip_rate": 3.108271846064815e-05,
                    "max_ratio": 2.0,
                    "p99_ratio": 0.23393070710119207,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "out.smoothed": {
                    "clip_rate": 0.008987709327980323,
                    "max_ratio": 4.278801865599836,
                    "p99_ratio": 0.9211825289070305,
                    "calls": 1,
                    "elements": 3538944
                  }
                }
              },
              "latency": null,
              "compare": null
            },
            "smoothquant_dynamic": {
              "bytes": 5354512,
              "conformance": {
                "fake": {
                  "mae": 0.0021413725335150957,
                  "max_abs_err": 0.15625,
                  "rel_l2": 0.008452543561002617,
                  "cos_sim": 0.9999650567121784
                },
                "real": {
                  "mae": 0.0021413725335150957,
                  "max_abs_err": 0.15625,
                  "rel_l2": 0.008452543561002617,
                  "cos_sim": 0.9999650567121784
                },
                "real_vs_fake": {
                  "mae": 0.0021413725335150957,
                  "max_abs_err": 0.15625,
                  "rel_l2": 0.008452543561002617,
                  "cos_sim": 0.9999650567121784
                }
              },
              "factorial": {
                "groups": [
                  "query",
                  "key",
                  "value",
                  "out"
                ],
                "cells": [],
                "errors": {},
                "main_effects": {},
                "interactions": {},
                "non_monotonic": []
              },
              "drift": {
                "cal": {
                  "query.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.14030546933235077,
                    "calls": 1,
                    "elements": 7077888
                  },
                  "key.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.1389036314869929,
                    "calls": 1,
                    "elements": 7077888
                  },
                  "value.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.1165755418750848,
                    "calls": 1,
                    "elements": 7077888
                  },
                  "out.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.11152237206396728,
                    "calls": 1,
                    "elements": 7077888
                  }
                },
                "test": {
                  "query.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9788851523746576,
                    "p99_ratio": 0.14039021953546718,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "key.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9788851192951704,
                    "p99_ratio": 0.13891403992237564,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "value.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.11696535355059604,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "out.smoothed": {
                    "clip_rate": 1.4128508391203703e-06,
                    "max_ratio": 1.1424412841809861,
                    "p99_ratio": 0.1124714543981139,
                    "calls": 1,
                    "elements": 3538944
                  }
                },
                "wrist": {
                  "query.smoothed": {
                    "clip_rate": 4.012496383101852e-05,
                    "max_ratio": 1.3804831347271156,
                    "p99_ratio": 0.13268642957933247,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "key.smoothed": {
                    "clip_rate": 2.5996455439814815e-05,
                    "max_ratio": 1.2582912855100852,
                    "p99_ratio": 0.13389385496931253,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "value.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.1117315429736244,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "out.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9972634178229962,
                    "p99_ratio": 0.12848465766068945,
                    "calls": 1,
                    "elements": 3538944
                  }
                },
                "gain": {
                  "query.smoothed": {
                    "clip_rate": 0.00035377785011574077,
                    "max_ratio": 1.9577703047493151,
                    "p99_ratio": 0.28078043907093436,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "key.smoothed": {
                    "clip_rate": 0.0009358723958333334,
                    "max_ratio": 1.9577702385903408,
                    "p99_ratio": 0.2778280798447513,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "value.smoothed": {
                    "clip_rate": 3.108271846064815e-05,
                    "max_ratio": 2.0,
                    "p99_ratio": 0.23393070710119207,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "out.smoothed": {
                    "clip_rate": 0.008987709327980323,
                    "max_ratio": 4.278801865599836,
                    "p99_ratio": 0.9211825289070305,
                    "calls": 1,
                    "elements": 3538944
                  }
                }
              },
              "latency": null,
              "compare": null
            },
            "smoothquant_static": {
              "bytes": 5354512,
              "conformance": {
                "fake": {
                  "mae": 0.004035755060613155,
                  "max_abs_err": 0.26171875,
                  "rel_l2": 0.016012849646820444,
                  "cos_sim": 0.9998803443300407
                },
                "real": {
                  "mae": 0.004035755060613155,
                  "max_abs_err": 0.26171875,
                  "rel_l2": 0.016012849646820444,
                  "cos_sim": 0.9998803443300407
                },
                "real_vs_fake": {
                  "mae": 0.004035755060613155,
                  "max_abs_err": 0.26171875,
                  "rel_l2": 0.016012849646820444,
                  "cos_sim": 0.9998803443300407
                }
              },
              "factorial": {
                "groups": [
                  "query",
                  "key",
                  "value",
                  "out"
                ],
                "cells": [],
                "errors": {},
                "main_effects": {},
                "interactions": {},
                "non_monotonic": []
              },
              "drift": {
                "cal": {
                  "query.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.14030546933235077,
                    "calls": 1,
                    "elements": 7077888
                  },
                  "key.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.1389036314869929,
                    "calls": 1,
                    "elements": 7077888
                  },
                  "value.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.1165755418750848,
                    "calls": 1,
                    "elements": 7077888
                  },
                  "out.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.11152237206396728,
                    "calls": 1,
                    "elements": 7077888
                  }
                },
                "test": {
                  "query.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9788851523746576,
                    "p99_ratio": 0.14039021953546718,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "key.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9788851192951704,
                    "p99_ratio": 0.13891403992237564,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "value.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.11696535355059604,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "out.smoothed": {
                    "clip_rate": 1.4128508391203703e-06,
                    "max_ratio": 1.1424412841809861,
                    "p99_ratio": 0.1124714543981139,
                    "calls": 1,
                    "elements": 3538944
                  }
                },
                "wrist": {
                  "query.smoothed": {
                    "clip_rate": 4.012496383101852e-05,
                    "max_ratio": 1.3804831347271156,
                    "p99_ratio": 0.13268642957933247,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "key.smoothed": {
                    "clip_rate": 2.5996455439814815e-05,
                    "max_ratio": 1.2582912855100852,
                    "p99_ratio": 0.13389385496931253,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "value.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.1117315429736244,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "out.smoothed": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9972634178229962,
                    "p99_ratio": 0.12848465766068945,
                    "calls": 1,
                    "elements": 3538944
                  }
                },
                "gain": {
                  "query.smoothed": {
                    "clip_rate": 0.00035377785011574077,
                    "max_ratio": 1.9577703047493151,
                    "p99_ratio": 0.28078043907093436,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "key.smoothed": {
                    "clip_rate": 0.0009358723958333334,
                    "max_ratio": 1.9577702385903408,
                    "p99_ratio": 0.2778280798447513,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "value.smoothed": {
                    "clip_rate": 3.108271846064815e-05,
                    "max_ratio": 2.0,
                    "p99_ratio": 0.23393070710119207,
                    "calls": 1,
                    "elements": 3538944
                  },
                  "out.smoothed": {
                    "clip_rate": 0.008987709327980323,
                    "max_ratio": 4.278801865599836,
                    "p99_ratio": 0.9211825289070305,
                    "calls": 1,
                    "elements": 3538944
                  }
                }
              },
              "latency": null,
              "compare": null
            }
          },
          "fp_bytes": 10616832,
          "fp_drift": {}
        }
      },
      {
        "name": "pi05_fine_grained_selector_v1.json",
        "path": "results/pi05_fine_grained_selector_v1.json",
        "report": {
          "schema": "pi05_fine_grained_selector_v1",
          "device": "NVIDIA A800-SXM4-80GB",
          "torch_version": "2.10.0+cu129",
          "checkpoint": "/workspace/models/openpi/pi05_base/params",
          "revision": "dacf0ff24ac1570e2872be389a4ce5f9a0ebd039",
          "checkpoint_sha256": "bfb70a2954bc1b97563c9cf09973bf55dbe1d5a8980f293a6ebab5e4a753c5b1",
          "hash_source": "SHA256 of sorted JSON {params/path: manifest sha256}",
          "quantizer": "rtn",
          "scope": "attention",
          "format": "W4A16",
          "group_size": 128,
          "kernel": "triton",
          "calibration_source": "none",
          "split": {
            "selection": [
              "episode_20261020_073747_put_the_bread_into_the_bowl",
              "episode_20261020_082042_put_the_bread_into_the_bowl"
            ],
            "test": [
              "episode_20261020_062801_put_the_eggplant_into_the_bowl",
              "episode_20261020_062944_put_the_eggplant_into_the_bowl",
              "episode_20261020_063032_put_the_eggplant_into_the_bowl",
              "episode_20261020_063258_put_the_eggplant_into_the_bowl",
              "episode_20261020_063346_put_the_eggplant_into_the_bowl",
              "episode_20261020_063429_put_the_eggplant_into_the_bowl",
              "episode_20261020_063506_put_the_eggplant_into_the_bowl",
              "episode_20261020_063542_put_the_eggplant_into_the_bowl",
              "episode_20261020_063618_put_the_eggplant_into_the_bowl",
              "episode_20261020_063657_put_the_eggplant_into_the_bowl",
              "episode_20261020_063739_put_the_eggplant_into_the_bowl",
              "episode_20261020_063858_put_the_eggplant_into_the_bowl",
              "episode_20261020_063934_put_the_eggplant_into_the_bowl",
              "episode_20261020_064015_put_the_eggplant_into_the_bowl",
              "episode_20261020_064047_put_the_eggplant_into_the_bowl",
              "episode_20261020_064128_put_the_eggplant_into_the_bowl",
              "episode_20261020_064204_put_the_eggplant_into_the_bowl",
              "episode_20261020_064235_put_the_eggplant_into_the_bowl",
              "episode_20261020_064313_put_the_eggplant_into_the_bowl",
              "episode_20261020_064350_put_the_eggplant_into_the_bowl",
              "episode_20261020_064426_put_the_eggplant_into_the_bowl",
              "episode_20261020_064459_put_the_eggplant_into_the_bowl",
              "episode_20261020_064535_put_the_eggplant_into_the_bowl",
              "episode_20261020_064606_put_the_eggplant_into_the_bowl",
              "episode_20261020_064634_put_the_eggplant_into_the_bowl",
              "episode_20261020_064706_put_the_eggplant_into_the_bowl",
              "episode_20261020_064738_put_the_eggplant_into_the_bowl",
              "episode_20261020_064813_put_the_eggplant_into_the_bowl",
              "episode_20261020_064849_put_the_eggplant_into_the_bowl",
              "episode_20261020_064923_put_the_eggplant_into_the_bowl",
              "episode_20261020_064955_put_the_eggplant_into_the_bowl",
              "episode_20261020_065030_put_the_eggplant_into_the_bowl",
              "episode_20261020_065100_put_the_eggplant_into_the_bowl",
              "episode_20261020_065134_put_the_eggplant_into_the_bowl",
              "episode_20261020_065215_put_the_eggplant_into_the_bowl",
              "episode_20261020_065245_put_the_eggplant_into_the_bowl",
              "episode_20261020_065322_put_the_eggplant_into_the_bowl",
              "episode_20261020_065352_put_the_eggplant_into_the_bowl",
              "episode_20261020_065430_put_the_eggplant_into_the_bowl",
              "episode_20261020_065507_put_the_eggplant_into_the_bowl",
              "episode_20261020_071257_put_the_eggplant_into_the_bowl",
              "episode_20261020_071331_put_the_eggplant_into_the_bowl",
              "episode_20261020_071410_put_the_eggplant_into_the_bowl",
              "episode_20261020_071443_put_the_eggplant_into_the_bowl",
              "episode_20261020_071519_put_the_eggplant_into_the_bowl",
              "episode_20261020_071601_put_the_eggplant_into_the_bowl",
              "episode_20261020_071641_put_the_eggplant_into_the_bowl",
              "episode_20261020_071718_put_the_eggplant_into_the_bowl",
              "episode_20261020_071800_put_the_eggplant_into_the_bowl",
              "episode_20261020_072030_put_the_eggplant_into_the_bowl",
              "episode_20261031_013439_put_the_eggplant_into_the_bowl"
            ]
          },
          "frames": [
            0,
            150,
            300
          ],
          "seeds": {
            "bread": 42,
            "eggplant": 43
          },
          "times_s": {
            "load_weights": 30.568592377007008,
            "bread_frames": 2.61513814330101,
            "pack_and_cache": 0.5465847961604595,
            "first_screen": 1.1009934321045876,
            "stage1": 0.4229167625308037,
            "stage2": 9.664334319531918,
            "stage3": 0.0003688894212245941,
            "isolated_baseline": 25.95190678909421,
            "coarse_baseline": 9.030576311051846,
            "eggplant_frames": 29.61901869624853,
            "held_out_replay": 17.499111384153366
          },
          "peak_gib": 18.06178045272827,
          "warm_pack_screen_s": [
            0.5826222486793995,
            0.6546805910766125,
            0.5493857599794865,
            0.5521736070513725,
            0.5521382503211498
          ],
          "params": {
            "vision.0.attn.query": 1327104,
            "vision.0.attn.key": 1327104,
            "vision.0.attn.value": 1327104,
            "vision.0.attn.out": 1327104,
            "vision.1.attn.query": 1327104,
            "vision.1.attn.key": 1327104,
            "vision.1.attn.value": 1327104,
            "vision.1.attn.out": 1327104,
            "vision.2.attn.query": 1327104,
            "vision.2.attn.key": 1327104,
            "vision.2.attn.value": 1327104,
            "vision.2.attn.out": 1327104,
            "vision.3.attn.query": 1327104,
            "vision.3.attn.key": 1327104,
            "vision.3.attn.value": 1327104,
            "vision.3.attn.out": 1327104,
            "vision.4.attn.query": 1327104,
            "vision.4.attn.key": 1327104,
            "vision.4.attn.value": 1327104,
            "vision.4.attn.out": 1327104,
            "vision.5.attn.query": 1327104,
            "vision.5.attn.key": 1327104,
            "vision.5.attn.value": 1327104,
            "vision.5.attn.out": 1327104,
            "vision.6.attn.query": 1327104,
            "vision.6.attn.key": 1327104,
            "vision.6.attn.value": 1327104,
            "vision.6.attn.out": 1327104,
            "vision.7.attn.query": 1327104,
            "vision.7.attn.key": 1327104,
            "vision.7.attn.value": 1327104,
            "vision.7.attn.out": 1327104,
            "vision.8.attn.query": 1327104,
            "vision.8.attn.key": 1327104,
            "vision.8.attn.value": 1327104,
            "vision.8.attn.out": 1327104,
            "vision.9.attn.query": 1327104,
            "vision.9.attn.key": 1327104,
            "vision.9.attn.value": 1327104,
            "vision.9.attn.out": 1327104,
            "vision.10.attn.query": 1327104,
            "vision.10.attn.key": 1327104,
            "vision.10.attn.value": 1327104,
            "vision.10.attn.out": 1327104,
            "vision.11.attn.query": 1327104,
            "vision.11.attn.key": 1327104,
            "vision.11.attn.value": 1327104,
            "vision.11.attn.out": 1327104,
            "vision.12.attn.query": 1327104,
            "vision.12.attn.key": 1327104,
            "vision.12.attn.value": 1327104,
            "vision.12.attn.out": 1327104,
            "vision.13.attn.query": 1327104,
            "vision.13.attn.key": 1327104,
            "vision.13.attn.value": 1327104,
            "vision.13.attn.out": 1327104,
            "vision.14.attn.query": 1327104,
            "vision.14.attn.key": 1327104,
            "vision.14.attn.value": 1327104,
            "vision.14.attn.out": 1327104,
            "vision.15.attn.query": 1327104,
            "vision.15.attn.key": 1327104,
            "vision.15.attn.value": 1327104,
            "vision.15.attn.out": 1327104,
            "vision.16.attn.query": 1327104,
            "vision.16.attn.key": 1327104,
            "vision.16.attn.value": 1327104,
            "vision.16.attn.out": 1327104,
            "vision.17.attn.query": 1327104,
            "vision.17.attn.key": 1327104,
            "vision.17.attn.value": 1327104,
            "vision.17.attn.out": 1327104,
            "vision.18.attn.query": 1327104,
            "vision.18.attn.key": 1327104,
            "vision.18.attn.value": 1327104,
            "vision.18.attn.out": 1327104,
            "vision.19.attn.query": 1327104,
            "vision.19.attn.key": 1327104,
            "vision.19.attn.value": 1327104,
            "vision.19.attn.out": 1327104,
            "vision.20.attn.query": 1327104,
            "vision.20.attn.key": 1327104,
            "vision.20.attn.value": 1327104,
            "vision.20.attn.out": 1327104,
            "vision.21.attn.query": 1327104,
            "vision.21.attn.key": 1327104,
            "vision.21.attn.value": 1327104,
            "vision.21.attn.out": 1327104,
            "vision.22.attn.query": 1327104,
            "vision.22.attn.key": 1327104,
            "vision.22.attn.value": 1327104,
            "vision.22.attn.out": 1327104,
            "vision.23.attn.query": 1327104,
            "vision.23.attn.key": 1327104,
            "vision.23.attn.value": 1327104,
            "vision.23.attn.out": 1327104,
            "vision.24.attn.query": 1327104,
            "vision.24.attn.key": 1327104,
            "vision.24.attn.value": 1327104,
            "vision.24.attn.out": 1327104,
            "vision.25.attn.query": 1327104,
            "vision.25.attn.key": 1327104,
            "vision.25.attn.value": 1327104,
            "vision.25.attn.out": 1327104,
            "vision.26.attn.query": 1327104,
            "vision.26.attn.key": 1327104,
            "vision.26.attn.value": 1327104,
            "vision.26.attn.out": 1327104,
            "llm.0.q": 4194304,
            "llm.0.kv": 1048576,
            "llm.0.out": 4194304,
            "llm.1.q": 4194304,
            "llm.1.kv": 1048576,
            "llm.1.out": 4194304,
            "llm.2.q": 4194304,
            "llm.2.kv": 1048576,
            "llm.2.out": 4194304,
            "llm.3.q": 4194304,
            "llm.3.kv": 1048576,
            "llm.3.out": 4194304,
            "llm.4.q": 4194304,
            "llm.4.kv": 1048576,
            "llm.4.out": 4194304,
            "llm.5.q": 4194304,
            "llm.5.kv": 1048576,
            "llm.5.out": 4194304,
            "llm.6.q": 4194304,
            "llm.6.kv": 1048576,
            "llm.6.out": 4194304,
            "llm.7.q": 4194304,
            "llm.7.kv": 1048576,
            "llm.7.out": 4194304,
            "llm.8.q": 4194304,
            "llm.8.kv": 1048576,
            "llm.8.out": 4194304,
            "llm.9.q": 4194304,
            "llm.9.kv": 1048576,
            "llm.9.out": 4194304,
            "llm.10.q": 4194304,
            "llm.10.kv": 1048576,
            "llm.10.out": 4194304,
            "llm.11.q": 4194304,
            "llm.11.kv": 1048576,
            "llm.11.out": 4194304,
            "llm.12.q": 4194304,
            "llm.12.kv": 1048576,
            "llm.12.out": 4194304,
            "llm.13.q": 4194304,
            "llm.13.kv": 1048576,
            "llm.13.out": 4194304,
            "llm.14.q": 4194304,
            "llm.14.kv": 1048576,
            "llm.14.out": 4194304,
            "llm.15.q": 4194304,
            "llm.15.kv": 1048576,
            "llm.15.out": 4194304,
            "llm.16.q": 4194304,
            "llm.16.kv": 1048576,
            "llm.16.out": 4194304,
            "llm.17.q": 4194304,
            "llm.17.kv": 1048576,
            "llm.17.out": 4194304,
            "expert.0.q": 2097152,
            "expert.0.kv": 524288,
            "expert.0.out": 2097152,
            "expert.1.q": 2097152,
            "expert.1.kv": 524288,
            "expert.1.out": 2097152,
            "expert.2.q": 2097152,
            "expert.2.kv": 524288,
            "expert.2.out": 2097152,
            "expert.3.q": 2097152,
            "expert.3.kv": 524288,
            "expert.3.out": 2097152,
            "expert.4.q": 2097152,
            "expert.4.kv": 524288,
            "expert.4.out": 2097152,
            "expert.5.q": 2097152,
            "expert.5.kv": 524288,
            "expert.5.out": 2097152,
            "expert.6.q": 2097152,
            "expert.6.kv": 524288,
            "expert.6.out": 2097152,
            "expert.7.q": 2097152,
            "expert.7.kv": 524288,
            "expert.7.out": 2097152,
            "expert.8.q": 2097152,
            "expert.8.kv": 524288,
            "expert.8.out": 2097152,
            "expert.9.q": 2097152,
            "expert.9.kv": 524288,
            "expert.9.out": 2097152,
            "expert.10.q": 2097152,
            "expert.10.kv": 524288,
            "expert.10.out": 2097152,
            "expert.11.q": 2097152,
            "expert.11.kv": 524288,
            "expert.11.out": 2097152,
            "expert.12.q": 2097152,
            "expert.12.kv": 524288,
            "expert.12.out": 2097152,
            "expert.13.q": 2097152,
            "expert.13.kv": 524288,
            "expert.13.out": 2097152,
            "expert.14.q": 2097152,
            "expert.14.kv": 524288,
            "expert.14.out": 2097152,
            "expert.15.q": 2097152,
            "expert.15.kv": 524288,
            "expert.15.out": 2097152,
            "expert.16.q": 2097152,
            "expert.16.kv": 524288,
            "expert.16.out": 2097152,
            "expert.17.q": 2097152,
            "expert.17.kv": 524288,
            "expert.17.out": 2097152
          },
          "budget": 0.05,
          "taylor": {
            "vision.0.attn.query": 0.03674577921628952,
            "vision.0.attn.key": 0.2737453877925873,
            "vision.0.attn.value": 1.1433154344558716,
            "vision.0.attn.out": 0.7264125347137451,
            "vision.1.attn.query": 0.07879452407360077,
            "vision.1.attn.key": 0.08967109024524689,
            "vision.1.attn.value": 0.2978348135948181,
            "vision.1.attn.out": 0.39721953868865967,
            "vision.2.attn.query": 0.051142919808626175,
            "vision.2.attn.key": 0.21138259768486023,
            "vision.2.attn.value": 0.5684815645217896,
            "vision.2.attn.out": 0.34778428077697754,
            "vision.3.attn.query": 0.07928548753261566,
            "vision.3.attn.key": 0.08678590506315231,
            "vision.3.attn.value": 0.5548784732818604,
            "vision.3.attn.out": 0.9545263051986694,
            "vision.4.attn.query": 0.16521494090557098,
            "vision.4.attn.key": 0.14864394068717957,
            "vision.4.attn.value": 0.10000692307949066,
            "vision.4.attn.out": 0.028021112084388733,
            "vision.5.attn.query": 0.13861358165740967,
            "vision.5.attn.key": 0.05544855073094368,
            "vision.5.attn.value": 0.235828697681427,
            "vision.5.attn.out": 0.2669869661331177,
            "vision.6.attn.query": 0.3868884742259979,
            "vision.6.attn.key": 0.1078169047832489,
            "vision.6.attn.value": 0.28501033782958984,
            "vision.6.attn.out": 0.29404884576797485,
            "vision.7.attn.query": 0.07772453129291534,
            "vision.7.attn.key": 0.5582928657531738,
            "vision.7.attn.value": 0.1843947470188141,
            "vision.7.attn.out": 0.1478409767150879,
            "vision.8.attn.query": 0.661841630935669,
            "vision.8.attn.key": 0.004212856292724609,
            "vision.8.attn.value": 0.30078837275505066,
            "vision.8.attn.out": 0.05130067467689514,
            "vision.9.attn.query": 0.17541718482971191,
            "vision.9.attn.key": 0.5991517901420593,
            "vision.9.attn.value": 0.11703065037727356,
            "vision.9.attn.out": 1.037135124206543,
            "vision.10.attn.query": 0.6959194540977478,
            "vision.10.attn.key": 0.15887156128883362,
            "vision.10.attn.value": 0.3557834327220917,
            "vision.10.attn.out": 0.36487460136413574,
            "vision.11.attn.query": 0.32516250014305115,
            "vision.11.attn.key": 0.4481976628303528,
            "vision.11.attn.value": 0.6654360890388489,
            "vision.11.attn.out": 0.19133539497852325,
            "vision.12.attn.query": 0.3594510555267334,
            "vision.12.attn.key": 0.11172796785831451,
            "vision.12.attn.value": 2.276370048522949,
            "vision.12.attn.out": 0.5038377642631531,
            "vision.13.attn.query": 0.25193291902542114,
            "vision.13.attn.key": 0.01638292521238327,
            "vision.13.attn.value": 0.9348453283309937,
            "vision.13.attn.out": 1.1473418474197388,
            "vision.14.attn.query": 0.7892809510231018,
            "vision.14.attn.key": 0.7827355265617371,
            "vision.14.attn.value": 1.1248044967651367,
            "vision.14.attn.out": 0.08391766995191574,
            "vision.15.attn.query": 0.8486959934234619,
            "vision.15.attn.key": 0.732480525970459,
            "vision.15.attn.value": 0.37160152196884155,
            "vision.15.attn.out": 0.08716756105422974,
            "vision.16.attn.query": 1.130983829498291,
            "vision.16.attn.key": 0.06873960793018341,
            "vision.16.attn.value": 0.8295612335205078,
            "vision.16.attn.out": 0.15574227273464203,
            "vision.17.attn.query": 0.24272873997688293,
            "vision.17.attn.key": 0.8858681917190552,
            "vision.17.attn.value": 1.863361120223999,
            "vision.17.attn.out": 0.7792213559150696,
            "vision.18.attn.query": 0.08928076922893524,
            "vision.18.attn.key": 0.4993627965450287,
            "vision.18.attn.value": 0.6098595857620239,
            "vision.18.attn.out": 0.7794031500816345,
            "vision.19.attn.query": 0.5005537271499634,
            "vision.19.attn.key": 0.07985909283161163,
            "vision.19.attn.value": 0.3968864679336548,
            "vision.19.attn.out": 1.067500114440918,
            "vision.20.attn.query": 0.577806293964386,
            "vision.20.attn.key": 0.24399380385875702,
            "vision.20.attn.value": 1.8872671127319336,
            "vision.20.attn.out": 1.3077478408813477,
            "vision.21.attn.query": 0.8874504566192627,
            "vision.21.attn.key": 0.6272891759872437,
            "vision.21.attn.value": 0.7992451786994934,
            "vision.21.attn.out": 0.7225627303123474,
            "vision.22.attn.query": 0.7650372982025146,
            "vision.22.attn.key": 0.2112131267786026,
            "vision.22.attn.value": 0.7162091732025146,
            "vision.22.attn.out": 1.2984241247177124,
            "vision.23.attn.query": 0.2939741015434265,
            "vision.23.attn.key": 0.5823806524276733,
            "vision.23.attn.value": 0.9531407356262207,
            "vision.23.attn.out": 0.34076863527297974,
            "vision.24.attn.query": 0.155152827501297,
            "vision.24.attn.key": 0.5733151435852051,
            "vision.24.attn.value": 0.16257688403129578,
            "vision.24.attn.out": 0.4153837561607361,
            "vision.25.attn.query": 0.28168487548828125,
            "vision.25.attn.key": 1.145819902420044,
            "vision.25.attn.value": 0.6884056329727173,
            "vision.25.attn.out": 0.4191458225250244,
            "vision.26.attn.query": 0.5138828754425049,
            "vision.26.attn.key": 0.42346256971359253,
            "vision.26.attn.value": 0.4872562885284424,
            "vision.26.attn.out": 0.10564350336790085,
            "llm.0.q": 0.09668999165296555,
            "llm.0.kv": 4.864377021789551,
            "llm.0.out": 1.8656983375549316,
            "llm.1.q": 0.7433916330337524,
            "llm.1.kv": 4.4812750816345215,
            "llm.1.out": 0.48894134163856506,
            "llm.2.q": 0.4493260681629181,
            "llm.2.kv": 0.2382705956697464,
            "llm.2.out": 1.1713379621505737,
            "llm.3.q": 0.37130022048950195,
            "llm.3.kv": 0.2266579270362854,
            "llm.3.out": 0.07003480195999146,
            "llm.4.q": 0.5822869539260864,
            "llm.4.kv": 3.221949577331543,
            "llm.4.out": 0.3631962537765503,
            "llm.5.q": 0.10792890191078186,
            "llm.5.kv": 1.6452405452728271,
            "llm.5.out": 0.7667372226715088,
            "llm.6.q": 0.21044117212295532,
            "llm.6.kv": 3.8324239253997803,
            "llm.6.out": 1.4043543338775635,
            "llm.7.q": 0.1916993260383606,
            "llm.7.kv": 0.5430117845535278,
            "llm.7.out": 0.38802677392959595,
            "llm.8.q": 0.031848520040512085,
            "llm.8.kv": 1.224501132965088,
            "llm.8.out": 0.4118031859397888,
            "llm.9.q": 0.4699961841106415,
            "llm.9.kv": 0.19929851591587067,
            "llm.9.out": 0.31142711639404297,
            "llm.10.q": 0.27581989765167236,
            "llm.10.kv": 0.09890638291835785,
            "llm.10.out": 0.8659961223602295,
            "llm.11.q": 0.15043017268180847,
            "llm.11.kv": 0.281149685382843,
            "llm.11.out": 1.4685018062591553,
            "llm.12.q": 0.4179396629333496,
            "llm.12.kv": 1.792999267578125,
            "llm.12.out": 0.18432900309562683,
            "llm.13.q": 0.02681829407811165,
            "llm.13.kv": 0.44823139905929565,
            "llm.13.out": 0.32008278369903564,
            "llm.14.q": 0.09472830593585968,
            "llm.14.kv": 0.09122204780578613,
            "llm.14.out": 0.5032022595405579,
            "llm.15.q": 0.0008625222835689783,
            "llm.15.kv": 0.2763112187385559,
            "llm.15.out": 0.031088756397366524,
            "llm.16.q": 0.00044514541514217854,
            "llm.16.kv": 0.33509331941604614,
            "llm.16.out": 0.060024190694093704,
            "llm.17.q": 0.0,
            "llm.17.kv": 0.002672247588634491,
            "llm.17.out": 0.0,
            "expert.0.q": 0.00969418790191412,
            "expert.0.kv": 0.002095505129545927,
            "expert.0.out": 0.308498740196228,
            "expert.1.q": 7.566064596176147e-05,
            "expert.1.kv": 0.10094799101352692,
            "expert.1.out": 0.18829427659511566,
            "expert.2.q": 0.05900348722934723,
            "expert.2.kv": 0.0011472655460238457,
            "expert.2.out": 0.15294644236564636,
            "expert.3.q": 0.05978461727499962,
            "expert.3.kv": 0.005734422244131565,
            "expert.3.out": 0.12112867832183838,
            "expert.4.q": 0.010868239216506481,
            "expert.4.kv": 0.1138162910938263,
            "expert.4.out": 0.014661027118563652,
            "expert.5.q": 0.02549215592443943,
            "expert.5.kv": 0.025488894432783127,
            "expert.5.out": 0.10670110583305359,
            "expert.6.q": 0.016106517985463142,
            "expert.6.kv": 0.2701529264450073,
            "expert.6.out": 0.10879981517791748,
            "expert.7.q": 0.021933890879154205,
            "expert.7.kv": 0.0336194783449173,
            "expert.7.out": 0.1752830147743225,
            "expert.8.q": 0.10522103309631348,
            "expert.8.kv": 0.01557096466422081,
            "expert.8.out": 0.3986450731754303,
            "expert.9.q": 0.019088618457317352,
            "expert.9.kv": 0.04468780755996704,
            "expert.9.out": 0.49612846970558167,
            "expert.10.q": 0.09215184301137924,
            "expert.10.kv": 0.019422143697738647,
            "expert.10.out": 0.5034438967704773,
            "expert.11.q": 0.1276048719882965,
            "expert.11.kv": 0.2648940086364746,
            "expert.11.out": 0.029466144740581512,
            "expert.12.q": 0.08941494673490524,
            "expert.12.kv": 0.16185858845710754,
            "expert.12.out": 0.11757864058017731,
            "expert.13.q": 0.21860060095787048,
            "expert.13.kv": 0.5499973297119141,
            "expert.13.out": 0.8818471431732178,
            "expert.14.q": 0.13074897229671478,
            "expert.14.kv": 0.07079865038394928,
            "expert.14.out": 0.2297261357307434,
            "expert.15.q": 0.23701901733875275,
            "expert.15.kv": 0.23089683055877686,
            "expert.15.out": 0.7791320085525513,
            "expert.16.q": 0.05465846508741379,
            "expert.16.kv": 0.3860034644603729,
            "expert.16.out": 0.23270292580127716,
            "expert.17.q": 0.012434272095561028,
            "expert.17.kv": 0.06725668907165527,
            "expert.17.out": 0.0800643116235733
          },
          "taylor_density": {
            "vision.0.attn.query": 2.768869599992881e-08,
            "vision.0.attn.key": 2.0627274711898033e-07,
            "vision.0.attn.value": 8.615115578401328e-07,
            "vision.0.attn.out": 5.473666982495307e-07,
            "vision.1.attn.query": 5.9373285042921105e-08,
            "vision.1.attn.key": 6.756900005217895e-08,
            "vision.1.attn.value": 2.2442462203023887e-07,
            "vision.1.attn.out": 2.9931304456068227e-07,
            "vision.2.attn.query": 3.8537235822231096e-08,
            "vision.2.attn.key": 1.592811096077325e-07,
            "vision.2.attn.value": 4.283624829115047e-07,
            "vision.2.attn.out": 2.6206256689526787e-07,
            "vision.3.attn.query": 5.97432360482793e-08,
            "vision.3.attn.key": 6.539495402255763e-08,
            "vision.3.attn.value": 4.1811227551259006e-07,
            "vision.3.attn.out": 7.192550886732837e-07,
            "vision.4.attn.query": 1.2449283620995113e-07,
            "vision.4.attn.key": 1.1200624870935479e-07,
            "vision.4.attn.value": 7.535726143504251e-08,
            "vision.4.attn.out": 2.1114480918141106e-08,
            "vision.5.attn.query": 1.0444816808434733e-07,
            "vision.5.attn.key": 4.178161676171851e-08,
            "vision.5.attn.value": 1.7770174581752974e-07,
            "vision.5.attn.out": 2.011801382055345e-07,
            "vision.6.attn.query": 2.915283762433072e-07,
            "vision.6.attn.key": 8.124224234366628e-08,
            "vision.6.attn.value": 2.1476111731227535e-07,
            "vision.6.attn.out": 2.2157181785901848e-07,
            "vision.7.attn.query": 5.856702360396423e-08,
            "vision.7.attn.key": 4.2068509005562023e-07,
            "vision.7.attn.value": 1.389452122959573e-07,
            "vision.7.attn.out": 1.114011989377531e-07,
            "vision.8.attn.query": 4.987112019372023e-07,
            "vision.8.attn.key": 3.174473359077065e-09,
            "vision.8.attn.value": 2.2665018925046617e-07,
            "vision.8.attn.out": 3.86561073411693e-08,
            "vision.9.attn.query": 1.3218043561748884e-07,
            "vision.9.attn.key": 4.5147312504676295e-07,
            "vision.9.attn.value": 8.818498804711127e-08,
            "vision.9.attn.out": 7.815025229420927e-07,
            "vision.10.attn.query": 5.243895384971697e-07,
            "vision.10.attn.key": 1.1971296996228904e-07,
            "vision.10.attn.value": 2.6809009144881764e-07,
            "vision.10.attn.out": 2.749404729125492e-07,
            "vision.11.attn.query": 2.450165926280466e-07,
            "vision.11.attn.key": 3.377261034782148e-07,
            "vision.11.attn.value": 5.014196996157414e-07,
            "vision.11.attn.out": 1.441751324527115e-07,
            "vision.12.attn.query": 2.708537202259457e-07,
            "vision.12.attn.key": 8.418930834231117e-08,
            "vision.12.attn.value": 1.7152913777088678e-06,
            "vision.12.attn.out": 3.7965205761052116e-07,
            "vision.13.attn.query": 1.8983660589179232e-07,
            "vision.13.attn.key": 1.234486913789972e-08,
            "vision.13.attn.value": 7.04425070176108e-07,
            "vision.13.attn.out": 8.645455423386101e-07,
            "vision.14.attn.query": 5.947393354425138e-07,
            "vision.14.attn.key": 5.898072242731067e-07,
            "vision.14.attn.value": 8.475631877871943e-07,
            "vision.14.attn.out": 6.323368021791491e-08,
            "vision.15.attn.query": 6.395097847820984e-07,
            "vision.15.attn.key": 5.519390537369031e-07,
            "vision.15.attn.value": 2.8000934513711175e-07,
            "vision.15.attn.out": 6.568253961575711e-08,
            "vision.16.attn.query": 8.522194413537228e-07,
            "vision.16.attn.key": 5.1796700130647944e-08,
            "vision.16.attn.value": 6.250913519366288e-07,
            "vision.16.attn.out": 1.1735498705048138e-07,
            "vision.17.attn.query": 1.829010687759836e-07,
            "vision.17.attn.key": 6.675197962774998e-07,
            "vision.17.attn.value": 1.4040807052228002e-06,
            "vision.17.attn.out": 5.871592248347301e-07,
            "vision.18.attn.query": 6.72748851852871e-08,
            "vision.18.attn.key": 3.762800779328739e-07,
            "vision.18.attn.value": 4.5954166799438773e-07,
            "vision.18.attn.out": 5.872962104564785e-07,
            "vision.19.attn.query": 3.7717746849528247e-07,
            "vision.19.attn.key": 6.017545936988483e-08,
            "vision.19.attn.value": 2.9906206893631156e-07,
            "vision.19.attn.out": 8.043831639727693e-07,
            "vision.20.attn.query": 4.353888572141942e-07,
            "vision.20.attn.key": 1.8385432027840848e-07,
            "vision.20.attn.value": 1.4220943593960486e-06,
            "vision.20.attn.out": 9.854147383184344e-07,
            "vision.21.attn.query": 6.687120652332166e-07,
            "vision.21.attn.key": 4.726752206211749e-07,
            "vision.21.attn.value": 6.022475847405278e-07,
            "vision.21.attn.out": 5.444657919140832e-07,
            "vision.22.attn.query": 5.76471247319362e-07,
            "vision.22.attn.key": 1.591534098146058e-07,
            "vision.22.attn.value": 5.396782567172691e-07,
            "vision.22.attn.out": 9.783891275421613e-07,
            "vision.23.attn.query": 2.2151549655748647e-07,
            "vision.23.attn.key": 4.388357298506171e-07,
            "vision.23.attn.value": 7.18211033668967e-07,
            "vision.23.attn.out": 2.5677613455537754e-07,
            "vision.24.attn.query": 1.1691082801445629e-07,
            "vision.24.attn.key": 4.320046835705454e-07,
            "vision.24.attn.value": 1.225050064134354e-07,
            "vision.24.attn.out": 3.130001538392892e-07,
            "vision.25.attn.query": 2.1225531344060546e-07,
            "vision.25.attn.key": 8.633987256613227e-07,
            "vision.25.attn.value": 5.187277206403698e-07,
            "vision.25.attn.out": 3.158349477697486e-07,
            "vision.26.attn.query": 3.872212542818836e-07,
            "vision.26.attn.key": 3.1908770504315603e-07,
            "vision.26.attn.value": 3.671575765941798e-07,
            "vision.26.attn.out": 7.960453993650901e-08,
            "llm.0.q": 2.3052690423241984e-08,
            "llm.0.kv": 4.63903143099742e-06,
            "llm.0.out": 4.448171466719941e-07,
            "llm.1.q": 1.7723837686389743e-07,
            "llm.1.kv": 4.2736769501061644e-06,
            "llm.1.out": 1.1657269993747832e-07,
            "llm.2.q": 1.0712768272469475e-07,
            "llm.2.kv": 2.272325474450554e-07,
            "llm.2.out": 2.792687325836596e-07,
            "llm.3.q": 8.852487098920392e-08,
            "llm.3.kv": 2.1615784362438717e-07,
            "llm.3.out": 1.6697597970960487e-08,
            "llm.4.q": 1.3882802818443452e-07,
            "llm.4.kv": 3.0726905606570654e-06,
            "llm.4.out": 8.659273476041562e-08,
            "llm.5.q": 2.5732255437560525e-08,
            "llm.5.kv": 1.5690236523369094e-06,
            "llm.5.out": 1.8280439917361946e-07,
            "llm.6.q": 5.017308524202235e-08,
            "llm.6.kv": 3.6548842672345927e-06,
            "llm.6.out": 3.3482416483821e-07,
            "llm.7.q": 4.5704680928793096e-08,
            "llm.7.kv": 5.178563924346236e-07,
            "llm.7.out": 9.251279209365748e-08,
            "llm.8.q": 7.593278894546529e-09,
            "llm.8.kv": 1.1677752809191588e-06,
            "llm.8.out": 9.818153046126099e-08,
            "llm.9.q": 1.1205582239881551e-07,
            "llm.9.kv": 1.900658759268481e-07,
            "llm.9.out": 7.425001058436465e-08,
            "llm.10.q": 6.576058808605012e-08,
            "llm.10.kv": 9.432447711787972e-08,
            "llm.10.out": 2.0646956500058877e-07,
            "llm.11.q": 3.586534802479946e-08,
            "llm.11.kv": 2.6812523401531507e-07,
            "llm.11.out": 3.501181140563858e-07,
            "llm.12.q": 9.964458058675518e-08,
            "llm.12.kv": 1.7099373508244753e-06,
            "llm.12.out": 4.3947459005266865e-08,
            "llm.13.q": 6.393979568031227e-09,
            "llm.13.kv": 4.2746677308969083e-07,
            "llm.13.out": 7.631368248439685e-08,
            "llm.14.q": 2.2584988101925774e-08,
            "llm.14.kv": 8.699612408236135e-08,
            "llm.14.out": 1.1997276772035548e-07,
            "llm.15.q": 2.0564133729195078e-10,
            "llm.15.kv": 2.635109126458701e-07,
            "llm.15.out": 7.412137126294738e-09,
            "llm.16.q": 1.0613093737177337e-10,
            "llm.16.kv": 3.19569892326399e-07,
            "llm.16.out": 1.4310882257007052e-08,
            "llm.17.q": 0.0,
            "llm.17.kv": 2.548453892359248e-09,
            "llm.17.out": 0.0,
            "expert.0.q": 4.6225490102358435e-09,
            "expert.0.kv": 3.996858843891005e-09,
            "expert.0.out": 1.4710366258441354e-07,
            "expert.1.q": 3.607780740821909e-11,
            "expert.1.kv": 1.925430126448191e-07,
            "expert.1.out": 8.978570775752814e-08,
            "expert.2.q": 2.813505517451631e-08,
            "expert.2.kv": 2.1882353706814683e-09,
            "expert.2.out": 7.293054693491285e-08,
            "expert.3.q": 2.8507527005672273e-08,
            "expert.3.kv": 1.0937542427313929e-08,
            "expert.3.out": 5.7758654747885885e-08,
            "expert.4.q": 5.182380302670708e-09,
            "expert.4.kv": 2.170873472095991e-07,
            "expert.4.out": 6.990922507554842e-09,
            "expert.5.q": 1.2155607187480655e-08,
            "expert.5.kv": 4.861620794827104e-08,
            "expert.5.out": 5.087905208256416e-08,
            "expert.6.q": 7.680186264735767e-09,
            "expert.6.kv": 5.152758149051806e-07,
            "expert.6.out": 5.18797946824634e-08,
            "expert.7.q": 1.0458894195153334e-08,
            "expert.7.kv": 6.412406605704746e-08,
            "expert.7.out": 8.358145464626432e-08,
            "expert.8.q": 5.017329840484308e-08,
            "expert.8.kv": 2.969925816387331e-08,
            "expert.8.out": 1.90088783824649e-07,
            "expert.9.q": 9.102162579210926e-09,
            "expert.9.kv": 8.523522865289124e-08,
            "expert.9.out": 2.3657248959807475e-07,
            "expert.10.q": 4.394142294472658e-08,
            "expert.10.kv": 3.704479922816972e-08,
            "expert.10.out": 2.400607570507418e-07,
            "expert.11.q": 6.084674453177286e-08,
            "expert.11.kv": 5.052452252130024e-07,
            "expert.11.out": 1.4050552721300846e-08,
            "expert.12.q": 4.2636369101956006e-08,
            "expert.12.kv": 3.0872075740262517e-07,
            "expert.12.out": 5.606586483963838e-08,
            "expert.13.q": 1.0423688934224629e-07,
            "expert.13.kv": 1.049036654876545e-06,
            "expert.13.out": 4.2049748572026147e-07,
            "expert.14.q": 6.23459683879446e-08,
            "expert.14.kv": 1.3503770901479584e-07,
            "expert.14.out": 1.0954195772683306e-07,
            "expert.15.q": 1.1301947466790807e-07,
            "expert.15.kv": 4.404007540870225e-07,
            "expert.15.out": 3.7151909282329143e-07,
            "expert.16.q": 2.6063187164027113e-08,
            "expert.16.kv": 7.362431801993807e-07,
            "expert.16.out": 1.1096140184463366e-07,
            "expert.17.q": 5.929122970371736e-09,
            "expert.17.kv": 1.282819539483171e-07,
            "expert.17.out": 3.817763882807412e-08
          },
          "diagnostics": {
            "scenes": {
              "bread_global": {
                "full_mae": 0.010526916943490505,
                "isolated": {
                  "llm.0.kv": 0.002796744927763939,
                  "llm.1.kv": 0.00390956224873662,
                  "llm.6.kv": 0.0019454050343483686,
                  "llm.4.kv": 0.0027842065319418907,
                  "vision.12.attn.value": 0.0012648273259401321,
                  "vision.20.attn.value": 0.0009946264326572418,
                  "llm.0.out": 0.0021273193415254354,
                  "vision.17.attn.value": 0.0009719119407236576,
                  "llm.12.kv": 0.0012557803420349956,
                  "llm.5.kv": 0.0016076614847406745,
                  "llm.11.out": 0.0005675333086401224,
                  "llm.6.out": 0.0010491503635421395,
                  "llm.8.kv": 0.001534883282147348,
                  "expert.13.kv": 0.0008555795066058636,
                  "vision.20.attn.out": 0.001086495234631002,
                  "vision.22.attn.out": 0.0005752541474066675,
                  "vision.13.attn.out": 0.0009738232474774122,
                  "vision.25.attn.key": 0.0010849738027900457,
                  "vision.0.attn.value": 0.0007512671290896833,
                  "vision.16.attn.query": 0.0006099618622101843,
                  "vision.14.attn.value": 0.0008289016550406814,
                  "vision.19.attn.out": 0.0013224172871559858,
                  "vision.9.attn.out": 0.0008080755360424519,
                  "expert.16.kv": 0.0006114797433838248
                },
                "restore_gain": {
                  "llm.0.kv": 0.0009160349145531654,
                  "llm.1.kv": 0.0012151040136814117,
                  "llm.6.kv": 0.0005502449348568916,
                  "llm.4.kv": 0.000841459259390831,
                  "vision.12.attn.value": 0.0008098641410470009,
                  "vision.20.attn.value": 0.00025467388331890106,
                  "llm.0.out": -0.001135028898715973,
                  "vision.17.attn.value": 0.0004214281216263771,
                  "llm.12.kv": -0.0002482077106833458,
                  "llm.5.kv": -0.00018246937543153763,
                  "llm.11.out": -0.00011329073458909988,
                  "llm.6.out": 0.00026291608810424805,
                  "llm.8.kv": 0.00011103600263595581,
                  "expert.13.kv": 0.00015981029719114304,
                  "vision.20.attn.out": 0.0001904107630252838,
                  "vision.22.attn.out": 0.00022992491722106934,
                  "vision.13.attn.out": 0.00023368466645479202,
                  "vision.25.attn.key": -6.640329957008362e-07,
                  "vision.0.attn.value": 7.479637861251831e-05,
                  "vision.16.attn.query": -0.00028762128204107285,
                  "vision.14.attn.value": -0.00020513776689767838,
                  "vision.19.attn.out": -0.0004972284659743309,
                  "vision.9.attn.out": -0.00043508782982826233,
                  "expert.16.kv": 0.00024287495762109756
                },
                "interactions": {
                  "llm.1.kv": {
                    "llm.1.kv": 0.0,
                    "llm.0.kv": -0.0013460880145430565,
                    "llm.4.kv": -0.0010013412684202194,
                    "vision.12.attn.value": -0.0005354997701942921,
                    "vision.17.attn.value": -0.0005981959402561188,
                    "vision.22.attn.out": -0.00040190614527091384,
                    "vision.0.attn.value": -0.0009438488050363958,
                    "llm.6.out": -0.0007089610444381833
                  },
                  "llm.0.kv": {
                    "llm.1.kv": -0.0013460880145430565,
                    "llm.0.kv": 0.0,
                    "llm.4.kv": -0.0020917668007314205,
                    "vision.12.attn.value": -0.0009078816510736942,
                    "vision.17.attn.value": -0.0008249857928603888,
                    "vision.22.attn.out": -0.000578434148337692,
                    "vision.0.attn.value": -0.00045441550901159644,
                    "llm.6.out": -0.0008291486883535981
                  },
                  "llm.4.kv": {
                    "llm.1.kv": -0.0010013412684202194,
                    "llm.0.kv": -0.0020917668007314205,
                    "llm.4.kv": 0.0,
                    "vision.12.attn.value": -0.0010030297562479973,
                    "vision.17.attn.value": -0.0006321787368506193,
                    "vision.22.attn.out": -0.00041630998020991683,
                    "vision.0.attn.value": -0.0009931816603057086,
                    "llm.6.out": -0.00038965989369899035
                  },
                  "vision.12.attn.value": {
                    "llm.1.kv": -0.0005354997701942921,
                    "llm.0.kv": -0.0009078816510736942,
                    "llm.4.kv": -0.0010030297562479973,
                    "vision.12.attn.value": 0.0,
                    "vision.17.attn.value": -0.0005135835381224751,
                    "vision.22.attn.out": -0.00028306589229032397,
                    "vision.0.attn.value": -0.0005364935495890677,
                    "llm.6.out": -0.0005617656279355288
                  },
                  "vision.17.attn.value": {
                    "llm.1.kv": -0.0005981959402561188,
                    "llm.0.kv": -0.0008249857928603888,
                    "llm.4.kv": -0.0006321787368506193,
                    "vision.12.attn.value": -0.0005135835381224751,
                    "vision.17.attn.value": 0.0,
                    "vision.22.attn.out": -0.0004117284552194178,
                    "vision.0.attn.value": -0.00048305554082617164,
                    "llm.6.out": -0.0005383495008572936
                  },
                  "vision.22.attn.out": {
                    "llm.1.kv": -0.00040190614527091384,
                    "llm.0.kv": -0.000578434148337692,
                    "llm.4.kv": -0.00041630998020991683,
                    "vision.12.attn.value": -0.00028306589229032397,
                    "vision.17.attn.value": -0.0004117284552194178,
                    "vision.22.attn.out": 0.0,
                    "vision.0.attn.value": -0.00047716405242681503,
                    "llm.6.out": -0.00037190044531598687
                  },
                  "vision.0.attn.value": {
                    "llm.1.kv": -0.0009438488050363958,
                    "llm.0.kv": -0.00045441550901159644,
                    "llm.4.kv": -0.0009931816603057086,
                    "vision.12.attn.value": -0.0005364935495890677,
                    "vision.17.attn.value": -0.00048305554082617164,
                    "vision.22.attn.out": -0.00047716405242681503,
                    "vision.0.attn.value": 0.0,
                    "llm.6.out": -0.0006877275300212204
                  },
                  "llm.6.out": {
                    "llm.1.kv": -0.0007089610444381833,
                    "llm.0.kv": -0.0008291486883535981,
                    "llm.4.kv": -0.00038965989369899035,
                    "vision.12.attn.value": -0.0005617656279355288,
                    "vision.17.attn.value": -0.0005383495008572936,
                    "vision.22.attn.out": -0.00037190044531598687,
                    "vision.0.attn.value": -0.0006877275300212204,
                    "llm.6.out": 0.0
                  }
                },
                "non_monotonic": [
                  [
                    "llm.1.kv",
                    "vision.0.attn.value"
                  ],
                  [
                    "llm.0.kv",
                    "vision.22.attn.out"
                  ],
                  [
                    "llm.4.kv",
                    "vision.0.attn.value"
                  ]
                ]
              },
              "bread_wrist": {
                "full_mae": 0.008629396557807922,
                "isolated": {
                  "llm.0.kv": 0.0028596778865903616,
                  "llm.1.kv": 0.004403309430927038,
                  "llm.6.kv": 0.0026643916498869658,
                  "llm.4.kv": 0.002344668610021472,
                  "vision.12.attn.value": 0.0007477115141227841,
                  "vision.20.attn.value": 0.0009896742412820458,
                  "llm.0.out": 0.003982172813266516,
                  "vision.17.attn.value": 0.0007729962235316634,
                  "llm.12.kv": 0.000802870374172926,
                  "llm.5.kv": 0.001517310505732894,
                  "llm.11.out": 0.0005507423775270581,
                  "llm.6.out": 0.0013243480352684855,
                  "llm.8.kv": 0.0013394346460700035,
                  "expert.13.kv": 0.0005764800007455051,
                  "vision.20.attn.out": 0.0006189239211380482,
                  "vision.22.attn.out": 0.0005988766206428409,
                  "vision.13.attn.out": 0.0008212815737351775,
                  "vision.25.attn.key": 0.0008554725791327655,
                  "vision.0.attn.value": 0.0009962145704776049,
                  "vision.16.attn.query": 0.0006207939004525542,
                  "vision.14.attn.value": 0.0010697144316509366,
                  "vision.19.attn.out": 0.0007899824413470924,
                  "vision.9.attn.out": 0.0005572260124608874,
                  "expert.16.kv": 0.0006620757048949599
                },
                "restore_gain": {
                  "llm.0.kv": 0.0005069524049758911,
                  "llm.1.kv": 0.0014498261734843254,
                  "llm.6.kv": -0.00013392604887485504,
                  "llm.4.kv": 0.0003800671547651291,
                  "vision.12.attn.value": 0.00015991367399692535,
                  "vision.20.attn.value": 0.00011765584349632263,
                  "llm.0.out": -0.0001964084804058075,
                  "vision.17.attn.value": 0.0003340821713209152,
                  "llm.12.kv": -0.0003845440223813057,
                  "llm.5.kv": 6.042420864105225e-06,
                  "llm.11.out": -0.00019640754908323288,
                  "llm.6.out": 0.00011349283158779144,
                  "llm.8.kv": 0.00013871397823095322,
                  "expert.13.kv": 3.57041135430336e-05,
                  "vision.20.attn.out": 4.198215901851654e-05,
                  "vision.22.attn.out": 0.00018057972192764282,
                  "vision.13.attn.out": -5.9260986745357513e-05,
                  "vision.25.attn.key": -0.00010517798364162445,
                  "vision.0.attn.value": 0.0002693198621273041,
                  "vision.16.attn.query": -9.818654507398605e-05,
                  "vision.14.attn.value": -0.00018898770213127136,
                  "vision.19.attn.out": 6.0888007283210754e-05,
                  "vision.9.attn.out": -6.700120866298676e-05,
                  "expert.16.kv": 9.467639029026031e-05
                },
                "interactions": {
                  "llm.1.kv": {
                    "llm.1.kv": 0.0,
                    "llm.0.kv": -0.000319530488923192,
                    "llm.4.kv": -0.001247066305950284,
                    "vision.12.attn.value": -0.0006867261836305261,
                    "vision.17.attn.value": -0.0006816451204940677,
                    "vision.22.attn.out": -0.0006660347571596503,
                    "vision.0.attn.value": -0.0007634859066456556,
                    "llm.6.out": -0.0015920497244223952
                  },
                  "llm.0.kv": {
                    "llm.1.kv": -0.000319530488923192,
                    "llm.0.kv": 0.0,
                    "llm.4.kv": -0.0012182663194835186,
                    "vision.12.attn.value": -0.000630113179795444,
                    "vision.17.attn.value": -0.000563437701202929,
                    "vision.22.attn.out": -0.0004938283236697316,
                    "vision.0.attn.value": -0.0009717009961605072,
                    "llm.6.out": -0.0006022063316777349
                  },
                  "llm.4.kv": {
                    "llm.1.kv": -0.001247066305950284,
                    "llm.0.kv": -0.0012182663194835186,
                    "llm.4.kv": 0.0,
                    "vision.12.attn.value": -0.0006646869005635381,
                    "vision.17.attn.value": -0.0007912650471553206,
                    "vision.22.attn.out": -0.0006086054490879178,
                    "vision.0.attn.value": -0.0005329088307917118,
                    "llm.6.out": -0.0011850135633721948
                  },
                  "vision.12.attn.value": {
                    "llm.1.kv": -0.0006867261836305261,
                    "llm.0.kv": -0.000630113179795444,
                    "llm.4.kv": -0.0006646869005635381,
                    "vision.12.attn.value": 0.0,
                    "vision.17.attn.value": -0.0002972265938296914,
                    "vision.22.attn.out": -0.0003968275268562138,
                    "vision.0.attn.value": -0.0005220301682129502,
                    "llm.6.out": -0.0006467227358371019
                  },
                  "vision.17.attn.value": {
                    "llm.1.kv": -0.0006816451204940677,
                    "llm.0.kv": -0.000563437701202929,
                    "llm.4.kv": -0.0007912650471553206,
                    "vision.12.attn.value": -0.0002972265938296914,
                    "vision.17.attn.value": 0.0,
                    "vision.22.attn.out": -0.000321717350743711,
                    "vision.0.attn.value": -0.0006013881647959352,
                    "llm.6.out": -0.0005289398832246661
                  },
                  "vision.22.attn.out": {
                    "llm.1.kv": -0.0006660347571596503,
                    "llm.0.kv": -0.0004938283236697316,
                    "llm.4.kv": -0.0006086054490879178,
                    "vision.12.attn.value": -0.0003968275268562138,
                    "vision.17.attn.value": -0.000321717350743711,
                    "vision.22.attn.out": 0.0,
                    "vision.0.attn.value": -0.0005577978445217013,
                    "llm.6.out": -0.0002927699824795127
                  },
                  "vision.0.attn.value": {
                    "llm.1.kv": -0.0007634859066456556,
                    "llm.0.kv": -0.0009717009961605072,
                    "llm.4.kv": -0.0005329088307917118,
                    "vision.12.attn.value": -0.0005220301682129502,
                    "vision.17.attn.value": -0.0006013881647959352,
                    "vision.22.attn.out": -0.0005577978445217013,
                    "vision.0.attn.value": 0.0,
                    "llm.6.out": -0.0007826607907190919
                  },
                  "llm.6.out": {
                    "llm.1.kv": -0.0015920497244223952,
                    "llm.0.kv": -0.0006022063316777349,
                    "llm.4.kv": -0.0011850135633721948,
                    "vision.12.attn.value": -0.0006467227358371019,
                    "vision.17.attn.value": -0.0005289398832246661,
                    "vision.22.attn.out": -0.0002927699824795127,
                    "vision.0.attn.value": -0.0007826607907190919,
                    "llm.6.out": 0.0
                  }
                },
                "non_monotonic": [
                  [
                    "llm.1.kv",
                    "vision.22.attn.out"
                  ],
                  [
                    "llm.1.kv",
                    "llm.6.out"
                  ],
                  [
                    "llm.4.kv",
                    "vision.17.attn.value"
                  ],
                  [
                    "llm.4.kv",
                    "vision.22.attn.out"
                  ]
                ]
              }
            },
            "ranks": {
              "llm.0.kv": {
                "isolated": 3,
                "restore": 2,
                "conflict": 1
              },
              "llm.1.kv": {
                "isolated": 1,
                "restore": 1,
                "conflict": 0
              },
              "llm.6.kv": {
                "isolated": 5,
                "restore": 10,
                "conflict": 5
              },
              "llm.4.kv": {
                "isolated": 4,
                "restore": 3,
                "conflict": 1
              },
              "vision.12.attn.value": {
                "isolated": 12,
                "restore": 4,
                "conflict": 8
              },
              "vision.20.attn.value": {
                "isolated": 11,
                "restore": 9,
                "conflict": 2
              },
              "llm.0.out": {
                "isolated": 2,
                "restore": 24,
                "conflict": 22
              },
              "vision.17.attn.value": {
                "isolated": 17,
                "restore": 5,
                "conflict": 12
              },
              "llm.12.kv": {
                "isolated": 10,
                "restore": 23,
                "conflict": 13
              },
              "llm.5.kv": {
                "isolated": 6,
                "restore": 17,
                "conflict": 11
              },
              "llm.11.out": {
                "isolated": 24,
                "restore": 18,
                "conflict": 6
              },
              "llm.6.out": {
                "isolated": 8,
                "restore": 8,
                "conflict": 0
              },
              "llm.8.kv": {
                "isolated": 7,
                "restore": 12,
                "conflict": 5
              },
              "expert.13.kv": {
                "isolated": 19,
                "restore": 14,
                "conflict": 5
              },
              "vision.20.attn.out": {
                "isolated": 18,
                "restore": 13,
                "conflict": 5
              },
              "vision.22.attn.out": {
                "isolated": 23,
                "restore": 6,
                "conflict": 17
              },
              "vision.13.attn.out": {
                "isolated": 15,
                "restore": 15,
                "conflict": 0
              },
              "vision.25.attn.key": {
                "isolated": 14,
                "restore": 16,
                "conflict": 2
              },
              "vision.0.attn.value": {
                "isolated": 16,
                "restore": 7,
                "conflict": 9
              },
              "vision.16.attn.query": {
                "isolated": 22,
                "restore": 19,
                "conflict": 3
              },
              "vision.14.attn.value": {
                "isolated": 13,
                "restore": 21,
                "conflict": 8
              },
              "vision.19.attn.out": {
                "isolated": 9,
                "restore": 20,
                "conflict": 11
              },
              "vision.9.attn.out": {
                "isolated": 20,
                "restore": 22,
                "conflict": 2
              },
              "expert.16.kv": {
                "isolated": 21,
                "restore": 11,
                "conflict": 10
              }
            },
            "top_k": [
              "llm.1.kv",
              "llm.0.kv",
              "llm.4.kv",
              "vision.12.attn.value",
              "vision.17.attn.value",
              "vision.22.attn.out",
              "vision.0.attn.value",
              "llm.6.out"
            ]
          },
          "keep_bf16": [
            "llm.1.kv",
            "llm.4.kv",
            "llm.0.kv",
            "vision.17.attn.value",
            "vision.0.attn.value",
            "vision.12.attn.value",
            "vision.22.attn.out",
            "llm.6.out",
            "expert.16.kv",
            "vision.20.attn.value",
            "llm.8.kv",
            "expert.13.kv",
            "vision.20.attn.out"
          ],
          "kept_params": 17399808,
          "budget_params": 19906560,
          "normalized_gain": {
            "llm.0.kv": 0.05874714431998121,
            "llm.1.kv": 0.11542828923266005,
            "llm.6.kv": -0.015519746714349112,
            "llm.4.kv": 0.04404330618242852,
            "vision.12.attn.value": 0.01853126958828131,
            "vision.20.attn.value": 0.013634307185693886,
            "llm.0.out": -0.10782158772686404,
            "vision.17.attn.value": 0.03871443027133061,
            "llm.12.kv": -0.044562098844949743,
            "llm.5.kv": -0.01733360075044295,
            "llm.11.out": -0.02276028778692785,
            "llm.6.out": 0.013151885051000761,
            "llm.8.kv": 0.010547817868423173,
            "expert.13.kv": 0.0041374982947942444,
            "vision.20.attn.out": 0.004865016775771055,
            "vision.22.attn.out": 0.0209261123553597,
            "vision.13.attn.out": -0.006867338445784818,
            "vision.25.attn.key": -0.012188335874593557,
            "vision.0.attn.value": 0.007105250189968479,
            "vision.16.attn.query": -0.027322461418195977,
            "vision.14.attn.value": -0.02190045397325892,
            "vision.19.attn.out": -0.047234006750837,
            "vision.9.attn.out": -0.04133098343644728,
            "expert.16.kv": 0.010971380171953812
          },
          "keep_without_interactions": [
            "llm.1.kv",
            "llm.0.kv",
            "llm.4.kv",
            "vision.17.attn.value",
            "expert.16.kv",
            "vision.22.attn.out",
            "vision.12.attn.value",
            "vision.20.attn.value",
            "llm.8.kv",
            "expert.13.kv",
            "vision.0.attn.value",
            "vision.20.attn.out",
            "llm.6.out"
          ],
          "singles": [
            {
              "layers": [
                "vision.0.attn.query"
              ],
              "params": 1327104,
              "gain": 0.021940749138593674
            },
            {
              "layers": [
                "vision.0.attn.key"
              ],
              "params": 1327104,
              "gain": 0.0492171049118042
            },
            {
              "layers": [
                "vision.0.attn.value"
              ],
              "params": 1327104,
              "gain": 0.09340529143810272
            },
            {
              "layers": [
                "vision.0.attn.out"
              ],
              "params": 1327104,
              "gain": 0.040828920900821686
            },
            {
              "layers": [
                "vision.1.attn.query"
              ],
              "params": 1327104,
              "gain": 0.023650413379073143
            },
            {
              "layers": [
                "vision.1.attn.key"
              ],
              "params": 1327104,
              "gain": 0.02776358276605606
            },
            {
              "layers": [
                "vision.1.attn.value"
              ],
              "params": 1327104,
              "gain": 0.05244951695203781
            },
            {
              "layers": [
                "vision.1.attn.out"
              ],
              "params": 1327104,
              "gain": 0.0534992590546608
            },
            {
              "layers": [
                "vision.2.attn.query"
              ],
              "params": 1327104,
              "gain": 0.024350084364414215
            },
            {
              "layers": [
                "vision.2.attn.key"
              ],
              "params": 1327104,
              "gain": 0.025678321719169617
            },
            {
              "layers": [
                "vision.2.attn.value"
              ],
              "params": 1327104,
              "gain": 0.0666433721780777
            },
            {
              "layers": [
                "vision.2.attn.out"
              ],
              "params": 1327104,
              "gain": 0.05640951544046402
            },
            {
              "layers": [
                "vision.3.attn.query"
              ],
              "params": 1327104,
              "gain": 0.023809067904949188
            },
            {
              "layers": [
                "vision.3.attn.key"
              ],
              "params": 1327104,
              "gain": 0.02608814835548401
            },
            {
              "layers": [
                "vision.3.attn.value"
              ],
              "params": 1327104,
              "gain": 0.07984030246734619
            },
            {
              "layers": [
                "vision.3.attn.out"
              ],
              "params": 1327104,
              "gain": 0.053557876497507095
            },
            {
              "layers": [
                "vision.4.attn.query"
              ],
              "params": 1327104,
              "gain": 0.024816762655973434
            },
            {
              "layers": [
                "vision.4.attn.key"
              ],
              "params": 1327104,
              "gain": 0.03415609896183014
            },
            {
              "layers": [
                "vision.4.attn.value"
              ],
              "params": 1327104,
              "gain": 0.06438864767551422
            },
            {
              "layers": [
                "vision.4.attn.out"
              ],
              "params": 1327104,
              "gain": 0.04417101666331291
            },
            {
              "layers": [
                "vision.5.attn.query"
              ],
              "params": 1327104,
              "gain": 0.028976989910006523
            },
            {
              "layers": [
                "vision.5.attn.key"
              ],
              "params": 1327104,
              "gain": 0.03254201263189316
            },
            {
              "layers": [
                "vision.5.attn.value"
              ],
              "params": 1327104,
              "gain": 0.06431026756763458
            },
            {
              "layers": [
                "vision.5.attn.out"
              ],
              "params": 1327104,
              "gain": 0.05994606018066406
            },
            {
              "layers": [
                "vision.6.attn.query"
              ],
              "params": 1327104,
              "gain": 0.041711315512657166
            },
            {
              "layers": [
                "vision.6.attn.key"
              ],
              "params": 1327104,
              "gain": 0.04045812040567398
            },
            {
              "layers": [
                "vision.6.attn.value"
              ],
              "params": 1327104,
              "gain": 0.06324832141399384
            },
            {
              "layers": [
                "vision.6.attn.out"
              ],
              "params": 1327104,
              "gain": 0.06789558380842209
            },
            {
              "layers": [
                "vision.7.attn.query"
              ],
              "params": 1327104,
              "gain": 0.034349214285612106
            },
            {
              "layers": [
                "vision.7.attn.key"
              ],
              "params": 1327104,
              "gain": 0.05367252975702286
            },
            {
              "layers": [
                "vision.7.attn.value"
              ],
              "params": 1327104,
              "gain": 0.09519564360380173
            },
            {
              "layers": [
                "vision.7.attn.out"
              ],
              "params": 1327104,
              "gain": 0.05411841720342636
            },
            {
              "layers": [
                "vision.8.attn.query"
              ],
              "params": 1327104,
              "gain": 0.0398540124297142
            },
            {
              "layers": [
                "vision.8.attn.key"
              ],
              "params": 1327104,
              "gain": 0.04824844002723694
            },
            {
              "layers": [
                "vision.8.attn.value"
              ],
              "params": 1327104,
              "gain": 0.1025308147072792
            },
            {
              "layers": [
                "vision.8.attn.out"
              ],
              "params": 1327104,
              "gain": 0.06546606123447418
            },
            {
              "layers": [
                "vision.9.attn.query"
              ],
              "params": 1327104,
              "gain": 0.042483970522880554
            },
            {
              "layers": [
                "vision.9.attn.key"
              ],
              "params": 1327104,
              "gain": 0.054726846516132355
            },
            {
              "layers": [
                "vision.9.attn.value"
              ],
              "params": 1327104,
              "gain": 0.08718708157539368
            },
            {
              "layers": [
                "vision.9.attn.out"
              ],
              "params": 1327104,
              "gain": 0.07066789269447327
            },
            {
              "layers": [
                "vision.10.attn.query"
              ],
              "params": 1327104,
              "gain": 0.04810430109500885
            },
            {
              "layers": [
                "vision.10.attn.key"
              ],
              "params": 1327104,
              "gain": 0.05955115333199501
            },
            {
              "layers": [
                "vision.10.attn.value"
              ],
              "params": 1327104,
              "gain": 0.09991079568862915
            },
            {
              "layers": [
                "vision.10.attn.out"
              ],
              "params": 1327104,
              "gain": 0.08155142515897751
            },
            {
              "layers": [
                "vision.11.attn.query"
              ],
              "params": 1327104,
              "gain": 0.05611070245504379
            },
            {
              "layers": [
                "vision.11.attn.key"
              ],
              "params": 1327104,
              "gain": 0.0557682029902935
            },
            {
              "layers": [
                "vision.11.attn.value"
              ],
              "params": 1327104,
              "gain": 0.0820767879486084
            },
            {
              "layers": [
                "vision.11.attn.out"
              ],
              "params": 1327104,
              "gain": 0.06979325413703918
            },
            {
              "layers": [
                "vision.12.attn.query"
              ],
              "params": 1327104,
              "gain": 0.055774323642253876
            },
            {
              "layers": [
                "vision.12.attn.key"
              ],
              "params": 1327104,
              "gain": 0.06259745359420776
            },
            {
              "layers": [
                "vision.12.attn.value"
              ],
              "params": 1327104,
              "gain": 0.1033993810415268
            },
            {
              "layers": [
                "vision.12.attn.out"
              ],
              "params": 1327104,
              "gain": 0.08743298798799515
            },
            {
              "layers": [
                "vision.13.attn.query"
              ],
              "params": 1327104,
              "gain": 0.07048860192298889
            },
            {
              "layers": [
                "vision.13.attn.key"
              ],
              "params": 1327104,
              "gain": 0.07269305735826492
            },
            {
              "layers": [
                "vision.13.attn.value"
              ],
              "params": 1327104,
              "gain": 0.098495714366436
            },
            {
              "layers": [
                "vision.13.attn.out"
              ],
              "params": 1327104,
              "gain": 0.09384023398160934
            },
            {
              "layers": [
                "vision.14.attn.query"
              ],
              "params": 1327104,
              "gain": 0.04903890937566757
            },
            {
              "layers": [
                "vision.14.attn.key"
              ],
              "params": 1327104,
              "gain": 0.06204557791352272
            },
            {
              "layers": [
                "vision.14.attn.value"
              ],
              "params": 1327104,
              "gain": 0.10135141760110855
            },
            {
              "layers": [
                "vision.14.attn.out"
              ],
              "params": 1327104,
              "gain": 0.08675592392683029
            },
            {
              "layers": [
                "vision.15.attn.query"
              ],
              "params": 1327104,
              "gain": 0.05949707329273224
            },
            {
              "layers": [
                "vision.15.attn.key"
              ],
              "params": 1327104,
              "gain": 0.05337351933121681
            },
            {
              "layers": [
                "vision.15.attn.value"
              ],
              "params": 1327104,
              "gain": 0.07333582639694214
            },
            {
              "layers": [
                "vision.15.attn.out"
              ],
              "params": 1327104,
              "gain": 0.09833528846502304
            },
            {
              "layers": [
                "vision.16.attn.query"
              ],
              "params": 1327104,
              "gain": 0.06494124978780746
            },
            {
              "layers": [
                "vision.16.attn.key"
              ],
              "params": 1327104,
              "gain": 0.06553874909877777
            },
            {
              "layers": [
                "vision.16.attn.value"
              ],
              "params": 1327104,
              "gain": 0.09361051023006439
            },
            {
              "layers": [
                "vision.16.attn.out"
              ],
              "params": 1327104,
              "gain": 0.07022448629140854
            },
            {
              "layers": [
                "vision.17.attn.query"
              ],
              "params": 1327104,
              "gain": 0.05906675383448601
            },
            {
              "layers": [
                "vision.17.attn.key"
              ],
              "params": 1327104,
              "gain": 0.0537157878279686
            },
            {
              "layers": [
                "vision.17.attn.value"
              ],
              "params": 1327104,
              "gain": 0.09095172584056854
            },
            {
              "layers": [
                "vision.17.attn.out"
              ],
              "params": 1327104,
              "gain": 0.09701156616210938
            },
            {
              "layers": [
                "vision.18.attn.query"
              ],
              "params": 1327104,
              "gain": 0.06572113931179047
            },
            {
              "layers": [
                "vision.18.attn.key"
              ],
              "params": 1327104,
              "gain": 0.05262255668640137
            },
            {
              "layers": [
                "vision.18.attn.value"
              ],
              "params": 1327104,
              "gain": 0.07697434723377228
            },
            {
              "layers": [
                "vision.18.attn.out"
              ],
              "params": 1327104,
              "gain": 0.08194281905889511
            },
            {
              "layers": [
                "vision.19.attn.query"
              ],
              "params": 1327104,
              "gain": 0.05199243873357773
            },
            {
              "layers": [
                "vision.19.attn.key"
              ],
              "params": 1327104,
              "gain": 0.08792358636856079
            },
            {
              "layers": [
                "vision.19.attn.value"
              ],
              "params": 1327104,
              "gain": 0.08362363278865814
            },
            {
              "layers": [
                "vision.19.attn.out"
              ],
              "params": 1327104,
              "gain": 0.10858398675918579
            },
            {
              "layers": [
                "vision.20.attn.query"
              ],
              "params": 1327104,
              "gain": 0.06394382566213608
            },
            {
              "layers": [
                "vision.20.attn.key"
              ],
              "params": 1327104,
              "gain": 0.08614296466112137
            },
            {
              "layers": [
                "vision.20.attn.value"
              ],
              "params": 1327104,
              "gain": 0.10458524525165558
            },
            {
              "layers": [
                "vision.20.attn.out"
              ],
              "params": 1327104,
              "gain": 0.08746694028377533
            },
            {
              "layers": [
                "vision.21.attn.query"
              ],
              "params": 1327104,
              "gain": 0.05485379323363304
            },
            {
              "layers": [
                "vision.21.attn.key"
              ],
              "params": 1327104,
              "gain": 0.06803792715072632
            },
            {
              "layers": [
                "vision.21.attn.value"
              ],
              "params": 1327104,
              "gain": 0.09952573478221893
            },
            {
              "layers": [
                "vision.21.attn.out"
              ],
              "params": 1327104,
              "gain": 0.08486020565032959
            },
            {
              "layers": [
                "vision.22.attn.query"
              ],
              "params": 1327104,
              "gain": 0.07717294991016388
            },
            {
              "layers": [
                "vision.22.attn.key"
              ],
              "params": 1327104,
              "gain": 0.08046187460422516
            },
            {
              "layers": [
                "vision.22.attn.value"
              ],
              "params": 1327104,
              "gain": 0.07657529413700104
            },
            {
              "layers": [
                "vision.22.attn.out"
              ],
              "params": 1327104,
              "gain": 0.06202280893921852
            },
            {
              "layers": [
                "vision.23.attn.query"
              ],
              "params": 1327104,
              "gain": 0.05859161913394928
            },
            {
              "layers": [
                "vision.23.attn.key"
              ],
              "params": 1327104,
              "gain": 0.08547884225845337
            },
            {
              "layers": [
                "vision.23.attn.value"
              ],
              "params": 1327104,
              "gain": 0.09123191982507706
            },
            {
              "layers": [
                "vision.23.attn.out"
              ],
              "params": 1327104,
              "gain": 0.07891577482223511
            },
            {
              "layers": [
                "vision.24.attn.query"
              ],
              "params": 1327104,
              "gain": 0.07151499390602112
            },
            {
              "layers": [
                "vision.24.attn.key"
              ],
              "params": 1327104,
              "gain": 0.09163758158683777
            },
            {
              "layers": [
                "vision.24.attn.value"
              ],
              "params": 1327104,
              "gain": 0.11004496365785599
            },
            {
              "layers": [
                "vision.24.attn.out"
              ],
              "params": 1327104,
              "gain": 0.06006991118192673
            },
            {
              "layers": [
                "vision.25.attn.query"
              ],
              "params": 1327104,
              "gain": 0.08329383283853531
            },
            {
              "layers": [
                "vision.25.attn.key"
              ],
              "params": 1327104,
              "gain": 0.10110065340995789
            },
            {
              "layers": [
                "vision.25.attn.value"
              ],
              "params": 1327104,
              "gain": 0.09842952340841293
            },
            {
              "layers": [
                "vision.25.attn.out"
              ],
              "params": 1327104,
              "gain": 0.06194652244448662
            },
            {
              "layers": [
                "vision.26.attn.query"
              ],
              "params": 1327104,
              "gain": 0.0760393962264061
            },
            {
              "layers": [
                "vision.26.attn.key"
              ],
              "params": 1327104,
              "gain": 0.08857157826423645
            },
            {
              "layers": [
                "vision.26.attn.value"
              ],
              "params": 1327104,
              "gain": 0.07897243648767471
            },
            {
              "layers": [
                "vision.26.attn.out"
              ],
              "params": 1327104,
              "gain": 0.05001859366893768
            },
            {
              "layers": [
                "llm.0.q"
              ],
              "params": 4194304,
              "gain": 0.06884988397359848
            },
            {
              "layers": [
                "llm.0.kv"
              ],
              "params": 1048576,
              "gain": 0.29853177070617676
            },
            {
              "layers": [
                "llm.0.out"
              ],
              "params": 4194304,
              "gain": 0.33177489042282104
            },
            {
              "layers": [
                "llm.1.q"
              ],
              "params": 4194304,
              "gain": 0.0387415885925293
            },
            {
              "layers": [
                "llm.1.kv"
              ],
              "params": 1048576,
              "gain": 0.4408278465270996
            },
            {
              "layers": [
                "llm.1.out"
              ],
              "params": 4194304,
              "gain": 0.1793915331363678
            },
            {
              "layers": [
                "llm.2.q"
              ],
              "params": 4194304,
              "gain": 0.04601377993822098
            },
            {
              "layers": [
                "llm.2.kv"
              ],
              "params": 1048576,
              "gain": 0.21669209003448486
            },
            {
              "layers": [
                "llm.2.out"
              ],
              "params": 4194304,
              "gain": 0.12305700033903122
            },
            {
              "layers": [
                "llm.3.q"
              ],
              "params": 4194304,
              "gain": 0.04603692144155502
            },
            {
              "layers": [
                "llm.3.kv"
              ],
              "params": 1048576,
              "gain": 0.1825743466615677
            },
            {
              "layers": [
                "llm.3.out"
              ],
              "params": 4194304,
              "gain": 0.11858474463224411
            },
            {
              "layers": [
                "llm.4.q"
              ],
              "params": 4194304,
              "gain": 0.0529746487736702
            },
            {
              "layers": [
                "llm.4.kv"
              ],
              "params": 1048576,
              "gain": 0.26809585094451904
            },
            {
              "layers": [
                "llm.4.out"
              ],
              "params": 4194304,
              "gain": 0.13977713882923126
            },
            {
              "layers": [
                "llm.5.q"
              ],
              "params": 4194304,
              "gain": 0.031585756689310074
            },
            {
              "layers": [
                "llm.5.kv"
              ],
              "params": 1048576,
              "gain": 0.16427478194236755
            },
            {
              "layers": [
                "llm.5.out"
              ],
              "params": 4194304,
              "gain": 0.09077727794647217
            },
            {
              "layers": [
                "llm.6.q"
              ],
              "params": 4194304,
              "gain": 0.036664411425590515
            },
            {
              "layers": [
                "llm.6.kv"
              ],
              "params": 1048576,
              "gain": 0.24678024649620056
            },
            {
              "layers": [
                "llm.6.out"
              ],
              "params": 4194304,
              "gain": 0.12656648457050323
            },
            {
              "layers": [
                "llm.7.q"
              ],
              "params": 4194304,
              "gain": 0.033590685576200485
            },
            {
              "layers": [
                "llm.7.kv"
              ],
              "params": 1048576,
              "gain": 0.1386014223098755
            },
            {
              "layers": [
                "llm.7.out"
              ],
              "params": 4194304,
              "gain": 0.08758251368999481
            },
            {
              "layers": [
                "llm.8.q"
              ],
              "params": 4194304,
              "gain": 0.03029782883822918
            },
            {
              "layers": [
                "llm.8.kv"
              ],
              "params": 1048576,
              "gain": 0.15051162242889404
            },
            {
              "layers": [
                "llm.8.out"
              ],
              "params": 4194304,
              "gain": 0.10269520431756973
            },
            {
              "layers": [
                "llm.9.q"
              ],
              "params": 4194304,
              "gain": 0.036522116512060165
            },
            {
              "layers": [
                "llm.9.kv"
              ],
              "params": 1048576,
              "gain": 0.21388697624206543
            },
            {
              "layers": [
                "llm.9.out"
              ],
              "params": 4194304,
              "gain": 0.08640766143798828
            },
            {
              "layers": [
                "llm.10.q"
              ],
              "params": 4194304,
              "gain": 0.03290126100182533
            },
            {
              "layers": [
                "llm.10.kv"
              ],
              "params": 1048576,
              "gain": 0.16481979191303253
            },
            {
              "layers": [
                "llm.10.out"
              ],
              "params": 4194304,
              "gain": 0.08791331946849823
            },
            {
              "layers": [
                "llm.11.q"
              ],
              "params": 4194304,
              "gain": 0.026101503521203995
            },
            {
              "layers": [
                "llm.11.kv"
              ],
              "params": 1048576,
              "gain": 0.140988290309906
            },
            {
              "layers": [
                "llm.11.out"
              ],
              "params": 4194304,
              "gain": 0.05886711925268173
            },
            {
              "layers": [
                "llm.12.q"
              ],
              "params": 4194304,
              "gain": 0.03132755309343338
            },
            {
              "layers": [
                "llm.12.kv"
              ],
              "params": 1048576,
              "gain": 0.10616565495729446
            },
            {
              "layers": [
                "llm.12.out"
              ],
              "params": 4194304,
              "gain": 0.06464467942714691
            },
            {
              "layers": [
                "llm.13.q"
              ],
              "params": 4194304,
              "gain": 0.022332314401865005
            },
            {
              "layers": [
                "llm.13.kv"
              ],
              "params": 1048576,
              "gain": 0.12496858090162277
            },
            {
              "layers": [
                "llm.13.out"
              ],
              "params": 4194304,
              "gain": 0.04438793659210205
            },
            {
              "layers": [
                "llm.14.q"
              ],
              "params": 4194304,
              "gain": 0.04060378670692444
            },
            {
              "layers": [
                "llm.14.kv"
              ],
              "params": 1048576,
              "gain": 0.11347892880439758
            },
            {
              "layers": [
                "llm.14.out"
              ],
              "params": 4194304,
              "gain": 0.06266941130161285
            },
            {
              "layers": [
                "llm.15.q"
              ],
              "params": 4194304,
              "gain": 0.015779267996549606
            },
            {
              "layers": [
                "llm.15.kv"
              ],
              "params": 1048576,
              "gain": 0.11218857765197754
            },
            {
              "layers": [
                "llm.15.out"
              ],
              "params": 4194304,
              "gain": 0.02700631320476532
            },
            {
              "layers": [
                "llm.16.q"
              ],
              "params": 4194304,
              "gain": 0.00796408113092184
            },
            {
              "layers": [
                "llm.16.kv"
              ],
              "params": 1048576,
              "gain": 0.07630431652069092
            },
            {
              "layers": [
                "llm.16.out"
              ],
              "params": 4194304,
              "gain": 0.01794036477804184
            },
            {
              "layers": [
                "llm.17.q"
              ],
              "params": 4194304,
              "gain": 0.0
            },
            {
              "layers": [
                "llm.17.kv"
              ],
              "params": 1048576,
              "gain": 0.12807296216487885
            },
            {
              "layers": [
                "llm.17.out"
              ],
              "params": 4194304,
              "gain": 0.0
            },
            {
              "layers": [
                "expert.0.q"
              ],
              "params": 2097152,
              "gain": 0.02077273279428482
            },
            {
              "layers": [
                "expert.0.kv"
              ],
              "params": 524288,
              "gain": 0.017155833542346954
            },
            {
              "layers": [
                "expert.0.out"
              ],
              "params": 2097152,
              "gain": 0.06528480350971222
            },
            {
              "layers": [
                "expert.1.q"
              ],
              "params": 2097152,
              "gain": 0.035664401948451996
            },
            {
              "layers": [
                "expert.1.kv"
              ],
              "params": 524288,
              "gain": 0.030075784772634506
            },
            {
              "layers": [
                "expert.1.out"
              ],
              "params": 2097152,
              "gain": 0.06929724663496017
            },
            {
              "layers": [
                "expert.2.q"
              ],
              "params": 2097152,
              "gain": 0.016400374472141266
            },
            {
              "layers": [
                "expert.2.kv"
              ],
              "params": 524288,
              "gain": 0.0198199562728405
            },
            {
              "layers": [
                "expert.2.out"
              ],
              "params": 2097152,
              "gain": 0.03752972185611725
            },
            {
              "layers": [
                "expert.3.q"
              ],
              "params": 2097152,
              "gain": 0.015188636258244514
            },
            {
              "layers": [
                "expert.3.kv"
              ],
              "params": 524288,
              "gain": 0.02063838019967079
            },
            {
              "layers": [
                "expert.3.out"
              ],
              "params": 2097152,
              "gain": 0.03222145140171051
            },
            {
              "layers": [
                "expert.4.q"
              ],
              "params": 2097152,
              "gain": 0.016903981566429138
            },
            {
              "layers": [
                "expert.4.kv"
              ],
              "params": 524288,
              "gain": 0.014573696069419384
            },
            {
              "layers": [
                "expert.4.out"
              ],
              "params": 2097152,
              "gain": 0.028208550065755844
            },
            {
              "layers": [
                "expert.5.q"
              ],
              "params": 2097152,
              "gain": 0.013480697758495808
            },
            {
              "layers": [
                "expert.5.kv"
              ],
              "params": 524288,
              "gain": 0.00952923484146595
            },
            {
              "layers": [
                "expert.5.out"
              ],
              "params": 2097152,
              "gain": 0.028014756739139557
            },
            {
              "layers": [
                "expert.6.q"
              ],
              "params": 2097152,
              "gain": 0.013765951618552208
            },
            {
              "layers": [
                "expert.6.kv"
              ],
              "params": 524288,
              "gain": 0.02635197713971138
            },
            {
              "layers": [
                "expert.6.out"
              ],
              "params": 2097152,
              "gain": 0.03365986794233322
            },
            {
              "layers": [
                "expert.7.q"
              ],
              "params": 2097152,
              "gain": 0.011085616424679756
            },
            {
              "layers": [
                "expert.7.kv"
              ],
              "params": 524288,
              "gain": 0.026361849159002304
            },
            {
              "layers": [
                "expert.7.out"
              ],
              "params": 2097152,
              "gain": 0.025996606796979904
            },
            {
              "layers": [
                "expert.8.q"
              ],
              "params": 2097152,
              "gain": 0.017621148377656937
            },
            {
              "layers": [
                "expert.8.kv"
              ],
              "params": 524288,
              "gain": 0.02086799405515194
            },
            {
              "layers": [
                "expert.8.out"
              ],
              "params": 2097152,
              "gain": 0.04343083128333092
            },
            {
              "layers": [
                "expert.9.q"
              ],
              "params": 2097152,
              "gain": 0.016136471182107925
            },
            {
              "layers": [
                "expert.9.kv"
              ],
              "params": 524288,
              "gain": 0.027390312403440475
            },
            {
              "layers": [
                "expert.9.out"
              ],
              "params": 2097152,
              "gain": 0.04028803110122681
            },
            {
              "layers": [
                "expert.10.q"
              ],
              "params": 2097152,
              "gain": 0.02333569899201393
            },
            {
              "layers": [
                "expert.10.kv"
              ],
              "params": 524288,
              "gain": 0.03316041827201843
            },
            {
              "layers": [
                "expert.10.out"
              ],
              "params": 2097152,
              "gain": 0.05456322059035301
            },
            {
              "layers": [
                "expert.11.q"
              ],
              "params": 2097152,
              "gain": 0.0291484072804451
            },
            {
              "layers": [
                "expert.11.kv"
              ],
              "params": 524288,
              "gain": 0.03713686391711235
            },
            {
              "layers": [
                "expert.11.out"
              ],
              "params": 2097152,
              "gain": 0.05762901157140732
            },
            {
              "layers": [
                "expert.12.q"
              ],
              "params": 2097152,
              "gain": 0.02488536573946476
            },
            {
              "layers": [
                "expert.12.kv"
              ],
              "params": 524288,
              "gain": 0.05035233870148659
            },
            {
              "layers": [
                "expert.12.out"
              ],
              "params": 2097152,
              "gain": 0.08429969847202301
            },
            {
              "layers": [
                "expert.13.q"
              ],
              "params": 2097152,
              "gain": 0.023278411477804184
            },
            {
              "layers": [
                "expert.13.kv"
              ],
              "params": 524288,
              "gain": 0.07403980940580368
            },
            {
              "layers": [
                "expert.13.out"
              ],
              "params": 2097152,
              "gain": 0.07950152456760406
            },
            {
              "layers": [
                "expert.14.q"
              ],
              "params": 2097152,
              "gain": 0.024639815092086792
            },
            {
              "layers": [
                "expert.14.kv"
              ],
              "params": 524288,
              "gain": 0.050814829766750336
            },
            {
              "layers": [
                "expert.14.out"
              ],
              "params": 2097152,
              "gain": 0.05947036296129227
            },
            {
              "layers": [
                "expert.15.q"
              ],
              "params": 2097152,
              "gain": 0.030094046145677567
            },
            {
              "layers": [
                "expert.15.kv"
              ],
              "params": 524288,
              "gain": 0.049916304647922516
            },
            {
              "layers": [
                "expert.15.out"
              ],
              "params": 2097152,
              "gain": 0.0740378201007843
            },
            {
              "layers": [
                "expert.16.q"
              ],
              "params": 2097152,
              "gain": 0.024946657940745354
            },
            {
              "layers": [
                "expert.16.kv"
              ],
              "params": 524288,
              "gain": 0.06740527600049973
            },
            {
              "layers": [
                "expert.16.out"
              ],
              "params": 2097152,
              "gain": 0.05201880633831024
            },
            {
              "layers": [
                "expert.17.q"
              ],
              "params": 2097152,
              "gain": 0.02406349405646324
            },
            {
              "layers": [
                "expert.17.kv"
              ],
              "params": 524288,
              "gain": 0.10781706124544144
            },
            {
              "layers": [
                "expert.17.out"
              ],
              "params": 2097152,
              "gain": 0.0838882178068161
            }
          ],
          "groups": [
            {
              "layers": [
                "vision.0.attn.query",
                "vision.0.attn.key",
                "vision.0.attn.value",
                "vision.0.attn.out"
              ],
              "params": 5308416,
              "gain": 0.04234127327799797
            },
            {
              "layers": [
                "vision.1.attn.query",
                "vision.1.attn.key",
                "vision.1.attn.value",
                "vision.1.attn.out"
              ],
              "params": 5308416,
              "gain": 0.008122371509671211
            },
            {
              "layers": [
                "vision.2.attn.query",
                "vision.2.attn.key",
                "vision.2.attn.value",
                "vision.2.attn.out"
              ],
              "params": 5308416,
              "gain": 0.0016948382835835218
            },
            {
              "layers": [
                "vision.3.attn.query",
                "vision.3.attn.key",
                "vision.3.attn.value",
                "vision.3.attn.out"
              ],
              "params": 5308416,
              "gain": 0.00555228628218174
            },
            {
              "layers": [
                "vision.4.attn.query",
                "vision.4.attn.key",
                "vision.4.attn.value",
                "vision.4.attn.out"
              ],
              "params": 5308416,
              "gain": 0.003203903790563345
            },
            {
              "layers": [
                "vision.5.attn.query",
                "vision.5.attn.key",
                "vision.5.attn.value",
                "vision.5.attn.out"
              ],
              "params": 5308416,
              "gain": -0.003126518800854683
            },
            {
              "layers": [
                "vision.6.attn.query",
                "vision.6.attn.key",
                "vision.6.attn.value",
                "vision.6.attn.out"
              ],
              "params": 5308416,
              "gain": 0.001398192485794425
            },
            {
              "layers": [
                "vision.7.attn.query",
                "vision.7.attn.key",
                "vision.7.attn.value",
                "vision.7.attn.out"
              ],
              "params": 5308416,
              "gain": -0.012306539341807365
            },
            {
              "layers": [
                "vision.8.attn.query",
                "vision.8.attn.key",
                "vision.8.attn.value",
                "vision.8.attn.out"
              ],
              "params": 5308416,
              "gain": -0.0042970748618245125
            },
            {
              "layers": [
                "vision.9.attn.query",
                "vision.9.attn.key",
                "vision.9.attn.value",
                "vision.9.attn.out"
              ],
              "params": 5308416,
              "gain": -0.032132137566804886
            },
            {
              "layers": [
                "vision.10.attn.query",
                "vision.10.attn.key",
                "vision.10.attn.value",
                "vision.10.attn.out"
              ],
              "params": 5308416,
              "gain": 0.009391339495778084
            },
            {
              "layers": [
                "vision.11.attn.query",
                "vision.11.attn.key",
                "vision.11.attn.value",
                "vision.11.attn.out"
              ],
              "params": 5308416,
              "gain": 0.01132198516279459
            },
            {
              "layers": [
                "vision.12.attn.query",
                "vision.12.attn.key",
                "vision.12.attn.value",
                "vision.12.attn.out"
              ],
              "params": 5308416,
              "gain": 0.03078204020857811
            },
            {
              "layers": [
                "vision.13.attn.query",
                "vision.13.attn.key",
                "vision.13.attn.value",
                "vision.13.attn.out"
              ],
              "params": 5308416,
              "gain": 0.0002551425714045763
            },
            {
              "layers": [
                "vision.14.attn.query",
                "vision.14.attn.key",
                "vision.14.attn.value",
                "vision.14.attn.out"
              ],
              "params": 5308416,
              "gain": 0.01617377996444702
            },
            {
              "layers": [
                "vision.15.attn.query",
                "vision.15.attn.key",
                "vision.15.attn.value",
                "vision.15.attn.out"
              ],
              "params": 5308416,
              "gain": -0.018620990216732025
            },
            {
              "layers": [
                "vision.16.attn.query",
                "vision.16.attn.key",
                "vision.16.attn.value",
                "vision.16.attn.out"
              ],
              "params": 5308416,
              "gain": -0.05349995195865631
            },
            {
              "layers": [
                "vision.17.attn.query",
                "vision.17.attn.key",
                "vision.17.attn.value",
                "vision.17.attn.out"
              ],
              "params": 5308416,
              "gain": 0.056168071925640106
            },
            {
              "layers": [
                "vision.18.attn.query",
                "vision.18.attn.key",
                "vision.18.attn.value",
                "vision.18.attn.out"
              ],
              "params": 5308416,
              "gain": 0.006611738353967667
            },
            {
              "layers": [
                "vision.19.attn.query",
                "vision.19.attn.key",
                "vision.19.attn.value",
                "vision.19.attn.out"
              ],
              "params": 5308416,
              "gain": -0.025579899549484253
            },
            {
              "layers": [
                "vision.20.attn.query",
                "vision.20.attn.key",
                "vision.20.attn.value",
                "vision.20.attn.out"
              ],
              "params": 5308416,
              "gain": 0.05893857777118683
            },
            {
              "layers": [
                "vision.21.attn.query",
                "vision.21.attn.key",
                "vision.21.attn.value",
                "vision.21.attn.out"
              ],
              "params": 5308416,
              "gain": -0.015420200303196907
            },
            {
              "layers": [
                "vision.22.attn.query",
                "vision.22.attn.key",
                "vision.22.attn.value",
                "vision.22.attn.out"
              ],
              "params": 5308416,
              "gain": -0.02555922046303749
            },
            {
              "layers": [
                "vision.23.attn.query",
                "vision.23.attn.key",
                "vision.23.attn.value",
                "vision.23.attn.out"
              ],
              "params": 5308416,
              "gain": 0.002188185229897499
            },
            {
              "layers": [
                "vision.24.attn.query",
                "vision.24.attn.key",
                "vision.24.attn.value",
                "vision.24.attn.out"
              ],
              "params": 5308416,
              "gain": -0.04569548740983009
            },
            {
              "layers": [
                "vision.25.attn.query",
                "vision.25.attn.key",
                "vision.25.attn.value",
                "vision.25.attn.out"
              ],
              "params": 5308416,
              "gain": -0.015540013089776039
            },
            {
              "layers": [
                "vision.26.attn.query",
                "vision.26.attn.key",
                "vision.26.attn.value",
                "vision.26.attn.out"
              ],
              "params": 5308416,
              "gain": 0.0020964015275239944
            },
            {
              "layers": [
                "llm.0.q",
                "llm.0.kv",
                "llm.0.out"
              ],
              "params": 9437184,
              "gain": 0.029901815578341484
            },
            {
              "layers": [
                "llm.1.q",
                "llm.1.kv",
                "llm.1.out"
              ],
              "params": 9437184,
              "gain": 0.14572782814502716
            },
            {
              "layers": [
                "llm.2.q",
                "llm.2.kv",
                "llm.2.out"
              ],
              "params": 9437184,
              "gain": -0.008219643495976925
            },
            {
              "layers": [
                "llm.3.q",
                "llm.3.kv",
                "llm.3.out"
              ],
              "params": 9437184,
              "gain": -0.004003356676548719
            },
            {
              "layers": [
                "llm.4.q",
                "llm.4.kv",
                "llm.4.out"
              ],
              "params": 9437184,
              "gain": 0.08298099040985107
            },
            {
              "layers": [
                "llm.5.q",
                "llm.5.kv",
                "llm.5.out"
              ],
              "params": 9437184,
              "gain": -0.014780673198401928
            },
            {
              "layers": [
                "llm.6.q",
                "llm.6.kv",
                "llm.6.out"
              ],
              "params": 9437184,
              "gain": 0.0382261723279953
            },
            {
              "layers": [
                "llm.7.q",
                "llm.7.kv",
                "llm.7.out"
              ],
              "params": 9437184,
              "gain": 0.007288089953362942
            },
            {
              "layers": [
                "llm.8.q",
                "llm.8.kv",
                "llm.8.out"
              ],
              "params": 9437184,
              "gain": 0.030554629862308502
            },
            {
              "layers": [
                "llm.9.q",
                "llm.9.kv",
                "llm.9.out"
              ],
              "params": 9437184,
              "gain": 0.011322291567921638
            },
            {
              "layers": [
                "llm.10.q",
                "llm.10.kv",
                "llm.10.out"
              ],
              "params": 9437184,
              "gain": -0.014986246824264526
            },
            {
              "layers": [
                "llm.11.q",
                "llm.11.kv",
                "llm.11.out"
              ],
              "params": 9437184,
              "gain": -0.0471993088722229
            },
            {
              "layers": [
                "llm.12.q",
                "llm.12.kv",
                "llm.12.out"
              ],
              "params": 9437184,
              "gain": -0.029620928689837456
            },
            {
              "layers": [
                "llm.13.q",
                "llm.13.kv",
                "llm.13.out"
              ],
              "params": 9437184,
              "gain": 0.008810944855213165
            },
            {
              "layers": [
                "llm.14.q",
                "llm.14.kv",
                "llm.14.out"
              ],
              "params": 9437184,
              "gain": -0.0025787465274333954
            },
            {
              "layers": [
                "llm.15.q",
                "llm.15.kv",
                "llm.15.out"
              ],
              "params": 9437184,
              "gain": -0.003656419925391674
            },
            {
              "layers": [
                "llm.16.q",
                "llm.16.kv",
                "llm.16.out"
              ],
              "params": 9437184,
              "gain": -0.01921851560473442
            },
            {
              "layers": [
                "llm.17.q",
                "llm.17.kv",
                "llm.17.out"
              ],
              "params": 9437184,
              "gain": 0.020344749093055725
            },
            {
              "layers": [
                "expert.0.q",
                "expert.0.kv",
                "expert.0.out"
              ],
              "params": 4718592,
              "gain": -0.00668009789660573
            },
            {
              "layers": [
                "expert.1.q",
                "expert.1.kv",
                "expert.1.out"
              ],
              "params": 4718592,
              "gain": 0.00761093944311142
            },
            {
              "layers": [
                "expert.2.q",
                "expert.2.kv",
                "expert.2.out"
              ],
              "params": 4718592,
              "gain": -0.003978866618126631
            },
            {
              "layers": [
                "expert.3.q",
                "expert.3.kv",
                "expert.3.out"
              ],
              "params": 4718592,
              "gain": 0.0037304142024368048
            },
            {
              "layers": [
                "expert.4.q",
                "expert.4.kv",
                "expert.4.out"
              ],
              "params": 4718592,
              "gain": 0.001863320590928197
            },
            {
              "layers": [
                "expert.5.q",
                "expert.5.kv",
                "expert.5.out"
              ],
              "params": 4718592,
              "gain": 0.0062192510813474655
            },
            {
              "layers": [
                "expert.6.q",
                "expert.6.kv",
                "expert.6.out"
              ],
              "params": 4718592,
              "gain": -0.0026832534931600094
            },
            {
              "layers": [
                "expert.7.q",
                "expert.7.kv",
                "expert.7.out"
              ],
              "params": 4718592,
              "gain": -0.005289608146995306
            },
            {
              "layers": [
                "expert.8.q",
                "expert.8.kv",
                "expert.8.out"
              ],
              "params": 4718592,
              "gain": 0.007086663972586393
            },
            {
              "layers": [
                "expert.9.q",
                "expert.9.kv",
                "expert.9.out"
              ],
              "params": 4718592,
              "gain": -0.008001463487744331
            },
            {
              "layers": [
                "expert.10.q",
                "expert.10.kv",
                "expert.10.out"
              ],
              "params": 4718592,
              "gain": 0.020756054669618607
            },
            {
              "layers": [
                "expert.11.q",
                "expert.11.kv",
                "expert.11.out"
              ],
              "params": 4718592,
              "gain": -0.0007457404863089323
            },
            {
              "layers": [
                "expert.12.q",
                "expert.12.kv",
                "expert.12.out"
              ],
              "params": 4718592,
              "gain": 0.0007679732516407967
            },
            {
              "layers": [
                "expert.13.q",
                "expert.13.kv",
                "expert.13.out"
              ],
              "params": 4718592,
              "gain": 0.029282009229063988
            },
            {
              "layers": [
                "expert.14.q",
                "expert.14.kv",
                "expert.14.out"
              ],
              "params": 4718592,
              "gain": -0.0014068613527342677
            },
            {
              "layers": [
                "expert.15.q",
                "expert.15.kv",
                "expert.15.out"
              ],
              "params": 4718592,
              "gain": 0.02715853415429592
            },
            {
              "layers": [
                "expert.16.q",
                "expert.16.kv",
                "expert.16.out"
              ],
              "params": 4718592,
              "gain": 0.0008862805552780628
            },
            {
              "layers": [
                "expert.17.q",
                "expert.17.kv",
                "expert.17.out"
              ],
              "params": 4718592,
              "gain": 0.02164604514837265
            }
          ],
          "results": {
            "uniform": {
              "keep_bf16": [],
              "kept_params": 0,
              "metrics": {
                "eggplant_global": {
                  "mae": 0.010734669864177704,
                  "max_abs_err": 0.38330078125,
                  "rel_l2": 0.02413401026174206,
                  "cos_sim": 0.9997113779570913
                },
                "eggplant_wrist": {
                  "mae": 0.011751452460885048,
                  "max_abs_err": 0.5830078125,
                  "rel_l2": 0.03361155512888559,
                  "cos_sim": 0.9994353627408393
                },
                "pooled": {
                  "mae": 0.011243060231208801,
                  "max_abs_err": 0.5830078125,
                  "rel_l2": 0.029161240572366066,
                  "cos_sim": 0.9995761209890971
                }
              }
            },
            "isolated": {
              "keep_bf16": [
                "llm.1.kv",
                "llm.0.kv",
                "llm.4.kv",
                "llm.6.kv",
                "llm.2.kv",
                "expert.17.kv",
                "llm.9.kv",
                "llm.3.kv",
                "llm.10.kv",
                "llm.5.kv",
                "llm.8.kv",
                "expert.13.kv",
                "llm.11.kv",
                "llm.7.kv",
                "expert.16.kv",
                "llm.17.kv",
                "llm.13.kv",
                "llm.14.kv",
                "llm.15.kv",
                "llm.12.kv"
              ],
              "kept_params": 19398656,
              "metrics": {
                "eggplant_global": {
                  "mae": 0.007656926289200783,
                  "max_abs_err": 0.3681640625,
                  "rel_l2": 0.017470508864250094,
                  "cos_sim": 0.9998474778836698
                },
                "eggplant_wrist": {
                  "mae": 0.008749480359256268,
                  "max_abs_err": 0.453125,
                  "rel_l2": 0.02395096102199992,
                  "cos_sim": 0.9997168757108801
                },
                "pooled": {
                  "mae": 0.008203202858567238,
                  "max_abs_err": 0.453125,
                  "rel_l2": 0.02089569813712981,
                  "cos_sim": 0.9997828129394914
                }
              }
            },
            "coarse": {
              "keep_bf16": [
                "llm.1.q",
                "llm.1.kv",
                "llm.1.out",
                "vision.20.attn.query",
                "vision.20.attn.key",
                "vision.20.attn.value",
                "vision.20.attn.out",
                "expert.13.q",
                "expert.13.kv",
                "expert.13.out"
              ],
              "kept_params": 19464192,
              "metrics": {
                "eggplant_global": {
                  "mae": 0.009041540324687958,
                  "max_abs_err": 0.3310546875,
                  "rel_l2": 0.021793929491824095,
                  "cos_sim": 0.9997625850029476
                },
                "eggplant_wrist": {
                  "mae": 0.010695376433432102,
                  "max_abs_err": 0.53515625,
                  "rel_l2": 0.029799508759433522,
                  "cos_sim": 0.9995565164130885
                },
                "pooled": {
                  "mae": 0.009868458844721317,
                  "max_abs_err": 0.53515625,
                  "rel_l2": 0.026022673020207564,
                  "cos_sim": 0.9996614023587792
                }
              }
            },
            "fine": {
              "keep_bf16": [
                "llm.1.kv",
                "llm.4.kv",
                "llm.0.kv",
                "vision.17.attn.value",
                "vision.0.attn.value",
                "vision.12.attn.value",
                "vision.22.attn.out",
                "llm.6.out",
                "expert.16.kv",
                "vision.20.attn.value",
                "llm.8.kv",
                "expert.13.kv",
                "vision.20.attn.out"
              ],
              "kept_params": 17399808,
              "metrics": {
                "eggplant_global": {
                  "mae": 0.008814304135739803,
                  "max_abs_err": 0.3154296875,
                  "rel_l2": 0.020069207576115352,
                  "cos_sim": 0.9997996869927195
                },
                "eggplant_wrist": {
                  "mae": 0.010587740689516068,
                  "max_abs_err": 0.640869140625,
                  "rel_l2": 0.02869923732370934,
                  "cos_sim": 0.999596432670695
                },
                "pooled": {
                  "mae": 0.009701021015644073,
                  "max_abs_err": 0.640869140625,
                  "rel_l2": 0.024674163322345153,
                  "cos_sim": 0.999699295172173
                }
              }
            }
          }
        }
      },
      {
        "name": "vla_adapter_long_selector_v1.json",
        "path": "results/vla_adapter_long_selector_v1.json",
        "report": {
          "schema": "vla_adapter_long_selector_v1",
          "status": "measured",
          "checkpoint": "/workspace/emb_env/checkpoints/LIBERO-Long-Pro",
          "model_family": "openvla",
          "model_format": "Prismatic OpenVLAForActionPrediction",
          "selector_target": "language backbone action-token hidden states on captured multimodal embeddings",
          "visual_drift_layers": 177,
          "task_suite": "libero_10",
          "task_id": 0,
          "rollout_frames": 12,
          "quantizer": "rtn",
          "format": "W4A16",
          "group_size": 128,
          "kernel": "tinygemm",
          "budget": 0.05,
          "candidate_layers": 168,
          "candidate_params": 357826560,
          "params": {
            "model.language_model.model.layers.0.self_attn.q_proj": 802816,
            "model.language_model.model.layers.0.self_attn.k_proj": 114688,
            "model.language_model.model.layers.0.self_attn.v_proj": 114688,
            "model.language_model.model.layers.0.self_attn.o_proj": 802816,
            "model.language_model.model.layers.0.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.0.mlp.up_proj": 4358144,
            "model.language_model.model.layers.0.mlp.down_proj": 4358144,
            "model.language_model.model.layers.1.self_attn.q_proj": 802816,
            "model.language_model.model.layers.1.self_attn.k_proj": 114688,
            "model.language_model.model.layers.1.self_attn.v_proj": 114688,
            "model.language_model.model.layers.1.self_attn.o_proj": 802816,
            "model.language_model.model.layers.1.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.1.mlp.up_proj": 4358144,
            "model.language_model.model.layers.1.mlp.down_proj": 4358144,
            "model.language_model.model.layers.2.self_attn.q_proj": 802816,
            "model.language_model.model.layers.2.self_attn.k_proj": 114688,
            "model.language_model.model.layers.2.self_attn.v_proj": 114688,
            "model.language_model.model.layers.2.self_attn.o_proj": 802816,
            "model.language_model.model.layers.2.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.2.mlp.up_proj": 4358144,
            "model.language_model.model.layers.2.mlp.down_proj": 4358144,
            "model.language_model.model.layers.3.self_attn.q_proj": 802816,
            "model.language_model.model.layers.3.self_attn.k_proj": 114688,
            "model.language_model.model.layers.3.self_attn.v_proj": 114688,
            "model.language_model.model.layers.3.self_attn.o_proj": 802816,
            "model.language_model.model.layers.3.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.3.mlp.up_proj": 4358144,
            "model.language_model.model.layers.3.mlp.down_proj": 4358144,
            "model.language_model.model.layers.4.self_attn.q_proj": 802816,
            "model.language_model.model.layers.4.self_attn.k_proj": 114688,
            "model.language_model.model.layers.4.self_attn.v_proj": 114688,
            "model.language_model.model.layers.4.self_attn.o_proj": 802816,
            "model.language_model.model.layers.4.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.4.mlp.up_proj": 4358144,
            "model.language_model.model.layers.4.mlp.down_proj": 4358144,
            "model.language_model.model.layers.5.self_attn.q_proj": 802816,
            "model.language_model.model.layers.5.self_attn.k_proj": 114688,
            "model.language_model.model.layers.5.self_attn.v_proj": 114688,
            "model.language_model.model.layers.5.self_attn.o_proj": 802816,
            "model.language_model.model.layers.5.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.5.mlp.up_proj": 4358144,
            "model.language_model.model.layers.5.mlp.down_proj": 4358144,
            "model.language_model.model.layers.6.self_attn.q_proj": 802816,
            "model.language_model.model.layers.6.self_attn.k_proj": 114688,
            "model.language_model.model.layers.6.self_attn.v_proj": 114688,
            "model.language_model.model.layers.6.self_attn.o_proj": 802816,
            "model.language_model.model.layers.6.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.6.mlp.up_proj": 4358144,
            "model.language_model.model.layers.6.mlp.down_proj": 4358144,
            "model.language_model.model.layers.7.self_attn.q_proj": 802816,
            "model.language_model.model.layers.7.self_attn.k_proj": 114688,
            "model.language_model.model.layers.7.self_attn.v_proj": 114688,
            "model.language_model.model.layers.7.self_attn.o_proj": 802816,
            "model.language_model.model.layers.7.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.7.mlp.up_proj": 4358144,
            "model.language_model.model.layers.7.mlp.down_proj": 4358144,
            "model.language_model.model.layers.8.self_attn.q_proj": 802816,
            "model.language_model.model.layers.8.self_attn.k_proj": 114688,
            "model.language_model.model.layers.8.self_attn.v_proj": 114688,
            "model.language_model.model.layers.8.self_attn.o_proj": 802816,
            "model.language_model.model.layers.8.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.8.mlp.up_proj": 4358144,
            "model.language_model.model.layers.8.mlp.down_proj": 4358144,
            "model.language_model.model.layers.9.self_attn.q_proj": 802816,
            "model.language_model.model.layers.9.self_attn.k_proj": 114688,
            "model.language_model.model.layers.9.self_attn.v_proj": 114688,
            "model.language_model.model.layers.9.self_attn.o_proj": 802816,
            "model.language_model.model.layers.9.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.9.mlp.up_proj": 4358144,
            "model.language_model.model.layers.9.mlp.down_proj": 4358144,
            "model.language_model.model.layers.10.self_attn.q_proj": 802816,
            "model.language_model.model.layers.10.self_attn.k_proj": 114688,
            "model.language_model.model.layers.10.self_attn.v_proj": 114688,
            "model.language_model.model.layers.10.self_attn.o_proj": 802816,
            "model.language_model.model.layers.10.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.10.mlp.up_proj": 4358144,
            "model.language_model.model.layers.10.mlp.down_proj": 4358144,
            "model.language_model.model.layers.11.self_attn.q_proj": 802816,
            "model.language_model.model.layers.11.self_attn.k_proj": 114688,
            "model.language_model.model.layers.11.self_attn.v_proj": 114688,
            "model.language_model.model.layers.11.self_attn.o_proj": 802816,
            "model.language_model.model.layers.11.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.11.mlp.up_proj": 4358144,
            "model.language_model.model.layers.11.mlp.down_proj": 4358144,
            "model.language_model.model.layers.12.self_attn.q_proj": 802816,
            "model.language_model.model.layers.12.self_attn.k_proj": 114688,
            "model.language_model.model.layers.12.self_attn.v_proj": 114688,
            "model.language_model.model.layers.12.self_attn.o_proj": 802816,
            "model.language_model.model.layers.12.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.12.mlp.up_proj": 4358144,
            "model.language_model.model.layers.12.mlp.down_proj": 4358144,
            "model.language_model.model.layers.13.self_attn.q_proj": 802816,
            "model.language_model.model.layers.13.self_attn.k_proj": 114688,
            "model.language_model.model.layers.13.self_attn.v_proj": 114688,
            "model.language_model.model.layers.13.self_attn.o_proj": 802816,
            "model.language_model.model.layers.13.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.13.mlp.up_proj": 4358144,
            "model.language_model.model.layers.13.mlp.down_proj": 4358144,
            "model.language_model.model.layers.14.self_attn.q_proj": 802816,
            "model.language_model.model.layers.14.self_attn.k_proj": 114688,
            "model.language_model.model.layers.14.self_attn.v_proj": 114688,
            "model.language_model.model.layers.14.self_attn.o_proj": 802816,
            "model.language_model.model.layers.14.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.14.mlp.up_proj": 4358144,
            "model.language_model.model.layers.14.mlp.down_proj": 4358144,
            "model.language_model.model.layers.15.self_attn.q_proj": 802816,
            "model.language_model.model.layers.15.self_attn.k_proj": 114688,
            "model.language_model.model.layers.15.self_attn.v_proj": 114688,
            "model.language_model.model.layers.15.self_attn.o_proj": 802816,
            "model.language_model.model.layers.15.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.15.mlp.up_proj": 4358144,
            "model.language_model.model.layers.15.mlp.down_proj": 4358144,
            "model.language_model.model.layers.16.self_attn.q_proj": 802816,
            "model.language_model.model.layers.16.self_attn.k_proj": 114688,
            "model.language_model.model.layers.16.self_attn.v_proj": 114688,
            "model.language_model.model.layers.16.self_attn.o_proj": 802816,
            "model.language_model.model.layers.16.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.16.mlp.up_proj": 4358144,
            "model.language_model.model.layers.16.mlp.down_proj": 4358144,
            "model.language_model.model.layers.17.self_attn.q_proj": 802816,
            "model.language_model.model.layers.17.self_attn.k_proj": 114688,
            "model.language_model.model.layers.17.self_attn.v_proj": 114688,
            "model.language_model.model.layers.17.self_attn.o_proj": 802816,
            "model.language_model.model.layers.17.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.17.mlp.up_proj": 4358144,
            "model.language_model.model.layers.17.mlp.down_proj": 4358144,
            "model.language_model.model.layers.18.self_attn.q_proj": 802816,
            "model.language_model.model.layers.18.self_attn.k_proj": 114688,
            "model.language_model.model.layers.18.self_attn.v_proj": 114688,
            "model.language_model.model.layers.18.self_attn.o_proj": 802816,
            "model.language_model.model.layers.18.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.18.mlp.up_proj": 4358144,
            "model.language_model.model.layers.18.mlp.down_proj": 4358144,
            "model.language_model.model.layers.19.self_attn.q_proj": 802816,
            "model.language_model.model.layers.19.self_attn.k_proj": 114688,
            "model.language_model.model.layers.19.self_attn.v_proj": 114688,
            "model.language_model.model.layers.19.self_attn.o_proj": 802816,
            "model.language_model.model.layers.19.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.19.mlp.up_proj": 4358144,
            "model.language_model.model.layers.19.mlp.down_proj": 4358144,
            "model.language_model.model.layers.20.self_attn.q_proj": 802816,
            "model.language_model.model.layers.20.self_attn.k_proj": 114688,
            "model.language_model.model.layers.20.self_attn.v_proj": 114688,
            "model.language_model.model.layers.20.self_attn.o_proj": 802816,
            "model.language_model.model.layers.20.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.20.mlp.up_proj": 4358144,
            "model.language_model.model.layers.20.mlp.down_proj": 4358144,
            "model.language_model.model.layers.21.self_attn.q_proj": 802816,
            "model.language_model.model.layers.21.self_attn.k_proj": 114688,
            "model.language_model.model.layers.21.self_attn.v_proj": 114688,
            "model.language_model.model.layers.21.self_attn.o_proj": 802816,
            "model.language_model.model.layers.21.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.21.mlp.up_proj": 4358144,
            "model.language_model.model.layers.21.mlp.down_proj": 4358144,
            "model.language_model.model.layers.22.self_attn.q_proj": 802816,
            "model.language_model.model.layers.22.self_attn.k_proj": 114688,
            "model.language_model.model.layers.22.self_attn.v_proj": 114688,
            "model.language_model.model.layers.22.self_attn.o_proj": 802816,
            "model.language_model.model.layers.22.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.22.mlp.up_proj": 4358144,
            "model.language_model.model.layers.22.mlp.down_proj": 4358144,
            "model.language_model.model.layers.23.self_attn.q_proj": 802816,
            "model.language_model.model.layers.23.self_attn.k_proj": 114688,
            "model.language_model.model.layers.23.self_attn.v_proj": 114688,
            "model.language_model.model.layers.23.self_attn.o_proj": 802816,
            "model.language_model.model.layers.23.mlp.gate_proj": 4358144,
            "model.language_model.model.layers.23.mlp.up_proj": 4358144,
            "model.language_model.model.layers.23.mlp.down_proj": 4358144
          },
          "selection_seconds": 33.67120907455683,
          "taylor": {
            "model.language_model.model.layers.0.self_attn.q_proj": 290.79864501953125,
            "model.language_model.model.layers.0.self_attn.k_proj": 466.20001220703125,
            "model.language_model.model.layers.0.self_attn.v_proj": 3717.493408203125,
            "model.language_model.model.layers.0.self_attn.o_proj": 2550.4140625,
            "model.language_model.model.layers.0.mlp.gate_proj": 410.23126220703125,
            "model.language_model.model.layers.0.mlp.up_proj": 52.82891845703125,
            "model.language_model.model.layers.0.mlp.down_proj": 1931.275634765625,
            "model.language_model.model.layers.1.self_attn.q_proj": 101.31938934326172,
            "model.language_model.model.layers.1.self_attn.k_proj": 251.68714904785156,
            "model.language_model.model.layers.1.self_attn.v_proj": 1931.2452392578125,
            "model.language_model.model.layers.1.self_attn.o_proj": 948.2587890625,
            "model.language_model.model.layers.1.mlp.gate_proj": 900.4439086914062,
            "model.language_model.model.layers.1.mlp.up_proj": 1059.80224609375,
            "model.language_model.model.layers.1.mlp.down_proj": 3346.137939453125,
            "model.language_model.model.layers.2.self_attn.q_proj": 228.39926147460938,
            "model.language_model.model.layers.2.self_attn.k_proj": 307.1144104003906,
            "model.language_model.model.layers.2.self_attn.v_proj": 1165.2763671875,
            "model.language_model.model.layers.2.self_attn.o_proj": 228.5303497314453,
            "model.language_model.model.layers.2.mlp.gate_proj": 801.7333374023438,
            "model.language_model.model.layers.2.mlp.up_proj": 154.69552612304688,
            "model.language_model.model.layers.2.mlp.down_proj": 4280.576171875,
            "model.language_model.model.layers.3.self_attn.q_proj": 68.0446548461914,
            "model.language_model.model.layers.3.self_attn.k_proj": 1549.728515625,
            "model.language_model.model.layers.3.self_attn.v_proj": 1468.277587890625,
            "model.language_model.model.layers.3.self_attn.o_proj": 2553.3974609375,
            "model.language_model.model.layers.3.mlp.gate_proj": 296.15869140625,
            "model.language_model.model.layers.3.mlp.up_proj": 764.6939697265625,
            "model.language_model.model.layers.3.mlp.down_proj": 11317.0,
            "model.language_model.model.layers.4.self_attn.q_proj": 454.6333312988281,
            "model.language_model.model.layers.4.self_attn.k_proj": 648.81591796875,
            "model.language_model.model.layers.4.self_attn.v_proj": 7815.97314453125,
            "model.language_model.model.layers.4.self_attn.o_proj": 653.0577392578125,
            "model.language_model.model.layers.4.mlp.gate_proj": 2236.672607421875,
            "model.language_model.model.layers.4.mlp.up_proj": 4581.55224609375,
            "model.language_model.model.layers.4.mlp.down_proj": 4531.244140625,
            "model.language_model.model.layers.5.self_attn.q_proj": 379.5960388183594,
            "model.language_model.model.layers.5.self_attn.k_proj": 799.911376953125,
            "model.language_model.model.layers.5.self_attn.v_proj": 5496.98828125,
            "model.language_model.model.layers.5.self_attn.o_proj": 1110.9150390625,
            "model.language_model.model.layers.5.mlp.gate_proj": 1290.305419921875,
            "model.language_model.model.layers.5.mlp.up_proj": 2917.9697265625,
            "model.language_model.model.layers.5.mlp.down_proj": 30.97882080078125,
            "model.language_model.model.layers.6.self_attn.q_proj": 752.7050170898438,
            "model.language_model.model.layers.6.self_attn.k_proj": 1074.8897705078125,
            "model.language_model.model.layers.6.self_attn.v_proj": 1711.0947265625,
            "model.language_model.model.layers.6.self_attn.o_proj": 633.0025634765625,
            "model.language_model.model.layers.6.mlp.gate_proj": 88.78366088867188,
            "model.language_model.model.layers.6.mlp.up_proj": 598.375244140625,
            "model.language_model.model.layers.6.mlp.down_proj": 2277.9443359375,
            "model.language_model.model.layers.7.self_attn.q_proj": 577.130615234375,
            "model.language_model.model.layers.7.self_attn.k_proj": 793.8505859375,
            "model.language_model.model.layers.7.self_attn.v_proj": 924.6476440429688,
            "model.language_model.model.layers.7.self_attn.o_proj": 1673.300048828125,
            "model.language_model.model.layers.7.mlp.gate_proj": 5568.7294921875,
            "model.language_model.model.layers.7.mlp.up_proj": 2422.02685546875,
            "model.language_model.model.layers.7.mlp.down_proj": 543.436279296875,
            "model.language_model.model.layers.8.self_attn.q_proj": 307.9189453125,
            "model.language_model.model.layers.8.self_attn.k_proj": 422.6099853515625,
            "model.language_model.model.layers.8.self_attn.v_proj": 5537.34765625,
            "model.language_model.model.layers.8.self_attn.o_proj": 3656.560791015625,
            "model.language_model.model.layers.8.mlp.gate_proj": 1211.571044921875,
            "model.language_model.model.layers.8.mlp.up_proj": 1452.193115234375,
            "model.language_model.model.layers.8.mlp.down_proj": 1736.218017578125,
            "model.language_model.model.layers.9.self_attn.q_proj": 46.91172790527344,
            "model.language_model.model.layers.9.self_attn.k_proj": 830.3347778320312,
            "model.language_model.model.layers.9.self_attn.v_proj": 2128.373779296875,
            "model.language_model.model.layers.9.self_attn.o_proj": 1771.440673828125,
            "model.language_model.model.layers.9.mlp.gate_proj": 1145.646728515625,
            "model.language_model.model.layers.9.mlp.up_proj": 343.5767517089844,
            "model.language_model.model.layers.9.mlp.down_proj": 248.25213623046875,
            "model.language_model.model.layers.10.self_attn.q_proj": 225.94554138183594,
            "model.language_model.model.layers.10.self_attn.k_proj": 105.99539184570312,
            "model.language_model.model.layers.10.self_attn.v_proj": 6804.19189453125,
            "model.language_model.model.layers.10.self_attn.o_proj": 5347.48779296875,
            "model.language_model.model.layers.10.mlp.gate_proj": 1875.890380859375,
            "model.language_model.model.layers.10.mlp.up_proj": 4520.169921875,
            "model.language_model.model.layers.10.mlp.down_proj": 2735.491455078125,
            "model.language_model.model.layers.11.self_attn.q_proj": 1950.9210205078125,
            "model.language_model.model.layers.11.self_attn.k_proj": 4188.50048828125,
            "model.language_model.model.layers.11.self_attn.v_proj": 3531.27685546875,
            "model.language_model.model.layers.11.self_attn.o_proj": 3652.255126953125,
            "model.language_model.model.layers.11.mlp.gate_proj": 1567.2947998046875,
            "model.language_model.model.layers.11.mlp.up_proj": 4621.07568359375,
            "model.language_model.model.layers.11.mlp.down_proj": 2080.819091796875,
            "model.language_model.model.layers.12.self_attn.q_proj": 540.735595703125,
            "model.language_model.model.layers.12.self_attn.k_proj": 1716.1429443359375,
            "model.language_model.model.layers.12.self_attn.v_proj": 2587.843017578125,
            "model.language_model.model.layers.12.self_attn.o_proj": 4892.203125,
            "model.language_model.model.layers.12.mlp.gate_proj": 1030.718017578125,
            "model.language_model.model.layers.12.mlp.up_proj": 204.14955139160156,
            "model.language_model.model.layers.12.mlp.down_proj": 1265.787841796875,
            "model.language_model.model.layers.13.self_attn.q_proj": 260.5445861816406,
            "model.language_model.model.layers.13.self_attn.k_proj": 1820.67236328125,
            "model.language_model.model.layers.13.self_attn.v_proj": 1055.821044921875,
            "model.language_model.model.layers.13.self_attn.o_proj": 2801.68115234375,
            "model.language_model.model.layers.13.mlp.gate_proj": 3907.58935546875,
            "model.language_model.model.layers.13.mlp.up_proj": 833.7567138671875,
            "model.language_model.model.layers.13.mlp.down_proj": 1302.2330322265625,
            "model.language_model.model.layers.14.self_attn.q_proj": 212.73492431640625,
            "model.language_model.model.layers.14.self_attn.k_proj": 871.819091796875,
            "model.language_model.model.layers.14.self_attn.v_proj": 3187.38671875,
            "model.language_model.model.layers.14.self_attn.o_proj": 484.3853759765625,
            "model.language_model.model.layers.14.mlp.gate_proj": 2409.8564453125,
            "model.language_model.model.layers.14.mlp.up_proj": 3911.448486328125,
            "model.language_model.model.layers.14.mlp.down_proj": 2511.8291015625,
            "model.language_model.model.layers.15.self_attn.q_proj": 362.80279541015625,
            "model.language_model.model.layers.15.self_attn.k_proj": 517.8694458007812,
            "model.language_model.model.layers.15.self_attn.v_proj": 2530.9970703125,
            "model.language_model.model.layers.15.self_attn.o_proj": 746.5086669921875,
            "model.language_model.model.layers.15.mlp.gate_proj": 3724.27685546875,
            "model.language_model.model.layers.15.mlp.up_proj": 4767.7998046875,
            "model.language_model.model.layers.15.mlp.down_proj": 2770.84521484375,
            "model.language_model.model.layers.16.self_attn.q_proj": 273.2631530761719,
            "model.language_model.model.layers.16.self_attn.k_proj": 1009.752685546875,
            "model.language_model.model.layers.16.self_attn.v_proj": 3291.182373046875,
            "model.language_model.model.layers.16.self_attn.o_proj": 203.79360961914062,
            "model.language_model.model.layers.16.mlp.gate_proj": 2894.33154296875,
            "model.language_model.model.layers.16.mlp.up_proj": 2999.150390625,
            "model.language_model.model.layers.16.mlp.down_proj": 1600.3111572265625,
            "model.language_model.model.layers.17.self_attn.q_proj": 57.74005126953125,
            "model.language_model.model.layers.17.self_attn.k_proj": 1193.3934326171875,
            "model.language_model.model.layers.17.self_attn.v_proj": 1057.2071533203125,
            "model.language_model.model.layers.17.self_attn.o_proj": 2375.719970703125,
            "model.language_model.model.layers.17.mlp.gate_proj": 1358.0882568359375,
            "model.language_model.model.layers.17.mlp.up_proj": 1765.7393798828125,
            "model.language_model.model.layers.17.mlp.down_proj": 2993.405029296875,
            "model.language_model.model.layers.18.self_attn.q_proj": 792.0029296875,
            "model.language_model.model.layers.18.self_attn.k_proj": 603.201416015625,
            "model.language_model.model.layers.18.self_attn.v_proj": 2120.96142578125,
            "model.language_model.model.layers.18.self_attn.o_proj": 107.190673828125,
            "model.language_model.model.layers.18.mlp.gate_proj": 2598.840576171875,
            "model.language_model.model.layers.18.mlp.up_proj": 1520.480712890625,
            "model.language_model.model.layers.18.mlp.down_proj": 755.6707763671875,
            "model.language_model.model.layers.19.self_attn.q_proj": 692.1525268554688,
            "model.language_model.model.layers.19.self_attn.k_proj": 569.4722290039062,
            "model.language_model.model.layers.19.self_attn.v_proj": 1295.332763671875,
            "model.language_model.model.layers.19.self_attn.o_proj": 1614.005126953125,
            "model.language_model.model.layers.19.mlp.gate_proj": 3164.52587890625,
            "model.language_model.model.layers.19.mlp.up_proj": 4102.58203125,
            "model.language_model.model.layers.19.mlp.down_proj": 22.366119384765625,
            "model.language_model.model.layers.20.self_attn.q_proj": 66.63323974609375,
            "model.language_model.model.layers.20.self_attn.k_proj": 1354.442138671875,
            "model.language_model.model.layers.20.self_attn.v_proj": 622.0518798828125,
            "model.language_model.model.layers.20.self_attn.o_proj": 982.4301147460938,
            "model.language_model.model.layers.20.mlp.gate_proj": 2847.63232421875,
            "model.language_model.model.layers.20.mlp.up_proj": 3151.01025390625,
            "model.language_model.model.layers.20.mlp.down_proj": 4491.662109375,
            "model.language_model.model.layers.21.self_attn.q_proj": 1232.001953125,
            "model.language_model.model.layers.21.self_attn.k_proj": 3000.7880859375,
            "model.language_model.model.layers.21.self_attn.v_proj": 3265.371826171875,
            "model.language_model.model.layers.21.self_attn.o_proj": 4165.314453125,
            "model.language_model.model.layers.21.mlp.gate_proj": 2948.383544921875,
            "model.language_model.model.layers.21.mlp.up_proj": 2151.25341796875,
            "model.language_model.model.layers.21.mlp.down_proj": 3974.74609375,
            "model.language_model.model.layers.22.self_attn.q_proj": 432.3434753417969,
            "model.language_model.model.layers.22.self_attn.k_proj": 1046.1700439453125,
            "model.language_model.model.layers.22.self_attn.v_proj": 911.1460571289062,
            "model.language_model.model.layers.22.self_attn.o_proj": 1529.8306884765625,
            "model.language_model.model.layers.22.mlp.gate_proj": 5222.6953125,
            "model.language_model.model.layers.22.mlp.up_proj": 5743.951171875,
            "model.language_model.model.layers.22.mlp.down_proj": 3411.0009765625,
            "model.language_model.model.layers.23.self_attn.q_proj": 347.2158508300781,
            "model.language_model.model.layers.23.self_attn.k_proj": 1022.630126953125,
            "model.language_model.model.layers.23.self_attn.v_proj": 412.4685363769531,
            "model.language_model.model.layers.23.self_attn.o_proj": 1272.92724609375,
            "model.language_model.model.layers.23.mlp.gate_proj": 4075.542236328125,
            "model.language_model.model.layers.23.mlp.up_proj": 4434.3232421875,
            "model.language_model.model.layers.23.mlp.down_proj": 17676.296875
          },
          "taylor_density": {
            "model.language_model.model.layers.0.self_attn.q_proj": 0.0003622232803276607,
            "model.language_model.model.layers.0.self_attn.k_proj": 0.004064941512686866,
            "model.language_model.model.layers.0.self_attn.v_proj": 0.03241397014686039,
            "model.language_model.model.layers.0.self_attn.o_proj": 0.0031768351185078522,
            "model.language_model.model.layers.0.mlp.gate_proj": 9.412980897534162e-05,
            "model.language_model.model.layers.0.mlp.up_proj": 1.2121884558433877e-05,
            "model.language_model.model.layers.0.mlp.down_proj": 0.00044314176740502953,
            "model.language_model.model.layers.1.self_attn.q_proj": 0.00012620499509633803,
            "model.language_model.model.layers.1.self_attn.k_proj": 0.0021945377811789513,
            "model.language_model.model.layers.1.self_attn.v_proj": 0.0168391221335956,
            "model.language_model.model.layers.1.self_attn.o_proj": 0.0011811657827727649,
            "model.language_model.model.layers.1.mlp.gate_proj": 0.0002066117844411305,
            "model.language_model.model.layers.1.mlp.up_proj": 0.0002431774273850864,
            "model.language_model.model.layers.1.mlp.down_proj": 0.0007677896690547914,
            "model.language_model.model.layers.2.self_attn.q_proj": 0.0002844976451323957,
            "model.language_model.model.layers.2.self_attn.k_proj": 0.002677825146487781,
            "model.language_model.model.layers.2.self_attn.v_proj": 0.010160403592245919,
            "model.language_model.model.layers.2.self_attn.o_proj": 0.0002846609306882839,
            "model.language_model.model.layers.2.mlp.gate_proj": 0.00018396210345558654,
            "model.language_model.model.layers.2.mlp.up_proj": 3.549573536878242e-05,
            "model.language_model.model.layers.2.mlp.down_proj": 0.0009822016371820205,
            "model.language_model.model.layers.3.self_attn.q_proj": 8.475747225540025e-05,
            "model.language_model.model.layers.3.self_attn.k_proj": 0.013512560299464635,
            "model.language_model.model.layers.3.self_attn.v_proj": 0.012802364570753915,
            "model.language_model.model.layers.3.self_attn.o_proj": 0.0031805512856463995,
            "model.language_model.model.layers.3.mlp.gate_proj": 6.795523310066165e-05,
            "model.language_model.model.layers.3.mlp.up_proj": 0.00017546321776576508,
            "model.language_model.model.layers.3.mlp.down_proj": 0.0025967476063204886,
            "model.language_model.model.layers.4.self_attn.q_proj": 0.0005662982941282039,
            "model.language_model.model.layers.4.self_attn.k_proj": 0.005657225847244263,
            "model.language_model.model.layers.4.self_attn.v_proj": 0.06814987744603838,
            "model.language_model.model.layers.4.self_attn.o_proj": 0.0008134587990994356,
            "model.language_model.model.layers.4.mlp.gate_proj": 0.0005132167747146205,
            "model.language_model.model.layers.4.mlp.up_proj": 0.0010512622451423702,
            "model.language_model.model.layers.4.mlp.down_proj": 0.0010397187749246009,
            "model.language_model.model.layers.5.self_attn.q_proj": 0.00047283068451346185,
            "model.language_model.model.layers.5.self_attn.k_proj": 0.006974673696926662,
            "model.language_model.model.layers.5.self_attn.v_proj": 0.047929934092930386,
            "model.language_model.model.layers.5.self_attn.o_proj": 0.001383772918156215,
            "model.language_model.model.layers.5.mlp.gate_proj": 0.00029606764253817106,
            "model.language_model.model.layers.5.mlp.up_proj": 0.0006695441285470375,
            "model.language_model.model.layers.5.mlp.down_proj": 7.108260030136969e-06,
            "model.language_model.model.layers.6.self_attn.q_proj": 0.000937580986290562,
            "model.language_model.model.layers.6.self_attn.k_proj": 0.009372295013495855,
            "model.language_model.model.layers.6.self_attn.v_proj": 0.014919561999184745,
            "model.language_model.model.layers.6.self_attn.o_proj": 0.0007884777626212762,
            "model.language_model.model.layers.6.mlp.gate_proj": 2.0371897048071812e-05,
            "model.language_model.model.layers.6.mlp.up_proj": 0.000137300475647575,
            "model.language_model.model.layers.6.mlp.down_proj": 0.0005226867987697286,
            "model.language_model.model.layers.7.self_attn.q_proj": 0.0007188828015814022,
            "model.language_model.model.layers.7.self_attn.k_proj": 0.006921827793121338,
            "model.language_model.model.layers.7.self_attn.v_proj": 0.00806228763290814,
            "model.language_model.model.layers.7.self_attn.o_proj": 0.0020842883659868824,
            "model.language_model.model.layers.7.mlp.gate_proj": 0.0012777754686828843,
            "model.language_model.model.layers.7.mlp.up_proj": 0.000555747321673802,
            "model.language_model.model.layers.7.mlp.down_proj": 0.00012469442939399777,
            "model.language_model.model.layers.8.self_attn.q_proj": 0.00038354859060170697,
            "model.language_model.model.layers.8.self_attn.k_proj": 0.0036848666412489755,
            "model.language_model.model.layers.8.self_attn.v_proj": 0.04828183991568429,
            "model.language_model.model.layers.8.self_attn.o_proj": 0.004554668555454332,
            "model.language_model.model.layers.8.mlp.gate_proj": 0.0002780016091533173,
            "model.language_model.model.layers.8.mlp.up_proj": 0.00033321366050189597,
            "model.language_model.model.layers.8.mlp.down_proj": 0.0003983847292742335,
            "model.language_model.model.layers.9.self_attn.q_proj": 5.843397229909897e-05,
            "model.language_model.model.layers.9.self_attn.k_proj": 0.007239944700683866,
            "model.language_model.model.layers.9.self_attn.v_proj": 0.018557946596826826,
            "model.language_model.model.layers.9.self_attn.o_proj": 0.002206533843157243,
            "model.language_model.model.layers.9.mlp.gate_proj": 0.0002628749138430545,
            "model.language_model.model.layers.9.mlp.up_proj": 7.883556663317788e-05,
            "model.language_model.model.layers.9.mlp.down_proj": 5.696281174519905e-05,
            "model.language_model.model.layers.10.self_attn.q_proj": 0.0002814412535149224,
            "model.language_model.model.layers.10.self_attn.k_proj": 0.0009242064718689237,
            "model.language_model.model.layers.10.self_attn.v_proj": 0.05932784506252834,
            "model.language_model.model.layers.10.self_attn.o_proj": 0.006660913326302353,
            "model.language_model.model.layers.10.mlp.gate_proj": 0.0004304333176827969,
            "model.language_model.model.layers.10.mlp.up_proj": 0.001037177734805229,
            "model.language_model.model.layers.10.mlp.down_proj": 0.0006276734901550121,
            "model.language_model.model.layers.11.self_attn.q_proj": 0.002430097333022526,
            "model.language_model.model.layers.11.self_attn.k_proj": 0.03652082596506391,
            "model.language_model.model.layers.11.self_attn.v_proj": 0.030790290662220547,
            "model.language_model.model.layers.11.self_attn.o_proj": 0.004549305353845868,
            "model.language_model.model.layers.11.mlp.gate_proj": 0.0003596243721650059,
            "model.language_model.model.layers.11.mlp.up_proj": 0.0010603311142527072,
            "model.language_model.model.layers.11.mlp.down_proj": 0.00047745533231505774,
            "model.language_model.model.layers.12.self_attn.q_proj": 0.0006735486035444299,
            "model.language_model.model.layers.12.self_attn.k_proj": 0.014963578964982713,
            "model.language_model.model.layers.12.self_attn.v_proj": 0.02256420041833605,
            "model.language_model.model.layers.12.self_attn.o_proj": 0.006093803717165577,
            "model.language_model.model.layers.12.mlp.gate_proj": 0.00023650389192695904,
            "model.language_model.model.layers.12.mlp.up_proj": 4.6843232208848895e-05,
            "model.language_model.model.layers.12.mlp.down_proj": 0.0002904419500128667,
            "model.language_model.model.layers.13.self_attn.q_proj": 0.0003245383577079189,
            "model.language_model.model.layers.13.self_attn.k_proj": 0.015875003167561123,
            "model.language_model.model.layers.13.self_attn.v_proj": 0.009206028921263558,
            "model.language_model.model.layers.13.self_attn.o_proj": 0.0034898172835914456,
            "model.language_model.model.layers.13.mlp.gate_proj": 0.0008966177701950073,
            "model.language_model.model.layers.13.mlp.up_proj": 0.00019131004250139223,
            "model.language_model.model.layers.13.mlp.down_proj": 0.00029880449848067493,
            "model.language_model.model.layers.14.self_attn.q_proj": 0.00026498590500987306,
            "model.language_model.model.layers.14.self_attn.k_proj": 0.007601659212793622,
            "model.language_model.model.layers.14.self_attn.v_proj": 0.027791806629725864,
            "model.language_model.model.layers.14.self_attn.o_proj": 0.0006033579001621324,
            "model.language_model.model.layers.14.mlp.gate_proj": 0.0005529547544350301,
            "model.language_model.model.layers.14.mlp.up_proj": 0.0008975032688979816,
            "model.language_model.model.layers.14.mlp.down_proj": 0.00057635293867355,
            "model.language_model.model.layers.15.self_attn.q_proj": 0.0004519127613427688,
            "model.language_model.model.layers.15.self_attn.k_proj": 0.004515463220221656,
            "model.language_model.model.layers.15.self_attn.v_proj": 0.022068543093545095,
            "model.language_model.model.layers.15.self_attn.o_proj": 0.0009298627169764772,
            "model.language_model.model.layers.15.mlp.gate_proj": 0.0008545557135029843,
            "model.language_model.model.layers.15.mlp.up_proj": 0.0010939977670970716,
            "model.language_model.model.layers.15.mlp.down_proj": 0.0006357856038817786,
            "model.language_model.model.layers.16.self_attn.q_proj": 0.0003403808009259555,
            "model.language_model.model.layers.16.self_attn.k_proj": 0.008804344705172948,
            "model.language_model.model.layers.16.self_attn.v_proj": 0.028696832912308828,
            "model.language_model.model.layers.16.self_attn.o_proj": 0.00025384846542562755,
            "model.language_model.model.layers.16.mlp.gate_proj": 0.0006641202179112829,
            "model.language_model.model.layers.16.mlp.up_proj": 0.0006881714763497948,
            "model.language_model.model.layers.16.mlp.down_proj": 0.00036720015612759987,
            "model.language_model.model.layers.17.self_attn.q_proj": 7.192189900242553e-05,
            "model.language_model.model.layers.17.self_attn.k_proj": 0.010405564946787698,
            "model.language_model.model.layers.17.self_attn.v_proj": 0.009218114827360426,
            "model.language_model.model.layers.17.self_attn.o_proj": 0.002959233461594095,
            "model.language_model.model.layers.17.mlp.gate_proj": 0.00031162078555365254,
            "model.language_model.model.layers.17.mlp.up_proj": 0.0004051585674734044,
            "model.language_model.model.layers.17.mlp.down_proj": 0.0006868531717393631,
            "model.language_model.model.layers.18.self_attn.q_proj": 0.0009865310727333535,
            "model.language_model.model.layers.18.self_attn.k_proj": 0.005259498953819275,
            "model.language_model.model.layers.18.self_attn.v_proj": 0.018493316003254483,
            "model.language_model.model.layers.18.self_attn.o_proj": 0.00013351835766617132,
            "model.language_model.model.layers.18.mlp.gate_proj": 0.0005963181978777835,
            "model.language_model.model.layers.18.mlp.up_proj": 0.00034888262363304767,
            "model.language_model.model.layers.18.mlp.down_proj": 0.00017339279665086504,
            "model.language_model.model.layers.19.self_attn.q_proj": 0.0008621558699072624,
            "model.language_model.model.layers.19.self_attn.k_proj": 0.004965403782469886,
            "model.language_model.model.layers.19.self_attn.v_proj": 0.011294405375208174,
            "model.language_model.model.layers.19.self_attn.o_proj": 0.00201042969616092,
            "model.language_model.model.layers.19.mlp.gate_proj": 0.0007261177875045547,
            "model.language_model.model.layers.19.mlp.up_proj": 0.0009413599071646095,
            "model.language_model.model.layers.19.mlp.down_proj": 5.132028538929789e-06,
            "model.language_model.model.layers.20.self_attn.q_proj": 8.299939182339882e-05,
            "model.language_model.model.layers.20.self_attn.k_proj": 0.011809798223631722,
            "model.language_model.model.layers.20.self_attn.v_proj": 0.005423861954893384,
            "model.language_model.model.layers.20.self_attn.o_proj": 0.0012237301134333319,
            "model.language_model.model.layers.20.mlp.gate_proj": 0.0006534048265084289,
            "model.language_model.model.layers.20.mlp.up_proj": 0.0007230165533553389,
            "model.language_model.model.layers.20.mlp.down_proj": 0.0010306364611575478,
            "model.language_model.model.layers.21.self_attn.q_proj": 0.0015346006471283582,
            "model.language_model.model.layers.21.self_attn.k_proj": 0.026164795671190535,
            "model.language_model.model.layers.21.self_attn.v_proj": 0.02847178280353546,
            "model.language_model.model.layers.21.self_attn.o_proj": 0.005188379968915667,
            "model.language_model.model.layers.21.mlp.gate_proj": 0.0006765227456738178,
            "model.language_model.model.layers.21.mlp.up_proj": 0.0004936168740566512,
            "model.language_model.model.layers.21.mlp.down_proj": 0.0009120272514515353,
            "model.language_model.model.layers.22.self_attn.q_proj": 0.0005385337055337673,
            "model.language_model.model.layers.22.self_attn.k_proj": 0.00912187887089593,
            "model.language_model.model.layers.22.self_attn.v_proj": 0.00794456313763346,
            "model.language_model.model.layers.22.self_attn.o_proj": 0.0019055807164737157,
            "model.language_model.model.layers.22.mlp.gate_proj": 0.0011983760317465417,
            "model.language_model.model.layers.22.mlp.up_proj": 0.0013179810423600046,
            "model.language_model.model.layers.22.mlp.down_proj": 0.0007826728480202812,
            "model.language_model.model.layers.23.self_attn.q_proj": 0.0004324974226100104,
            "model.language_model.model.layers.23.self_attn.k_proj": 0.008916627083505903,
            "model.language_model.model.layers.23.self_attn.v_proj": 0.0035964402237108777,
            "model.language_model.model.layers.23.self_attn.o_proj": 0.0015855778236778416,
            "model.language_model.model.layers.23.mlp.gate_proj": 0.0009351554781870734,
            "model.language_model.model.layers.23.mlp.up_proj": 0.001017479744172634,
            "model.language_model.model.layers.23.mlp.down_proj": 0.004055923089048916
          },
          "diagnostics": {
            "scenes": {
              "long_fp": {
                "full_mae": 1.1128902435302734,
                "isolated": {
                  "model.language_model.model.layers.23.mlp.down_proj": 0.2489643096923828,
                  "model.language_model.model.layers.3.mlp.down_proj": 0.22985397279262543,
                  "model.language_model.model.layers.4.self_attn.v_proj": 0.17613264918327332,
                  "model.language_model.model.layers.10.self_attn.v_proj": 0.15701524913311005,
                  "model.language_model.model.layers.22.mlp.up_proj": 0.1277153342962265,
                  "model.language_model.model.layers.7.mlp.gate_proj": 0.1055380329489708,
                  "model.language_model.model.layers.8.self_attn.v_proj": 0.14134737849235535,
                  "model.language_model.model.layers.5.self_attn.v_proj": 0.14659176766872406,
                  "model.language_model.model.layers.10.self_attn.o_proj": 0.13494107127189636,
                  "model.language_model.model.layers.22.mlp.gate_proj": 0.11920009553432465,
                  "model.language_model.model.layers.12.self_attn.o_proj": 0.14887379109859467,
                  "model.language_model.model.layers.15.mlp.up_proj": 0.1142241582274437,
                  "model.language_model.model.layers.11.self_attn.k_proj": 0.13862048089504242,
                  "model.language_model.model.layers.0.self_attn.v_proj": 0.12297980487346649,
                  "model.language_model.model.layers.11.self_attn.v_proj": 0.1470181941986084,
                  "model.language_model.model.layers.16.self_attn.v_proj": 0.18931883573532104,
                  "model.language_model.model.layers.21.self_attn.v_proj": 0.12251653522253036,
                  "model.language_model.model.layers.14.self_attn.v_proj": 0.14037510752677917,
                  "model.language_model.model.layers.21.self_attn.k_proj": 0.12078253924846649,
                  "model.language_model.model.layers.12.self_attn.v_proj": 0.12193524092435837,
                  "model.language_model.model.layers.15.self_attn.v_proj": 0.1095484122633934,
                  "model.language_model.model.layers.9.self_attn.v_proj": 0.11290385574102402,
                  "model.language_model.model.layers.18.self_attn.v_proj": 0.09155040979385376,
                  "model.language_model.model.layers.1.self_attn.v_proj": 0.12401172518730164
                },
                "restore_gain": {
                  "model.language_model.model.layers.23.mlp.down_proj": 0.026494264602661133,
                  "model.language_model.model.layers.3.mlp.down_proj": 0.016102194786071777,
                  "model.language_model.model.layers.4.self_attn.v_proj": 0.017842531204223633,
                  "model.language_model.model.layers.10.self_attn.v_proj": 0.0139007568359375,
                  "model.language_model.model.layers.22.mlp.up_proj": 0.011958837509155273,
                  "model.language_model.model.layers.7.mlp.gate_proj": 0.013973712921142578,
                  "model.language_model.model.layers.8.self_attn.v_proj": 0.012589454650878906,
                  "model.language_model.model.layers.5.self_attn.v_proj": 0.009678483009338379,
                  "model.language_model.model.layers.10.self_attn.o_proj": 0.012144327163696289,
                  "model.language_model.model.layers.22.mlp.gate_proj": 0.010918617248535156,
                  "model.language_model.model.layers.12.self_attn.o_proj": 0.009884238243103027,
                  "model.language_model.model.layers.15.mlp.up_proj": 0.011199116706848145,
                  "model.language_model.model.layers.11.self_attn.k_proj": 0.010333538055419922,
                  "model.language_model.model.layers.0.self_attn.v_proj": 0.009169340133666992,
                  "model.language_model.model.layers.11.self_attn.v_proj": 0.0050811767578125,
                  "model.language_model.model.layers.16.self_attn.v_proj": -0.0011844635009765625,
                  "model.language_model.model.layers.21.self_attn.v_proj": 0.0037081241607666016,
                  "model.language_model.model.layers.14.self_attn.v_proj": 0.0053702592849731445,
                  "model.language_model.model.layers.21.self_attn.k_proj": 0.003202080726623535,
                  "model.language_model.model.layers.12.self_attn.v_proj": 0.005666375160217285,
                  "model.language_model.model.layers.15.self_attn.v_proj": 0.0041844844818115234,
                  "model.language_model.model.layers.9.self_attn.v_proj": 0.002682209014892578,
                  "model.language_model.model.layers.18.self_attn.v_proj": 0.002577543258666992,
                  "model.language_model.model.layers.1.self_attn.v_proj": 0.004342198371887207
                },
                "interactions": {
                  "model.language_model.model.layers.23.mlp.down_proj": {
                    "model.language_model.model.layers.23.mlp.down_proj": 0.0,
                    "model.language_model.model.layers.4.self_attn.v_proj": -0.11648985743522644,
                    "model.language_model.model.layers.3.mlp.down_proj": -0.14103685319423676,
                    "model.language_model.model.layers.7.mlp.gate_proj": -0.08222901076078415,
                    "model.language_model.model.layers.10.self_attn.v_proj": -0.11199797689914703,
                    "model.language_model.model.layers.8.self_attn.v_proj": -0.10361838340759277,
                    "model.language_model.model.layers.10.self_attn.o_proj": -0.09968486428260803,
                    "model.language_model.model.layers.22.mlp.up_proj": -0.09843547642230988
                  },
                  "model.language_model.model.layers.4.self_attn.v_proj": {
                    "model.language_model.model.layers.23.mlp.down_proj": -0.11648985743522644,
                    "model.language_model.model.layers.4.self_attn.v_proj": 0.0,
                    "model.language_model.model.layers.3.mlp.down_proj": -0.12401242554187775,
                    "model.language_model.model.layers.7.mlp.gate_proj": -0.08410432189702988,
                    "model.language_model.model.layers.10.self_attn.v_proj": -0.09825494885444641,
                    "model.language_model.model.layers.8.self_attn.v_proj": -0.09683151543140411,
                    "model.language_model.model.layers.10.self_attn.o_proj": -0.09962984919548035,
                    "model.language_model.model.layers.22.mlp.up_proj": -0.08468326926231384
                  },
                  "model.language_model.model.layers.3.mlp.down_proj": {
                    "model.language_model.model.layers.23.mlp.down_proj": -0.14103685319423676,
                    "model.language_model.model.layers.4.self_attn.v_proj": -0.12401242554187775,
                    "model.language_model.model.layers.3.mlp.down_proj": 0.0,
                    "model.language_model.model.layers.7.mlp.gate_proj": -0.08737731724977493,
                    "model.language_model.model.layers.10.self_attn.v_proj": -0.12555000185966492,
                    "model.language_model.model.layers.8.self_attn.v_proj": -0.11650075018405914,
                    "model.language_model.model.layers.10.self_attn.o_proj": -0.10056965053081512,
                    "model.language_model.model.layers.22.mlp.up_proj": -0.0963660180568695
                  },
                  "model.language_model.model.layers.7.mlp.gate_proj": {
                    "model.language_model.model.layers.23.mlp.down_proj": -0.08222901076078415,
                    "model.language_model.model.layers.4.self_attn.v_proj": -0.08410432189702988,
                    "model.language_model.model.layers.3.mlp.down_proj": -0.08737731724977493,
                    "model.language_model.model.layers.7.mlp.gate_proj": 0.0,
                    "model.language_model.model.layers.10.self_attn.v_proj": -0.07861656695604324,
                    "model.language_model.model.layers.8.self_attn.v_proj": -0.08513211458921432,
                    "model.language_model.model.layers.10.self_attn.o_proj": -0.07813040167093277,
                    "model.language_model.model.layers.22.mlp.up_proj": -0.06789100915193558
                  },
                  "model.language_model.model.layers.10.self_attn.v_proj": {
                    "model.language_model.model.layers.23.mlp.down_proj": -0.11199797689914703,
                    "model.language_model.model.layers.4.self_attn.v_proj": -0.09825494885444641,
                    "model.language_model.model.layers.3.mlp.down_proj": -0.12555000185966492,
                    "model.language_model.model.layers.7.mlp.gate_proj": -0.07861656695604324,
                    "model.language_model.model.layers.10.self_attn.v_proj": 0.0,
                    "model.language_model.model.layers.8.self_attn.v_proj": -0.08902813494205475,
                    "model.language_model.model.layers.10.self_attn.o_proj": -0.09370796382427216,
                    "model.language_model.model.layers.22.mlp.up_proj": -0.07919755578041077
                  },
                  "model.language_model.model.layers.8.self_attn.v_proj": {
                    "model.language_model.model.layers.23.mlp.down_proj": -0.10361838340759277,
                    "model.language_model.model.layers.4.self_attn.v_proj": -0.09683151543140411,
                    "model.language_model.model.layers.3.mlp.down_proj": -0.11650075018405914,
                    "model.language_model.model.layers.7.mlp.gate_proj": -0.08513211458921432,
                    "model.language_model.model.layers.10.self_attn.v_proj": -0.08902813494205475,
                    "model.language_model.model.layers.8.self_attn.v_proj": 0.0,
                    "model.language_model.model.layers.10.self_attn.o_proj": -0.08868825435638428,
                    "model.language_model.model.layers.22.mlp.up_proj": -0.08418546617031097
                  },
                  "model.language_model.model.layers.10.self_attn.o_proj": {
                    "model.language_model.model.layers.23.mlp.down_proj": -0.09968486428260803,
                    "model.language_model.model.layers.4.self_attn.v_proj": -0.09962984919548035,
                    "model.language_model.model.layers.3.mlp.down_proj": -0.10056965053081512,
                    "model.language_model.model.layers.7.mlp.gate_proj": -0.07813040167093277,
                    "model.language_model.model.layers.10.self_attn.v_proj": -0.09370796382427216,
                    "model.language_model.model.layers.8.self_attn.v_proj": -0.08868825435638428,
                    "model.language_model.model.layers.10.self_attn.o_proj": 0.0,
                    "model.language_model.model.layers.22.mlp.up_proj": -0.07803656160831451
                  },
                  "model.language_model.model.layers.22.mlp.up_proj": {
                    "model.language_model.model.layers.23.mlp.down_proj": -0.09843547642230988,
                    "model.language_model.model.layers.4.self_attn.v_proj": -0.08468326926231384,
                    "model.language_model.model.layers.3.mlp.down_proj": -0.0963660180568695,
                    "model.language_model.model.layers.7.mlp.gate_proj": -0.06789100915193558,
                    "model.language_model.model.layers.10.self_attn.v_proj": -0.07919755578041077,
                    "model.language_model.model.layers.8.self_attn.v_proj": -0.08418546617031097,
                    "model.language_model.model.layers.10.self_attn.o_proj": -0.07803656160831451,
                    "model.language_model.model.layers.22.mlp.up_proj": 0.0
                  }
                },
                "non_monotonic": []
              }
            },
            "ranks": {
              "model.language_model.model.layers.23.mlp.down_proj": {
                "isolated": 1,
                "restore": 1,
                "conflict": 0
              },
              "model.language_model.model.layers.3.mlp.down_proj": {
                "isolated": 2,
                "restore": 3,
                "conflict": 1
              },
              "model.language_model.model.layers.4.self_attn.v_proj": {
                "isolated": 4,
                "restore": 2,
                "conflict": 2
              },
              "model.language_model.model.layers.10.self_attn.v_proj": {
                "isolated": 5,
                "restore": 5,
                "conflict": 0
              },
              "model.language_model.model.layers.22.mlp.up_proj": {
                "isolated": 13,
                "restore": 8,
                "conflict": 5
              },
              "model.language_model.model.layers.7.mlp.gate_proj": {
                "isolated": 23,
                "restore": 4,
                "conflict": 19
              },
              "model.language_model.model.layers.8.self_attn.v_proj": {
                "isolated": 9,
                "restore": 6,
                "conflict": 3
              },
              "model.language_model.model.layers.5.self_attn.v_proj": {
                "isolated": 8,
                "restore": 13,
                "conflict": 5
              },
              "model.language_model.model.layers.10.self_attn.o_proj": {
                "isolated": 12,
                "restore": 7,
                "conflict": 5
              },
              "model.language_model.model.layers.22.mlp.gate_proj": {
                "isolated": 19,
                "restore": 10,
                "conflict": 9
              },
              "model.language_model.model.layers.12.self_attn.o_proj": {
                "isolated": 6,
                "restore": 12,
                "conflict": 6
              },
              "model.language_model.model.layers.15.mlp.up_proj": {
                "isolated": 20,
                "restore": 9,
                "conflict": 11
              },
              "model.language_model.model.layers.11.self_attn.k_proj": {
                "isolated": 11,
                "restore": 11,
                "conflict": 0
              },
              "model.language_model.model.layers.0.self_attn.v_proj": {
                "isolated": 15,
                "restore": 14,
                "conflict": 1
              },
              "model.language_model.model.layers.11.self_attn.v_proj": {
                "isolated": 7,
                "restore": 17,
                "conflict": 10
              },
              "model.language_model.model.layers.16.self_attn.v_proj": {
                "isolated": 3,
                "restore": 24,
                "conflict": 21
              },
              "model.language_model.model.layers.21.self_attn.v_proj": {
                "isolated": 16,
                "restore": 20,
                "conflict": 4
              },
              "model.language_model.model.layers.14.self_attn.v_proj": {
                "isolated": 10,
                "restore": 16,
                "conflict": 6
              },
              "model.language_model.model.layers.21.self_attn.k_proj": {
                "isolated": 18,
                "restore": 21,
                "conflict": 3
              },
              "model.language_model.model.layers.12.self_attn.v_proj": {
                "isolated": 17,
                "restore": 15,
                "conflict": 2
              },
              "model.language_model.model.layers.15.self_attn.v_proj": {
                "isolated": 22,
                "restore": 19,
                "conflict": 3
              },
              "model.language_model.model.layers.9.self_attn.v_proj": {
                "isolated": 21,
                "restore": 22,
                "conflict": 1
              },
              "model.language_model.model.layers.18.self_attn.v_proj": {
                "isolated": 24,
                "restore": 23,
                "conflict": 1
              },
              "model.language_model.model.layers.1.self_attn.v_proj": {
                "isolated": 14,
                "restore": 18,
                "conflict": 4
              }
            },
            "top_k": [
              "model.language_model.model.layers.23.mlp.down_proj",
              "model.language_model.model.layers.4.self_attn.v_proj",
              "model.language_model.model.layers.3.mlp.down_proj",
              "model.language_model.model.layers.7.mlp.gate_proj",
              "model.language_model.model.layers.10.self_attn.v_proj",
              "model.language_model.model.layers.8.self_attn.v_proj",
              "model.language_model.model.layers.10.self_attn.o_proj",
              "model.language_model.model.layers.22.mlp.up_proj"
            ]
          },
          "keep_isolated": {
            "schema": "embodiq/keep_bf16/1",
            "keep_bf16": [
              "model.language_model.model.layers.16.self_attn.v_proj",
              "model.language_model.model.layers.4.self_attn.v_proj",
              "model.language_model.model.layers.10.self_attn.v_proj",
              "model.language_model.model.layers.11.self_attn.v_proj",
              "model.language_model.model.layers.5.self_attn.v_proj",
              "model.language_model.model.layers.8.self_attn.v_proj",
              "model.language_model.model.layers.14.self_attn.v_proj",
              "model.language_model.model.layers.11.self_attn.k_proj",
              "model.language_model.model.layers.1.self_attn.v_proj",
              "model.language_model.model.layers.0.self_attn.v_proj",
              "model.language_model.model.layers.21.self_attn.v_proj",
              "model.language_model.model.layers.12.self_attn.v_proj",
              "model.language_model.model.layers.21.self_attn.k_proj",
              "model.language_model.model.layers.9.self_attn.v_proj",
              "model.language_model.model.layers.15.self_attn.v_proj",
              "model.language_model.model.layers.18.self_attn.v_proj",
              "model.language_model.model.layers.12.self_attn.o_proj",
              "model.language_model.model.layers.10.self_attn.o_proj",
              "model.language_model.model.layers.23.mlp.down_proj",
              "model.language_model.model.layers.3.mlp.down_proj",
              "model.language_model.model.layers.22.mlp.up_proj"
            ],
            "budget": 0.05,
            "budget_params": 17891328,
            "kept_params": 16515072,
            "source": "isolated single-layer MAE per param on LIBERO-Long rollout frames",
            "checkpoint": "/workspace/emb_env/checkpoints/LIBERO-Long-Pro"
          },
          "keep_fine": {
            "schema": "embodiq/keep_bf16/1",
            "keep_bf16": [
              "model.language_model.model.layers.4.self_attn.v_proj",
              "model.language_model.model.layers.10.self_attn.v_proj",
              "model.language_model.model.layers.8.self_attn.v_proj",
              "model.language_model.model.layers.10.self_attn.o_proj",
              "model.language_model.model.layers.3.mlp.down_proj",
              "model.language_model.model.layers.23.mlp.down_proj",
              "model.language_model.model.layers.22.mlp.up_proj",
              "model.language_model.model.layers.11.self_attn.k_proj",
              "model.language_model.model.layers.5.self_attn.v_proj",
              "model.language_model.model.layers.0.self_attn.v_proj",
              "model.language_model.model.layers.12.self_attn.v_proj",
              "model.language_model.model.layers.14.self_attn.v_proj",
              "model.language_model.model.layers.11.self_attn.v_proj",
              "model.language_model.model.layers.1.self_attn.v_proj",
              "model.language_model.model.layers.15.self_attn.v_proj",
              "model.language_model.model.layers.21.self_attn.v_proj",
              "model.language_model.model.layers.21.self_attn.k_proj",
              "model.language_model.model.layers.9.self_attn.v_proj",
              "model.language_model.model.layers.18.self_attn.v_proj",
              "model.language_model.model.layers.12.self_attn.o_proj"
            ],
            "budget": 0.05,
            "budget_params": 17891328,
            "kept_params": 16400384,
            "source": "Taylor total+density shortlist, bidirectional replay, interaction on LIBERO-Long rollout frames",
            "checkpoint": "/workspace/emb_env/checkpoints/LIBERO-Long-Pro"
          },
          "fp_drift": {
            "fp_rollout_12steps": {
              "language_model.model.layers.23.self_attn.k_proj": {
                "clip_rate": 3.224008253461129e-05,
                "max_ratio": 1.101010101010101,
                "p99_ratio": 0.6616161616161617,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.4.self_attn.v_proj": {
                "clip_rate": 2.704006922257721e-05,
                "max_ratio": 1.1014492753623188,
                "p99_ratio": 0.5,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.20.self_attn.v_proj": {
                "clip_rate": 2.184005591054313e-05,
                "max_ratio": 1.04375,
                "p99_ratio": 0.54375,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.6.self_attn.v_proj": {
                "clip_rate": 1.97600505857295e-05,
                "max_ratio": 1.08994708994709,
                "p99_ratio": 0.5370370370370371,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.13.self_attn.k_proj": {
                "clip_rate": 1.1440029286474974e-05,
                "max_ratio": 1.0416666666666667,
                "p99_ratio": 0.6527777777777778,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.3.self_attn.o_proj": {
                "clip_rate": 8.617164917085045e-06,
                "max_ratio": 1.162962962962963,
                "p99_ratio": 0.30185185185185187,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.10.mlp.down_proj": {
                "clip_rate": 7.874305872508748e-06,
                "max_ratio": 1.7405405405405405,
                "p99_ratio": 0.13175675675675674,
                "calls": 12,
                "elements": 6730752
              },
              "vision_backbone.featurizer.blocks.19.attn.proj": {
                "clip_rate": 6.703733636653895e-06,
                "max_ratio": 1.0701754385964912,
                "p99_ratio": 0.27923976608187134,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.fused_featurizer.blocks.22.attn.proj": {
                "clip_rate": 6.499113859953704e-06,
                "max_ratio": 1.186046511627907,
                "p99_ratio": 0.29844961240310075,
                "calls": 24,
                "elements": 7077888
              },
              "language_model.model.layers.4.self_attn.k_proj": {
                "clip_rate": 6.240015974440894e-06,
                "max_ratio": 1.0484848484848486,
                "p99_ratio": 0.6757575757575758,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.10.self_attn.k_proj": {
                "clip_rate": 6.240015974440894e-06,
                "max_ratio": 1.0546875,
                "p99_ratio": 0.5078125,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.17.self_attn.v_proj": {
                "clip_rate": 6.240015974440894e-06,
                "max_ratio": 1.072538860103627,
                "p99_ratio": 0.43005181347150256,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.23.self_attn.v_proj": {
                "clip_rate": 5.200013312034079e-06,
                "max_ratio": 1.085561497326203,
                "p99_ratio": 0.5080213903743316,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.23.mlp.gate_proj": {
                "clip_rate": 4.844222927526484e-06,
                "max_ratio": 1.1256038647342994,
                "p99_ratio": 0.3357487922705314,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.5.self_attn.v_proj": {
                "clip_rate": 4.1600106496272634e-06,
                "max_ratio": 1.0482456140350878,
                "p99_ratio": 0.5,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.9.self_attn.k_proj": {
                "clip_rate": 4.1600106496272634e-06,
                "max_ratio": 1.0153061224489797,
                "p99_ratio": 0.5401387117346939,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.15.self_attn.k_proj": {
                "clip_rate": 4.1600106496272634e-06,
                "max_ratio": 1.0255102040816326,
                "p99_ratio": 0.5510204081632653,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.19.self_attn.v_proj": {
                "clip_rate": 4.1600106496272634e-06,
                "max_ratio": 1.0378787878787878,
                "p99_ratio": 0.5606060606060606,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.20.self_attn.k_proj": {
                "clip_rate": 4.1600106496272634e-06,
                "max_ratio": 1.0196078431372548,
                "p99_ratio": 0.5725490196078431,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.11.mlp.down_proj": {
                "clip_rate": 3.5657234139662254e-06,
                "max_ratio": 1.1933333333333334,
                "p99_ratio": 0.16833333333333333,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.19.self_attn.o_proj": {
                "clip_rate": 3.417151605050966e-06,
                "max_ratio": 1.1534653465346534,
                "p99_ratio": 0.21534653465346534,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.7.self_attn.k_proj": {
                "clip_rate": 3.120007987220447e-06,
                "max_ratio": 1.0159574468085106,
                "p99_ratio": 0.4973404255319149,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.8.self_attn.v_proj": {
                "clip_rate": 3.120007987220447e-06,
                "max_ratio": 1.0176991150442478,
                "p99_ratio": 0.47123893805309736,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.9.self_attn.v_proj": {
                "clip_rate": 3.120007987220447e-06,
                "max_ratio": 1.0393700787401574,
                "p99_ratio": 0.4744094488188976,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.11.self_attn.k_proj": {
                "clip_rate": 3.120007987220447e-06,
                "max_ratio": 1.055045871559633,
                "p99_ratio": 0.45122563073394495,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.18.self_attn.k_proj": {
                "clip_rate": 3.120007987220447e-06,
                "max_ratio": 1.020979020979021,
                "p99_ratio": 0.6923076923076923,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.23.self_attn.o_proj": {
                "clip_rate": 2.3771489426441503e-06,
                "max_ratio": 1.0583941605839415,
                "p99_ratio": 0.0843978102189781,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.10.mlp.gate_proj": {
                "clip_rate": 2.216847780393476e-06,
                "max_ratio": 1.2903225806451613,
                "p99_ratio": 0.3087557603686636,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.7.self_attn.o_proj": {
                "clip_rate": 2.0800053248136317e-06,
                "max_ratio": 1.1225490196078431,
                "p99_ratio": 0.30269607843137253,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.8.self_attn.k_proj": {
                "clip_rate": 2.0800053248136317e-06,
                "max_ratio": 1.0046082949308757,
                "p99_ratio": 0.6543778801843319,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.17.self_attn.k_proj": {
                "clip_rate": 2.0800053248136317e-06,
                "max_ratio": 1.0053475935828877,
                "p99_ratio": 0.5748663101604278,
                "calls": 12,
                "elements": 961536
              },
              "vision_backbone.fused_featurizer.blocks.16.attn.proj": {
                "clip_rate": 1.5541359230324073e-06,
                "max_ratio": 1.086734693877551,
                "p99_ratio": 0.40561224489795916,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.featurizer.blocks.14.attn.proj": {
                "clip_rate": 1.403107040229885e-06,
                "max_ratio": 1.0630252100840336,
                "p99_ratio": 0.33403361344537813,
                "calls": 24,
                "elements": 6414336
              },
              "language_model.model.layers.2.self_attn.q_proj": {
                "clip_rate": 1.1885744713220751e-06,
                "max_ratio": 1.082051282051282,
                "p99_ratio": 0.382051282051282,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.4.self_attn.o_proj": {
                "clip_rate": 1.1885744713220751e-06,
                "max_ratio": 1.0294117647058822,
                "p99_ratio": 0.3474264705882353,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.9.self_attn.q_proj": {
                "clip_rate": 1.1885744713220751e-06,
                "max_ratio": 1.065217391304348,
                "p99_ratio": 0.5869565217391305,
                "calls": 12,
                "elements": 6730752
              },
              "vision_backbone.featurizer.blocks.9.attn.proj": {
                "clip_rate": 1.091305475734355e-06,
                "max_ratio": 1.1059602649006623,
                "p99_ratio": 0.29304635761589404,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.fused_featurizer.blocks.16.attn.qkv": {
                "clip_rate": 1.0831856433256172e-06,
                "max_ratio": 1.0360824742268042,
                "p99_ratio": 0.3204735824742268,
                "calls": 24,
                "elements": 21233664
              },
              "language_model.model.layers.11.self_attn.v_proj": {
                "clip_rate": 1.0400026624068159e-06,
                "max_ratio": 1.0112359550561798,
                "p99_ratio": 0.4880179073033708,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.16.self_attn.v_proj": {
                "clip_rate": 1.0400026624068159e-06,
                "max_ratio": 1.0046511627906978,
                "p99_ratio": 0.5255813953488372,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.19.self_attn.k_proj": {
                "clip_rate": 1.0400026624068159e-06,
                "max_ratio": 1.009009009009009,
                "p99_ratio": 0.581081081081081,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.20.self_attn.q_proj": {
                "clip_rate": 1.0400026624068159e-06,
                "max_ratio": 1.0355731225296443,
                "p99_ratio": 0.5335968379446641,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.22.self_attn.o_proj": {
                "clip_rate": 1.0400026624068159e-06,
                "max_ratio": 1.0909090909090908,
                "p99_ratio": 0.3340909090909091,
                "calls": 12,
                "elements": 6730752
              },
              "vision_backbone.featurizer.blocks.3.attn.proj": {
                "clip_rate": 9.3540469348659e-07,
                "max_ratio": 1.4095238095238096,
                "p99_ratio": 0.31666666666666665,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.22.attn.qkv": {
                "clip_rate": 9.3540469348659e-07,
                "max_ratio": 1.015075376884422,
                "p99_ratio": 0.1551507537688442,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.22.mlp.fc2": {
                "clip_rate": 9.3540469348659e-07,
                "max_ratio": 1.023391812865497,
                "p99_ratio": 0.06871345029239766,
                "calls": 24,
                "elements": 6414336
              },
              "language_model.model.layers.9.mlp.down_proj": {
                "clip_rate": 8.914308534915564e-07,
                "max_ratio": 1.0731707317073171,
                "p99_ratio": 0.12271341463414634,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.17.self_attn.q_proj": {
                "clip_rate": 8.914308534915564e-07,
                "max_ratio": 1.0446927374301676,
                "p99_ratio": 0.505586592178771,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.18.self_attn.q_proj": {
                "clip_rate": 8.914308534915564e-07,
                "max_ratio": 1.00990099009901,
                "p99_ratio": 0.5422339108910891,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.19.self_attn.q_proj": {
                "clip_rate": 8.914308534915564e-07,
                "max_ratio": 1.0052631578947369,
                "p99_ratio": 0.631578947368421,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.19.mlp.down_proj": {
                "clip_rate": 8.914308534915564e-07,
                "max_ratio": 1.035294117647059,
                "p99_ratio": 0.10833333333333334,
                "calls": 12,
                "elements": 6730752
              },
              "vision_backbone.fused_featurizer.blocks.4.attn.proj": {
                "clip_rate": 8.477105034722222e-07,
                "max_ratio": 1.0180995475113122,
                "p99_ratio": 0.11199095022624435,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.featurizer.blocks.16.attn.proj": {
                "clip_rate": 7.795039112388251e-07,
                "max_ratio": 1.0315789473684212,
                "p99_ratio": 0.4105263157894737,
                "calls": 24,
                "elements": 6414336
              },
              "language_model.model.layers.8.mlp.down_proj": {
                "clip_rate": 7.42859044576297e-07,
                "max_ratio": 1.108433734939759,
                "p99_ratio": 0.11295180722891567,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.13.mlp.gate_proj": {
                "clip_rate": 7.389492601311586e-07,
                "max_ratio": 1.171806167400881,
                "p99_ratio": 0.28634361233480177,
                "calls": 12,
                "elements": 36538368
              },
              "vision_backbone.fused_featurizer.blocks.18.attn.proj": {
                "clip_rate": 7.064254195601851e-07,
                "max_ratio": 1.030674846625767,
                "p99_ratio": 0.254601226993865,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.19.attn.proj": {
                "clip_rate": 7.064254195601851e-07,
                "max_ratio": 1.0225988700564972,
                "p99_ratio": 0.2612994350282486,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.25.attn.proj": {
                "clip_rate": 7.064254195601851e-07,
                "max_ratio": 1.0571428571428572,
                "p99_ratio": 0.16875,
                "calls": 24,
                "elements": 7077888
              },
              "language_model.model.layers.0.mlp.gate_proj": {
                "clip_rate": 6.294752956672833e-07,
                "max_ratio": 1.4,
                "p99_ratio": 0.3765625,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.0.self_attn.o_proj": {
                "clip_rate": 5.942872356610376e-07,
                "max_ratio": 1.029585798816568,
                "p99_ratio": 0.06841715976331361,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.5.self_attn.o_proj": {
                "clip_rate": 5.942872356610376e-07,
                "max_ratio": 1.0603015075376885,
                "p99_ratio": 0.21105527638190955,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.16.self_attn.o_proj": {
                "clip_rate": 5.942872356610376e-07,
                "max_ratio": 1.0208333333333333,
                "p99_ratio": 0.27734375,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.16.mlp.gate_proj": {
                "clip_rate": 5.747383134353455e-07,
                "max_ratio": 1.0775193798449612,
                "p99_ratio": 0.32558139534883723,
                "calls": 12,
                "elements": 36538368
              },
              "vision_backbone.fused_featurizer.blocks.9.attn.proj": {
                "clip_rate": 5.651403356481481e-07,
                "max_ratio": 1.0416666666666667,
                "p99_ratio": 0.1644345238095238,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.20.attn.proj": {
                "clip_rate": 5.651403356481481e-07,
                "max_ratio": 1.0151515151515151,
                "p99_ratio": 0.2777777777777778,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.22.attn.qkv": {
                "clip_rate": 5.180453076774691e-07,
                "max_ratio": 1.0402010050251256,
                "p99_ratio": 0.2889447236180904,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.23.attn.qkv": {
                "clip_rate": 5.180453076774691e-07,
                "max_ratio": 1.0222222222222221,
                "p99_ratio": 0.26222222222222225,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.featurizer.blocks.1.mlp.fc2": {
                "clip_rate": 4.67702346743295e-07,
                "max_ratio": 1.0132743362831858,
                "p99_ratio": 0.37610619469026546,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.11.attn.proj": {
                "clip_rate": 4.67702346743295e-07,
                "max_ratio": 1.0235294117647058,
                "p99_ratio": 0.24558823529411763,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.19.mlp.fc1": {
                "clip_rate": 4.67702346743295e-07,
                "max_ratio": 1.0413793103448277,
                "p99_ratio": 0.5482758620689655,
                "calls": 24,
                "elements": 25657344
              },
              "language_model.model.layers.17.mlp.down_proj": {
                "clip_rate": 4.457154267457782e-07,
                "max_ratio": 1.0341880341880343,
                "p99_ratio": 0.16452991452991453,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.18.self_attn.o_proj": {
                "clip_rate": 4.457154267457782e-07,
                "max_ratio": 1.1040723981900453,
                "p99_ratio": 0.36425339366515835,
                "calls": 12,
                "elements": 6730752
              },
              "vision_backbone.fused_featurizer.blocks.13.attn.qkv": {
                "clip_rate": 4.238552517361111e-07,
                "max_ratio": 1.0246913580246915,
                "p99_ratio": 0.37962962962962965,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.featurizer.blocks.0.mlp.fc2": {
                "clip_rate": 3.1180156449553003e-07,
                "max_ratio": 1.0202429149797572,
                "p99_ratio": 0.1771255060728745,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.4.attn.qkv": {
                "clip_rate": 3.1180156449553003e-07,
                "max_ratio": 1.0205479452054795,
                "p99_ratio": 0.4417808219178082,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.5.attn.proj": {
                "clip_rate": 3.1180156449553003e-07,
                "max_ratio": 1.0095693779904307,
                "p99_ratio": 0.22727272727272727,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.6.mlp.fc2": {
                "clip_rate": 3.1180156449553003e-07,
                "max_ratio": 1.0042194092827004,
                "p99_ratio": 0.20780590717299577,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.10.attn.qkv": {
                "clip_rate": 3.1180156449553003e-07,
                "max_ratio": 1.0136054421768708,
                "p99_ratio": 0.4557823129251701,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.12.attn.proj": {
                "clip_rate": 3.1180156449553003e-07,
                "max_ratio": 1.019108280254777,
                "p99_ratio": 0.22929936305732485,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.14.attn.qkv": {
                "clip_rate": 3.1180156449553003e-07,
                "max_ratio": 1.0384615384615385,
                "p99_ratio": 0.40544871794871795,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.20.attn.proj": {
                "clip_rate": 3.1180156449553003e-07,
                "max_ratio": 1.0144927536231885,
                "p99_ratio": 0.1793478260869565,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.23.mlp.fc2": {
                "clip_rate": 3.1180156449553003e-07,
                "max_ratio": 1.009090909090909,
                "p99_ratio": 0.1625,
                "calls": 24,
                "elements": 6414336
              },
              "language_model.model.layers.10.mlp.up_proj": {
                "clip_rate": 3.010534022756572e-07,
                "max_ratio": 1.3716216216216217,
                "p99_ratio": 0.30574324324324326,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.10.self_attn.o_proj": {
                "clip_rate": 2.971436178305188e-07,
                "max_ratio": 1.037313432835821,
                "p99_ratio": 0.2294776119402985,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.11.self_attn.o_proj": {
                "clip_rate": 2.971436178305188e-07,
                "max_ratio": 1.0470588235294118,
                "p99_ratio": 0.21911764705882353,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.15.self_attn.o_proj": {
                "clip_rate": 2.971436178305188e-07,
                "max_ratio": 1.0105263157894737,
                "p99_ratio": 0.1493421052631579,
                "calls": 12,
                "elements": 6730752
              },
              "vision_backbone.featurizer.blocks.16.attn.qkv": {
                "clip_rate": 2.5983463707960834e-07,
                "max_ratio": 1.0118343195266273,
                "p99_ratio": 0.3875739644970414,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.22.mlp.fc1": {
                "clip_rate": 2.338511733716475e-07,
                "max_ratio": 1.0434782608695652,
                "p99_ratio": 0.37318840579710144,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.fused_featurizer.blocks.25.mlp.fc1": {
                "clip_rate": 2.2689649163568772e-07,
                "max_ratio": 1.025974025974026,
                "p99_ratio": 0.5487012987012987,
                "calls": 24,
                "elements": 26443776
              },
              "language_model.model.layers.11.mlp.gate_proj": {
                "clip_rate": 2.1894792892775067e-07,
                "max_ratio": 1.0935251798561152,
                "p99_ratio": 0.11780575539568346,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.12.mlp.gate_proj": {
                "clip_rate": 2.1894792892775067e-07,
                "max_ratio": 1.1375,
                "p99_ratio": 0.2,
                "calls": 12,
                "elements": 36538368
              },
              "vision_backbone.featurizer.blocks.21.attn.qkv": {
                "clip_rate": 2.0786770966368668e-07,
                "max_ratio": 1.0353535353535352,
                "p99_ratio": 0.3661616161616162,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.fused_featurizer.blocks.9.attn.qkv": {
                "clip_rate": 1.8838011188271604e-07,
                "max_ratio": 1.0248447204968945,
                "p99_ratio": 0.358695652173913,
                "calls": 24,
                "elements": 21233664
              },
              "language_model.model.layers.1.mlp.up_proj": {
                "clip_rate": 1.64210946695813e-07,
                "max_ratio": 1.045267489711934,
                "p99_ratio": 0.35185185185185186,
                "calls": 12,
                "elements": 36538368
              },
              "vision_backbone.featurizer.blocks.2.mlp.fc2": {
                "clip_rate": 1.5590078224776502e-07,
                "max_ratio": 1.0044444444444445,
                "p99_ratio": 0.008541666666666666,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.3.attn.qkv": {
                "clip_rate": 1.5590078224776502e-07,
                "max_ratio": 1.0140845070422535,
                "p99_ratio": 0.5035211267605634,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.5.mlp.fc2": {
                "clip_rate": 1.5590078224776502e-07,
                "max_ratio": 1.0062893081761006,
                "p99_ratio": 0.1721698113207547,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.6.attn.proj": {
                "clip_rate": 1.5590078224776502e-07,
                "max_ratio": 1.0252525252525253,
                "p99_ratio": 0.33080808080808083,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.7.attn.proj": {
                "clip_rate": 1.5590078224776502e-07,
                "max_ratio": 1.0072992700729928,
                "p99_ratio": 0.3302919708029197,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.22.attn.proj": {
                "clip_rate": 1.5590078224776502e-07,
                "max_ratio": 1.0059880239520957,
                "p99_ratio": 0.16092814371257486,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.23.attn.proj": {
                "clip_rate": 1.5590078224776502e-07,
                "max_ratio": 1.06993006993007,
                "p99_ratio": 0.15734265734265734,
                "calls": 24,
                "elements": 6414336
              },
              "language_model.model.layers.1.self_attn.q_proj": {
                "clip_rate": 1.485718089152594e-07,
                "max_ratio": 1.0065359477124183,
                "p99_ratio": 0.34477124183006536,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.7.mlp.down_proj": {
                "clip_rate": 1.485718089152594e-07,
                "max_ratio": 1.004739336492891,
                "p99_ratio": 0.1943127962085308,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.9.self_attn.o_proj": {
                "clip_rate": 1.485718089152594e-07,
                "max_ratio": 1.0129310344827587,
                "p99_ratio": 0.35560344827586204,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.11.self_attn.q_proj": {
                "clip_rate": 1.485718089152594e-07,
                "max_ratio": 1.0217391304347827,
                "p99_ratio": 0.3822463768115942,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.12.mlp.down_proj": {
                "clip_rate": 1.485718089152594e-07,
                "max_ratio": 1.0068493150684932,
                "p99_ratio": 0.1558219178082192,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.15.mlp.down_proj": {
                "clip_rate": 1.485718089152594e-07,
                "max_ratio": 1.0797546012269938,
                "p99_ratio": 0.16947852760736196,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.23.self_attn.q_proj": {
                "clip_rate": 1.485718089152594e-07,
                "max_ratio": 1.00625,
                "p99_ratio": 0.3078125,
                "calls": 12,
                "elements": 6730752
              },
              "vision_backbone.fused_featurizer.blocks.5.attn.proj": {
                "clip_rate": 1.4128508391203703e-07,
                "max_ratio": 1.0236220472440944,
                "p99_ratio": 0.1968503937007874,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.12.attn.proj": {
                "clip_rate": 1.4128508391203703e-07,
                "max_ratio": 1.0155038759689923,
                "p99_ratio": 0.27325581395348836,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.featurizer.blocks.0.mlp.fc1": {
                "clip_rate": 1.1692558668582375e-07,
                "max_ratio": 1.0064102564102564,
                "p99_ratio": 0.20673076923076922,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.11.mlp.fc1": {
                "clip_rate": 1.1692558668582375e-07,
                "max_ratio": 1.0573770491803278,
                "p99_ratio": 0.48975409836065575,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.20.mlp.fc1": {
                "clip_rate": 1.1692558668582375e-07,
                "max_ratio": 1.0138888888888888,
                "p99_ratio": 0.7013888888888888,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.fused_featurizer.blocks.26.mlp.fc1": {
                "clip_rate": 1.1344824581784386e-07,
                "max_ratio": 1.069767441860465,
                "p99_ratio": 0.5155038759689923,
                "calls": 24,
                "elements": 26443776
              },
              "language_model.model.layers.21.mlp.up_proj": {
                "clip_rate": 1.0947396446387534e-07,
                "max_ratio": 1.0735294117647058,
                "p99_ratio": 0.061887254901960786,
                "calls": 12,
                "elements": 36538368
              },
              "vision_backbone.featurizer.blocks.2.attn.qkv": {
                "clip_rate": 1.0393385483184334e-07,
                "max_ratio": 1.0158730158730158,
                "p99_ratio": 0.3869047619047619,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.9.attn.qkv": {
                "clip_rate": 1.0393385483184334e-07,
                "max_ratio": 1.015228426395939,
                "p99_ratio": 0.39847715736040606,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.19.attn.qkv": {
                "clip_rate": 1.0393385483184334e-07,
                "max_ratio": 1.0061349693251533,
                "p99_ratio": 0.4263803680981595,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.fused_featurizer.blocks.1.attn.qkv": {
                "clip_rate": 9.419005594135802e-08,
                "max_ratio": 1.008888888888889,
                "p99_ratio": 0.6177777777777778,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.25.attn.qkv": {
                "clip_rate": 9.419005594135802e-08,
                "max_ratio": 1.0046511627906978,
                "p99_ratio": 0.2627906976744186,
                "calls": 24,
                "elements": 21233664
              },
              "language_model.model.layers.7.mlp.gate_proj": {
                "clip_rate": 8.21054733479065e-08,
                "max_ratio": 1.0896226415094339,
                "p99_ratio": 0.3584905660377358,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.8.mlp.up_proj": {
                "clip_rate": 8.21054733479065e-08,
                "max_ratio": 1.0253164556962024,
                "p99_ratio": 0.2674050632911392,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.9.mlp.gate_proj": {
                "clip_rate": 8.21054733479065e-08,
                "max_ratio": 1.070754716981132,
                "p99_ratio": 0.30660377358490565,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.11.mlp.up_proj": {
                "clip_rate": 8.21054733479065e-08,
                "max_ratio": 1.025,
                "p99_ratio": 0.24625,
                "calls": 12,
                "elements": 36538368
              },
              "vision_backbone.featurizer.blocks.14.mlp.fc1": {
                "clip_rate": 7.795039112388251e-08,
                "max_ratio": 1.0075187969924813,
                "p99_ratio": 0.2593984962406015,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.fused_featurizer.blocks.12.mlp.fc1": {
                "clip_rate": 7.563216387856258e-08,
                "max_ratio": 1.0483870967741935,
                "p99_ratio": 0.592741935483871,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.16.mlp.fc1": {
                "clip_rate": 7.563216387856258e-08,
                "max_ratio": 1.0335195530726258,
                "p99_ratio": 0.3365921787709497,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.17.mlp.fc1": {
                "clip_rate": 7.563216387856258e-08,
                "max_ratio": 1.0048076923076923,
                "p99_ratio": 0.22596153846153846,
                "calls": 24,
                "elements": 26443776
              },
              "language_model.model.layers.8.mlp.gate_proj": {
                "clip_rate": 5.473698223193767e-08,
                "max_ratio": 1.0469483568075117,
                "p99_ratio": 0.3380281690140845,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.13.mlp.up_proj": {
                "clip_rate": 5.473698223193767e-08,
                "max_ratio": 1.0432432432432432,
                "p99_ratio": 0.27702702702702703,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.14.mlp.up_proj": {
                "clip_rate": 5.473698223193767e-08,
                "max_ratio": 1.064102564102564,
                "p99_ratio": 0.32211538461538464,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.19.mlp.up_proj": {
                "clip_rate": 5.473698223193767e-08,
                "max_ratio": 1.0095693779904307,
                "p99_ratio": 0.4043062200956938,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.21.mlp.gate_proj": {
                "clip_rate": 5.473698223193767e-08,
                "max_ratio": 1.0617283950617284,
                "p99_ratio": 0.09683641975308642,
                "calls": 12,
                "elements": 36538368
              },
              "vision_backbone.featurizer.blocks.13.attn.qkv": {
                "clip_rate": 5.196692741592167e-08,
                "max_ratio": 1.006993006993007,
                "p99_ratio": 0.46153846153846156,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.15.attn.qkv": {
                "clip_rate": 5.196692741592167e-08,
                "max_ratio": 1.0068493150684932,
                "p99_ratio": 0.4075342465753425,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.18.attn.qkv": {
                "clip_rate": 5.196692741592167e-08,
                "max_ratio": 1.0054347826086956,
                "p99_ratio": 0.3220108695652174,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.fused_featurizer.blocks.2.attn.qkv": {
                "clip_rate": 4.709502797067901e-08,
                "max_ratio": 1.0148148148148148,
                "p99_ratio": 0.45925925925925926,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.10.attn.qkv": {
                "clip_rate": 4.709502797067901e-08,
                "max_ratio": 1.005813953488372,
                "p99_ratio": 0.3444767441860465,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.17.attn.qkv": {
                "clip_rate": 4.709502797067901e-08,
                "max_ratio": 1.0052631578947369,
                "p99_ratio": 0.3118421052631579,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.19.attn.qkv": {
                "clip_rate": 4.709502797067901e-08,
                "max_ratio": 1.0047619047619047,
                "p99_ratio": 0.2773809523809524,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.featurizer.blocks.1.mlp.fc1": {
                "clip_rate": 3.8975195561941254e-08,
                "max_ratio": 1.0213675213675213,
                "p99_ratio": 0.35683760683760685,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.2.mlp.fc1": {
                "clip_rate": 3.8975195561941254e-08,
                "max_ratio": 1.0045871559633028,
                "p99_ratio": 0.053325688073394495,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.7.mlp.fc1": {
                "clip_rate": 3.8975195561941254e-08,
                "max_ratio": 1.00418410041841,
                "p99_ratio": 0.41422594142259417,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.21.mlp.fc1": {
                "clip_rate": 3.8975195561941254e-08,
                "max_ratio": 1.0077519379844961,
                "p99_ratio": 0.6976744186046512,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.fused_featurizer.blocks.7.mlp.fc1": {
                "clip_rate": 3.781608193928129e-08,
                "max_ratio": 1.0294117647058822,
                "p99_ratio": 0.6617647058823529,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.13.mlp.fc1": {
                "clip_rate": 3.781608193928129e-08,
                "max_ratio": 1.0043290043290043,
                "p99_ratio": 0.5974025974025974,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.15.mlp.fc1": {
                "clip_rate": 3.781608193928129e-08,
                "max_ratio": 1.0044444444444445,
                "p99_ratio": 0.41333333333333333,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.20.mlp.fc1": {
                "clip_rate": 3.781608193928129e-08,
                "max_ratio": 1.0071428571428571,
                "p99_ratio": 0.7357142857142858,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.22.mlp.fc1": {
                "clip_rate": 3.781608193928129e-08,
                "max_ratio": 1.0045045045045045,
                "p99_ratio": 0.7387387387387387,
                "calls": 24,
                "elements": 26443776
              },
              "language_model.model.layers.4.mlp.gate_proj": {
                "clip_rate": 2.7368491115968834e-08,
                "max_ratio": 1.006060606060606,
                "p99_ratio": 0.28484848484848485,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.12.mlp.up_proj": {
                "clip_rate": 2.7368491115968834e-08,
                "max_ratio": 1.0377358490566038,
                "p99_ratio": 0.30974842767295596,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.18.mlp.gate_proj": {
                "clip_rate": 2.7368491115968834e-08,
                "max_ratio": 1.069767441860465,
                "p99_ratio": 0.28924418604651164,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.18.mlp.up_proj": {
                "clip_rate": 2.7368491115968834e-08,
                "max_ratio": 1.0046728971962617,
                "p99_ratio": 0.3411214953271028,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.22.mlp.gate_proj": {
                "clip_rate": 2.7368491115968834e-08,
                "max_ratio": 1.0122950819672132,
                "p99_ratio": 0.2346311475409836,
                "calls": 12,
                "elements": 36538368
              },
              "vision_backbone.featurizer.blocks.0.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.15207373271889402,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.0.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.34285714285714286,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.1.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.576271186440678,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.1.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.37130801687763715,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.2.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2025,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.3.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.43351063829787234,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.3.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.11016949152542373,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.4.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3548951048951049,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.4.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.55,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.4.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2088477366255144,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.5.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3979591836734694,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.5.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.25,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.6.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.32320441988950277,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.6.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.44893617021276594,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.7.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3835978835978836,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.7.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.19655797101449277,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.8.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4046576433121019,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.8.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.32679738562091504,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.8.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.41598360655737704,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.8.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.24142156862745098,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.9.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.211,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.9.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4080188679245283,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.10.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.22727272727272727,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.10.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.08125,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.10.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.07191780821917808,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.11.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3954802259887006,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.11.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.17061611374407584,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.12.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.38782051282051283,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.12.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.45108695652173914,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.12.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.10596026490066225,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.13.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.28040540540540543,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.13.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5204918032786885,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.13.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.15491452991452992,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.14.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.13231981981981983,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.15.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.36813186813186816,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.15.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.34438775510204084,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.15.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.12555803571428573,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.16.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2482638888888889,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.16.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.16893939393939394,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.17.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.37801204819277107,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.17.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2664233576642336,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.17.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5036231884057971,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.17.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.150625,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.18.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.19927536231884058,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.18.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.6024096385542169,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.featurizer.blocks.18.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.1019467213114754,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.19.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.13945578231292516,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.20.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.38207547169811323,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.20.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.23039215686274508,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.21.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.1506849315068493,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.21.mlp.fc2": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.08314977973568281,
                "calls": 24,
                "elements": 6414336
              },
              "vision_backbone.featurizer.blocks.23.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3743718592964824,
                "calls": 24,
                "elements": 19243008
              },
              "vision_backbone.featurizer.blocks.23.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5551470588235294,
                "calls": 24,
                "elements": 25657344
              },
              "vision_backbone.fused_featurizer.blocks.0.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.7272727272727273,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.0.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.25,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.0.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5662983425414365,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.1.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.23417721518987342,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.1.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.678082191780822,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.2.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.32786885245901637,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.2.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5269230769230769,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.3.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3808139534883721,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.3.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.26879699248120303,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.3.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5714285714285714,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.4.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3163841807909605,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.4.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.6059322033898306,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.5.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.34770114942528735,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.5.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5875,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.6.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3580645161290323,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.6.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.1544943820224719,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.6.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.549618320610687,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.7.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.32661290322580644,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.7.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.1600877192982456,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.8.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4452054794520548,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.8.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2005813953488372,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.8.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5844748858447488,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.9.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5635593220338984,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.10.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2361111111111111,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.10.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5654008438818565,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.11.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3146551724137931,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.11.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.19270833333333334,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.11.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5122448979591837,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.12.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3706896551724138,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.13.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3803191489361702,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.14.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3401639344262295,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.14.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2754777070063694,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.14.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5862068965517241,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.15.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.324585635359116,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.15.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.30974842767295596,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.17.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.1911231884057971,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.18.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.26674641148325356,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.18.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.689873417721519,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.19.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.683982683982684,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.20.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2794811320754717,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.21.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2779069767441861,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.21.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2683189655172414,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.21.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.7230769230769231,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.23.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2789473684210526,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.23.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.6805555555555556,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.24.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.31746031746031744,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.24.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.18189102564102563,
                "calls": 24,
                "elements": 7077888
              },
              "vision_backbone.fused_featurizer.blocks.24.mlp.fc1": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.6830065359477124,
                "calls": 24,
                "elements": 26443776
              },
              "vision_backbone.fused_featurizer.blocks.26.attn.qkv": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.40037593984962405,
                "calls": 24,
                "elements": 21233664
              },
              "vision_backbone.fused_featurizer.blocks.26.attn.proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2921511627906977,
                "calls": 24,
                "elements": 7077888
              },
              "language_model.model.layers.0.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.425,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.0.self_attn.k_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.9538461538461539,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.0.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2955665024630542,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.0.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.21835443037974683,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.0.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.03860294117647059,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.1.self_attn.k_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.6,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.1.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.35714285714285715,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.1.self_attn.o_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.11358173076923077,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.1.mlp.gate_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.30708661417322836,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.1.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.09147727272727273,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.2.self_attn.k_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.7349397590361446,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.2.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.42378048780487804,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.2.self_attn.o_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.11498091603053436,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.2.mlp.gate_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.15019762845849802,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.2.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.023716517857142856,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.2.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.0013148991141732284,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.3.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4959183673469388,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.3.self_attn.k_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5577889447236181,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.3.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4669421487603306,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.3.mlp.gate_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.04994158878504673,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.3.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.024728260869565217,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.3.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.00019869453463203463,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.4.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4649122807017544,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.4.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.36507936507936506,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.4.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.11122047244094488,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.5.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.598314606741573,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.5.self_attn.k_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5613636363636364,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.5.mlp.gate_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.46598639455782315,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.5.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.19477911646586346,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.5.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.027019650655021835,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.6.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.6590909090909091,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.6.self_attn.k_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.45260663507109006,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.6.self_attn.o_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.26993865030674846,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.6.mlp.gate_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3578199052132701,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.6.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2226190476190476,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.6.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.21641791044776118,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.7.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.6824644549763034,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.7.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.45219123505976094,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.7.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.21378504672897197,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.8.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4358108108108108,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.8.self_attn.o_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.19893617021276597,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.9.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2037914691943128,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.10.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5209424083769634,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.10.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3907103825136612,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.12.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4035532994923858,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.12.self_attn.k_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5555555555555556,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.12.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.47586206896551725,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.12.self_attn.o_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2523041474654378,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.13.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.6101190476190477,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.13.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4726027397260274,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.13.self_attn.o_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.20418326693227093,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.13.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.201171875,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.14.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5862068965517241,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.14.self_attn.k_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5935828877005348,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.14.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4176470588235294,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.14.self_attn.o_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.19205298013245034,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.14.mlp.gate_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2823275862068966,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.14.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.1487771739130435,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.15.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5906735751295337,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.15.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4298245614035088,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.15.mlp.gate_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.15.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2534562211981567,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.16.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4731182795698925,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.16.self_attn.k_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.510752688172043,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.16.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3463687150837989,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.16.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.21677215189873417,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.17.self_attn.o_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.23333333333333334,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.17.mlp.gate_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.32571428571428573,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.17.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3263888888888889,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.18.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.42010309278350516,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.18.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.09415584415584416,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.19.mlp.gate_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.17616959064327486,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.20.self_attn.o_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2107843137254902,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.20.mlp.gate_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3514285714285714,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.20.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.13913690476190477,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.20.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.08716216216216216,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.21.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.602510460251046,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.21.self_attn.k_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.6717948717948717,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.21.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.48660714285714285,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.21.self_attn.o_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2829861111111111,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.21.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.0056300607287449395,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.22.self_attn.q_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.45,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.22.self_attn.k_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.5700636942675159,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.22.self_attn.v_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.4790697674418605,
                "calls": 12,
                "elements": 961536
              },
              "language_model.model.layers.22.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.3200636942675159,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.22.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.07063008130081301,
                "calls": 12,
                "elements": 6730752
              },
              "language_model.model.layers.23.mlp.up_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.2881944444444444,
                "calls": 12,
                "elements": 36538368
              },
              "language_model.model.layers.23.mlp.down_proj": {
                "clip_rate": 0.0,
                "max_ratio": 1.0,
                "p99_ratio": 0.05630165289256198,
                "calls": 12,
                "elements": 6730752
              }
            }
          },
          "closed_loop": {
            "fp16": {
              "steps": 12,
              "done": false
            },
            "rtn_w4": {
              "steps": 12,
              "done": false
            }
          },
          "methods": {
            "rtn": {
              "drift": {
                "rtn_rollout_12steps": {
                  "language_model.model.layers.23.self_attn.k_proj": {
                    "clip_rate": 7.280018636847711e-05,
                    "max_ratio": 1.1414141414141414,
                    "p99_ratio": 0.6565656565656566,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.4.self_attn.v_proj": {
                    "clip_rate": 3.432008785942492e-05,
                    "max_ratio": 1.1304347826086956,
                    "p99_ratio": 0.5,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.5.self_attn.o_proj": {
                    "clip_rate": 2.5851494751255136e-05,
                    "max_ratio": 1.1557788944723617,
                    "p99_ratio": 0.21231155778894473,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.20.self_attn.v_proj": {
                    "clip_rate": 1.5600039936102236e-05,
                    "max_ratio": 1.08125,
                    "p99_ratio": 0.540625,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.18.self_attn.k_proj": {
                    "clip_rate": 1.4560037273695421e-05,
                    "max_ratio": 1.062937062937063,
                    "p99_ratio": 0.7027972027972028,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.21.self_attn.k_proj": {
                    "clip_rate": 1.3520034611288605e-05,
                    "max_ratio": 1.035897435897436,
                    "p99_ratio": 0.676923076923077,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.8.self_attn.k_proj": {
                    "clip_rate": 1.1440029286474974e-05,
                    "max_ratio": 1.0046082949308757,
                    "p99_ratio": 0.6543778801843319,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.8.self_attn.v_proj": {
                    "clip_rate": 1.1440029286474974e-05,
                    "max_ratio": 1.0309734513274336,
                    "p99_ratio": 0.4668141592920354,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.10.self_attn.k_proj": {
                    "clip_rate": 1.1440029286474974e-05,
                    "max_ratio": 1.046875,
                    "p99_ratio": 0.5078125,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.13.self_attn.k_proj": {
                    "clip_rate": 1.0400026624068158e-05,
                    "max_ratio": 1.0277777777777777,
                    "p99_ratio": 0.6449110243055556,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.15.self_attn.k_proj": {
                    "clip_rate": 1.0400026624068158e-05,
                    "max_ratio": 1.0408163265306123,
                    "p99_ratio": 0.5561224489795918,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.19.self_attn.q_proj": {
                    "clip_rate": 9.657167579491861e-06,
                    "max_ratio": 1.0263157894736843,
                    "p99_ratio": 0.6342105263157894,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.6.self_attn.v_proj": {
                    "clip_rate": 9.360023961661341e-06,
                    "max_ratio": 1.0582010582010581,
                    "p99_ratio": 0.5343915343915344,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.10.mlp.down_proj": {
                    "clip_rate": 8.617164917085045e-06,
                    "max_ratio": 1.5675675675675675,
                    "p99_ratio": 0.13513513513513514,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.19.self_attn.k_proj": {
                    "clip_rate": 8.320021299254527e-06,
                    "max_ratio": 1.0315315315315314,
                    "p99_ratio": 0.581081081081081,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.19.self_attn.v_proj": {
                    "clip_rate": 7.280018636847711e-06,
                    "max_ratio": 1.0606060606060606,
                    "p99_ratio": 0.5871212121212122,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.9.self_attn.k_proj": {
                    "clip_rate": 6.240015974440894e-06,
                    "max_ratio": 1.010204081632653,
                    "p99_ratio": 0.5503427933673469,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.9.self_attn.v_proj": {
                    "clip_rate": 6.240015974440894e-06,
                    "max_ratio": 1.062992125984252,
                    "p99_ratio": 0.48031496062992124,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.23.self_attn.v_proj": {
                    "clip_rate": 6.240015974440894e-06,
                    "max_ratio": 1.0802139037433156,
                    "p99_ratio": 0.5080213903743316,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.3.self_attn.k_proj": {
                    "clip_rate": 5.200013312034079e-06,
                    "max_ratio": 1.0050251256281406,
                    "p99_ratio": 0.5621466708542714,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.5.self_attn.v_proj": {
                    "clip_rate": 5.200013312034079e-06,
                    "max_ratio": 1.0570175438596492,
                    "p99_ratio": 0.5,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.7.self_attn.o_proj": {
                    "clip_rate": 5.051441503118819e-06,
                    "max_ratio": 1.2205882352941178,
                    "p99_ratio": 0.3112745098039216,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.3.self_attn.o_proj": {
                    "clip_rate": 4.90286969420356e-06,
                    "max_ratio": 1.1185185185185185,
                    "p99_ratio": 0.29814814814814816,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.0.self_attn.o_proj": {
                    "clip_rate": 4.754297885288301e-06,
                    "max_ratio": 1.0650887573964498,
                    "p99_ratio": 0.06989644970414201,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.4.self_attn.k_proj": {
                    "clip_rate": 4.1600106496272634e-06,
                    "max_ratio": 1.0424242424242425,
                    "p99_ratio": 0.6787878787878788,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.7.self_attn.k_proj": {
                    "clip_rate": 3.120007987220447e-06,
                    "max_ratio": 1.0106382978723405,
                    "p99_ratio": 0.5,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.14.self_attn.k_proj": {
                    "clip_rate": 3.120007987220447e-06,
                    "max_ratio": 1.0053475935828877,
                    "p99_ratio": 0.5962566844919787,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.20.self_attn.k_proj": {
                    "clip_rate": 3.120007987220447e-06,
                    "max_ratio": 1.003921568627451,
                    "p99_ratio": 0.5725490196078431,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.21.self_attn.o_proj": {
                    "clip_rate": 2.971436178305188e-06,
                    "max_ratio": 1.1180555555555556,
                    "p99_ratio": 0.2847222222222222,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.8.self_attn.o_proj": {
                    "clip_rate": 2.6742925604746693e-06,
                    "max_ratio": 1.0468085106382978,
                    "p99_ratio": 0.20425531914893616,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.10.self_attn.o_proj": {
                    "clip_rate": 2.6742925604746693e-06,
                    "max_ratio": 1.1343283582089552,
                    "p99_ratio": 0.23414179104477612,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.11.mlp.down_proj": {
                    "clip_rate": 2.5257207515594096e-06,
                    "max_ratio": 1.1933333333333334,
                    "p99_ratio": 0.17333333333333334,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.11.self_attn.v_proj": {
                    "clip_rate": 2.0800053248136317e-06,
                    "max_ratio": 1.0112359550561798,
                    "p99_ratio": 0.49157303370786515,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.20.self_attn.q_proj": {
                    "clip_rate": 2.0800053248136317e-06,
                    "max_ratio": 1.098814229249012,
                    "p99_ratio": 0.5375494071146245,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.16.mlp.gate_proj": {
                    "clip_rate": 1.997899851465725e-06,
                    "max_ratio": 1.1007751937984496,
                    "p99_ratio": 0.3333333333333333,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.12.mlp.down_proj": {
                    "clip_rate": 1.931433515898372e-06,
                    "max_ratio": 1.0753424657534247,
                    "p99_ratio": 0.15924657534246575,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.2.self_attn.q_proj": {
                    "clip_rate": 1.7828617069831127e-06,
                    "max_ratio": 1.117948717948718,
                    "p99_ratio": 0.38461538461538464,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.9.mlp.down_proj": {
                    "clip_rate": 1.7828617069831127e-06,
                    "max_ratio": 1.1219512195121952,
                    "p99_ratio": 0.12576219512195122,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.12.self_attn.q_proj": {
                    "clip_rate": 1.7828617069831127e-06,
                    "max_ratio": 1.0050761421319796,
                    "p99_ratio": 0.4086294416243655,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.21.mlp.down_proj": {
                    "clip_rate": 1.7828617069831127e-06,
                    "max_ratio": 1.0445344129554657,
                    "p99_ratio": 0.005598431174089069,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.22.mlp.down_proj": {
                    "clip_rate": 1.7828617069831127e-06,
                    "max_ratio": 1.0040650406504066,
                    "p99_ratio": 0.06859756097560976,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.13.self_attn.q_proj": {
                    "clip_rate": 1.485718089152594e-06,
                    "max_ratio": 1.0416666666666667,
                    "p99_ratio": 0.6160714285714286,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.19.self_attn.o_proj": {
                    "clip_rate": 1.485718089152594e-06,
                    "max_ratio": 1.0495049504950495,
                    "p99_ratio": 0.22896039603960397,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.10.mlp.gate_proj": {
                    "clip_rate": 1.3957930469144106e-06,
                    "max_ratio": 1.152073732718894,
                    "p99_ratio": 0.31797235023041476,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.8.mlp.down_proj": {
                    "clip_rate": 1.3371462802373346e-06,
                    "max_ratio": 1.1144578313253013,
                    "p99_ratio": 0.1144578313253012,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.18.self_attn.o_proj": {
                    "clip_rate": 1.3371462802373346e-06,
                    "max_ratio": 1.085972850678733,
                    "p99_ratio": 0.3755656108597285,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.15.self_attn.q_proj": {
                    "clip_rate": 1.1885744713220751e-06,
                    "max_ratio": 1.005181347150259,
                    "p99_ratio": 0.5882448186528497,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.17.self_attn.q_proj": {
                    "clip_rate": 1.1885744713220751e-06,
                    "max_ratio": 1.0782122905027933,
                    "p99_ratio": 0.5139664804469274,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.1.self_attn.v_proj": {
                    "clip_rate": 1.0400026624068159e-06,
                    "max_ratio": 1.0043290043290043,
                    "p99_ratio": 0.3593073593073593,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.3.self_attn.v_proj": {
                    "clip_rate": 1.0400026624068159e-06,
                    "max_ratio": 1.0082644628099173,
                    "p99_ratio": 0.4690082644628099,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.6.self_attn.q_proj": {
                    "clip_rate": 1.0400026624068159e-06,
                    "max_ratio": 1.0075757575757576,
                    "p99_ratio": 0.6628787878787878,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.6.self_attn.o_proj": {
                    "clip_rate": 1.0400026624068159e-06,
                    "max_ratio": 1.0368098159509203,
                    "p99_ratio": 0.27607361963190186,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.10.self_attn.v_proj": {
                    "clip_rate": 1.0400026624068159e-06,
                    "max_ratio": 1.010928961748634,
                    "p99_ratio": 0.3907103825136612,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.11.self_attn.k_proj": {
                    "clip_rate": 1.0400026624068159e-06,
                    "max_ratio": 1.0045871559633028,
                    "p99_ratio": 0.4581063646788991,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.11.self_attn.o_proj": {
                    "clip_rate": 1.0400026624068159e-06,
                    "max_ratio": 1.0705882352941176,
                    "p99_ratio": 0.2235294117647059,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.16.self_attn.v_proj": {
                    "clip_rate": 1.0400026624068159e-06,
                    "max_ratio": 1.013953488372093,
                    "p99_ratio": 0.5279069767441861,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.17.self_attn.v_proj": {
                    "clip_rate": 1.0400026624068159e-06,
                    "max_ratio": 1.0207253886010363,
                    "p99_ratio": 0.4378238341968912,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.21.self_attn.v_proj": {
                    "clip_rate": 1.0400026624068159e-06,
                    "max_ratio": 1.0044642857142858,
                    "p99_ratio": 0.49107142857142855,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.22.self_attn.v_proj": {
                    "clip_rate": 1.0400026624068159e-06,
                    "max_ratio": 1.0325581395348837,
                    "p99_ratio": 0.4790697674418605,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.23.self_attn.o_proj": {
                    "clip_rate": 1.0400026624068159e-06,
                    "max_ratio": 1.0583941605839415,
                    "p99_ratio": 0.08622262773722628,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.4.self_attn.o_proj": {
                    "clip_rate": 8.914308534915564e-07,
                    "max_ratio": 1.1102941176470589,
                    "p99_ratio": 0.375,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.17.self_attn.o_proj": {
                    "clip_rate": 8.914308534915564e-07,
                    "max_ratio": 1.1866666666666668,
                    "p99_ratio": 0.23333333333333334,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.13.mlp.gate_proj": {
                    "clip_rate": 7.936862423630962e-07,
                    "max_ratio": 1.2422907488986785,
                    "p99_ratio": 0.28854625550660795,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.6.mlp.down_proj": {
                    "clip_rate": 7.42859044576297e-07,
                    "max_ratio": 1.0248756218905473,
                    "p99_ratio": 0.22512437810945274,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.15.self_attn.o_proj": {
                    "clip_rate": 7.42859044576297e-07,
                    "max_ratio": 1.1105263157894736,
                    "p99_ratio": 0.15723684210526315,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.22.self_attn.o_proj": {
                    "clip_rate": 7.42859044576297e-07,
                    "max_ratio": 1.1045454545454545,
                    "p99_ratio": 0.32954545454545453,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.22.mlp.gate_proj": {
                    "clip_rate": 6.294752956672833e-07,
                    "max_ratio": 1.1065573770491803,
                    "p99_ratio": 0.23770491803278687,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.7.mlp.down_proj": {
                    "clip_rate": 5.942872356610376e-07,
                    "max_ratio": 1.0710900473933649,
                    "p99_ratio": 0.20023696682464456,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.18.self_attn.q_proj": {
                    "clip_rate": 4.457154267457782e-07,
                    "max_ratio": 1.004950495049505,
                    "p99_ratio": 0.551980198019802,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.18.mlp.down_proj": {
                    "clip_rate": 4.457154267457782e-07,
                    "max_ratio": 1.025974025974026,
                    "p99_ratio": 0.09848484848484848,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.1.mlp.up_proj": {
                    "clip_rate": 4.1052736673953254e-07,
                    "max_ratio": 1.0246913580246915,
                    "p99_ratio": 0.35185185185185186,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.6.mlp.gate_proj": {
                    "clip_rate": 4.1052736673953254e-07,
                    "max_ratio": 1.018957345971564,
                    "p99_ratio": 0.36729857819905215,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.10.mlp.up_proj": {
                    "clip_rate": 3.831588756235637e-07,
                    "max_ratio": 1.1824324324324325,
                    "p99_ratio": 0.3125,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.0.mlp.gate_proj": {
                    "clip_rate": 3.28421893391626e-07,
                    "max_ratio": 1.2125,
                    "p99_ratio": 0.378125,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.1.self_attn.q_proj": {
                    "clip_rate": 2.971436178305188e-07,
                    "max_ratio": 1.026143790849673,
                    "p99_ratio": 0.3480392156862745,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.4.self_attn.q_proj": {
                    "clip_rate": 2.971436178305188e-07,
                    "max_ratio": 1.0058479532163742,
                    "p99_ratio": 0.4619883040935672,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.23.mlp.gate_proj": {
                    "clip_rate": 2.4631642004371953e-07,
                    "max_ratio": 1.0144927536231885,
                    "p99_ratio": 0.3357487922705314,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.9.mlp.gate_proj": {
                    "clip_rate": 1.9157943781178184e-07,
                    "max_ratio": 1.070754716981132,
                    "p99_ratio": 0.3089622641509434,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.11.mlp.gate_proj": {
                    "clip_rate": 1.9157943781178184e-07,
                    "max_ratio": 1.0863309352517985,
                    "p99_ratio": 0.11780575539568346,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.21.mlp.up_proj": {
                    "clip_rate": 1.9157943781178184e-07,
                    "max_ratio": 1.0343137254901962,
                    "p99_ratio": 0.0625,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.8.mlp.gate_proj": {
                    "clip_rate": 1.64210946695813e-07,
                    "max_ratio": 1.0328638497652582,
                    "p99_ratio": 0.3427230046948357,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.12.mlp.gate_proj": {
                    "clip_rate": 1.64210946695813e-07,
                    "max_ratio": 1.08125,
                    "p99_ratio": 0.203125,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.9.self_attn.q_proj": {
                    "clip_rate": 1.485718089152594e-07,
                    "max_ratio": 1.008695652173913,
                    "p99_ratio": 0.5869565217391305,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.15.mlp.down_proj": {
                    "clip_rate": 1.485718089152594e-07,
                    "max_ratio": 1.01840490797546,
                    "p99_ratio": 0.17638036809815952,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.16.mlp.down_proj": {
                    "clip_rate": 1.485718089152594e-07,
                    "max_ratio": 1.0253164556962024,
                    "p99_ratio": 0.2231012658227848,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.20.mlp.down_proj": {
                    "clip_rate": 1.485718089152594e-07,
                    "max_ratio": 1.0108108108108107,
                    "p99_ratio": 0.09054054054054055,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.20.mlp.gate_proj": {
                    "clip_rate": 1.3684245557984417e-07,
                    "max_ratio": 1.0342857142857143,
                    "p99_ratio": 0.35285714285714287,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.21.mlp.gate_proj": {
                    "clip_rate": 1.3684245557984417e-07,
                    "max_ratio": 1.1049382716049383,
                    "p99_ratio": 0.09722222222222222,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.4.mlp.gate_proj": {
                    "clip_rate": 1.0947396446387534e-07,
                    "max_ratio": 1.0666666666666667,
                    "p99_ratio": 0.2863636363636364,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.7.mlp.gate_proj": {
                    "clip_rate": 8.21054733479065e-08,
                    "max_ratio": 1.0660377358490567,
                    "p99_ratio": 0.36556603773584906,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.19.mlp.up_proj": {
                    "clip_rate": 8.21054733479065e-08,
                    "max_ratio": 1.0334928229665072,
                    "p99_ratio": 0.41148325358851673,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.1.mlp.gate_proj": {
                    "clip_rate": 5.473698223193767e-08,
                    "max_ratio": 1.031496062992126,
                    "p99_ratio": 0.30708661417322836,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.5.mlp.gate_proj": {
                    "clip_rate": 5.473698223193767e-08,
                    "max_ratio": 1.0204081632653061,
                    "p99_ratio": 0.47278911564625853,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.4.mlp.up_proj": {
                    "clip_rate": 2.7368491115968834e-08,
                    "max_ratio": 1.003968253968254,
                    "p99_ratio": 0.36904761904761907,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.6.mlp.up_proj": {
                    "clip_rate": 2.7368491115968834e-08,
                    "max_ratio": 1.0142857142857142,
                    "p99_ratio": 0.22857142857142856,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.11.mlp.up_proj": {
                    "clip_rate": 2.7368491115968834e-08,
                    "max_ratio": 1.015,
                    "p99_ratio": 0.25125,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.14.mlp.up_proj": {
                    "clip_rate": 2.7368491115968834e-08,
                    "max_ratio": 1.0192307692307692,
                    "p99_ratio": 0.3269230769230769,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.15.mlp.gate_proj": {
                    "clip_rate": 2.7368491115968834e-08,
                    "max_ratio": 1.025,
                    "p99_ratio": 0.30416666666666664,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.18.mlp.gate_proj": {
                    "clip_rate": 2.7368491115968834e-08,
                    "max_ratio": 1.0290697674418605,
                    "p99_ratio": 0.2936046511627907,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.0.self_attn.q_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.425,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.0.self_attn.k_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.95,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.0.self_attn.v_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.29679802955665024,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.0.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9936708860759493,
                    "p99_ratio": 0.2199367088607595,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.0.mlp.down_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9411764705882353,
                    "p99_ratio": 0.038617302389705885,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.1.self_attn.k_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.6,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.1.self_attn.o_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9951923076923077,
                    "p99_ratio": 0.11358173076923077,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.1.mlp.down_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9954545454545455,
                    "p99_ratio": 0.09204545454545454,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.2.self_attn.k_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.7389558232931727,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.2.self_attn.v_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.42378048780487804,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.2.self_attn.o_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9541984732824428,
                    "p99_ratio": 0.11736641221374046,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.2.mlp.gate_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.15118577075098813,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.2.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9955357142857143,
                    "p99_ratio": 0.023856026785714284,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.2.mlp.down_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9960629921259843,
                    "p99_ratio": 0.0013379675196850394,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.3.self_attn.q_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.4959183673469388,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.3.mlp.gate_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9906542056074766,
                    "p99_ratio": 0.04994158878504673,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.3.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.991304347826087,
                    "p99_ratio": 0.025135869565217392,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.3.mlp.down_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.987012987012987,
                    "p99_ratio": 0.00019975142045454547,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.4.mlp.down_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9212598425196851,
                    "p99_ratio": 0.11122047244094488,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.5.self_attn.q_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9887640449438202,
                    "p99_ratio": 0.5955056179775281,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.5.self_attn.k_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.5516690340909091,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.5.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9879518072289156,
                    "p99_ratio": 0.19779116465863453,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.5.mlp.down_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9868995633187773,
                    "p99_ratio": 0.027565502183406112,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.6.self_attn.k_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.985781990521327,
                    "p99_ratio": 0.44786729857819907,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.7.self_attn.q_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.6777251184834123,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.7.self_attn.v_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.4541832669322709,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.7.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.21728971962616822,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.8.self_attn.q_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9932432432432432,
                    "p99_ratio": 0.4358108108108108,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.8.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9620253164556962,
                    "p99_ratio": 0.2721518987341772,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.9.self_attn.o_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9827586206896551,
                    "p99_ratio": 0.3642241379310345,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.9.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.20853080568720378,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.10.self_attn.q_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.5235602094240838,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.11.self_attn.q_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9710144927536232,
                    "p99_ratio": 0.38405797101449274,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.12.self_attn.k_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9876543209876543,
                    "p99_ratio": 0.5524691358024691,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.12.self_attn.v_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.4793103448275862,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.12.self_attn.o_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9539170506912442,
                    "p99_ratio": 0.2569124423963134,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.12.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9685534591194969,
                    "p99_ratio": 0.31446540880503143,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.13.self_attn.v_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9315068493150684,
                    "p99_ratio": 0.4726027397260274,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.13.self_attn.o_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9880478087649402,
                    "p99_ratio": 0.20119521912350596,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.13.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9675675675675676,
                    "p99_ratio": 0.28243243243243243,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.13.mlp.down_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.94921875,
                    "p99_ratio": 0.197265625,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.14.self_attn.q_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9827586206896551,
                    "p99_ratio": 0.5890804597701149,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.14.self_attn.v_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.8705882352941177,
                    "p99_ratio": 0.4176470588235294,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.14.self_attn.o_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9271523178807947,
                    "p99_ratio": 0.19205298013245034,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.14.mlp.gate_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9956896551724138,
                    "p99_ratio": 0.28879310344827586,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.14.mlp.down_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.8206521739130435,
                    "p99_ratio": 0.1480978260869565,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.15.self_attn.v_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9941520467836257,
                    "p99_ratio": 0.43859649122807015,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.15.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9723502304147466,
                    "p99_ratio": 0.25806451612903225,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.16.self_attn.q_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.47043010752688175,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.16.self_attn.k_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.946236559139785,
                    "p99_ratio": 0.5268817204301075,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.16.self_attn.o_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9739583333333334,
                    "p99_ratio": 0.2786458333333333,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.16.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9385474860335196,
                    "p99_ratio": 0.34916201117318435,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.17.self_attn.k_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.5882352941176471,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.17.mlp.gate_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9942857142857143,
                    "p99_ratio": 0.3314285714285714,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.17.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9444444444444444,
                    "p99_ratio": 0.3287037037037037,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.17.mlp.down_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.16773504273504272,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.18.self_attn.v_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.4252577319587629,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.18.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.985981308411215,
                    "p99_ratio": 0.34579439252336447,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.19.mlp.gate_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.179093567251462,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.19.mlp.down_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9803921568627451,
                    "p99_ratio": 0.11176470588235295,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.20.self_attn.o_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.8954248366013072,
                    "p99_ratio": 0.20588235294117646,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.20.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.13988095238095238,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.21.self_attn.q_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.606694560669456,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.22.self_attn.q_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.45,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.22.self_attn.k_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.9617834394904459,
                    "p99_ratio": 0.5732484076433121,
                    "calls": 12,
                    "elements": 961536
                  },
                  "language_model.model.layers.22.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.3248407643312102,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.23.self_attn.q_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.94375,
                    "p99_ratio": 0.303125,
                    "calls": 12,
                    "elements": 6730752
                  },
                  "language_model.model.layers.23.mlp.up_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 1.0,
                    "p99_ratio": 0.2881944444444444,
                    "calls": 12,
                    "elements": 36538368
                  },
                  "language_model.model.layers.23.mlp.down_proj": {
                    "clip_rate": 0.0,
                    "max_ratio": 0.8223140495867769,
                    "p99_ratio": 0.05268595041322314,
                    "calls": 12,
                    "elements": 6730752
                  }
                }
              }
            }
          },
          "provenance": {
            "environment": "/opt/embodiq_eval_venv/bin/python"
          }
        }
      },
      {
        "name": "closed_loop_vla_adapter_spatial_v1.json",
        "path": "results/closed_loop_vla_adapter_spatial_v1.json",
        "report": {
          "model": "vla_adapter",
          "checkpoint": "/workspace/emb_env/checkpoints/LIBERO-Spatial-Pro",
          "suite": "libero_spatial",
          "tasks": [
            0,
            1,
            2,
            3,
            4
          ],
          "trials_per_task": 4,
          "seed": 42,
          "cells": {
            "fp_fp": {
              "n": 20,
              "success": 20,
              "sr": 1.0,
              "mean_env_steps": 97.85
            },
            "q_fp": {
              "n": 20,
              "success": 20,
              "sr": 1.0,
              "mean_env_steps": 99.25
            },
            "fp_q": {
              "n": 20,
              "success": 20,
              "sr": 1.0,
              "mean_env_steps": 126.0
            },
            "q_q": {
              "n": 20,
              "success": 20,
              "sr": 1.0,
              "mean_env_steps": 126.85
            }
          },
          "latency_matrix": {
            "cells": {
              "fp_fp": 1.0,
              "q_fp": 1.0,
              "fp_q": 1.0,
              "q_q": 1.0
            },
            "numeric_effect": 0.0,
            "timing_effect": 0.0,
            "net_effect": 0.0,
            "interaction": 0.0,
            "numeric_effect_at_q_timing": 0.0,
            "ranking_reversal": false,
            "sort_reversal": false
          },
          "paired_comparisons": {
            "fp_vs_rtn": {
              "n": 20,
              "n11": 20,
              "n10": 0,
              "n01": 0,
              "n00": 0,
              "delta_sr": 0.0,
              "delta_ci95": [
                0.0,
                0.0
              ],
              "n10_rate": 0.0,
              "p_value": 1.0,
              "se": 0.0,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_spatial",
                  "task_id": 0,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_spatial",
                  "task_id": 1,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_spatial",
                  "task_id": 2,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_spatial",
                  "task_id": 3,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_spatial",
                  "task_id": 4,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 0.0,
              "gate": "PASS",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors calibration_source",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "rtn",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": null,
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 5
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "results/closed_loop_vla_adapter_spatial_v1/fp_fp",
                "variant": "results/closed_loop_vla_adapter_spatial_v1/q_fp"
              }
            },
            "fp_vs_fp_delay100ms": {
              "n": 20,
              "n11": 20,
              "n10": 0,
              "n01": 0,
              "n00": 0,
              "delta_sr": 0.0,
              "delta_ci95": [
                0.0,
                0.0
              ],
              "n10_rate": 0.0,
              "p_value": 1.0,
              "se": 0.0,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_spatial",
                  "task_id": 0,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_spatial",
                  "task_id": 1,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_spatial",
                  "task_id": 2,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_spatial",
                  "task_id": 3,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_spatial",
                  "task_id": 4,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 0.0,
              "gate": "PASS",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors calibration_source, format, group_size, kernel",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 0
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "results/closed_loop_vla_adapter_spatial_v1/fp_fp",
                "variant": "results/closed_loop_vla_adapter_spatial_v1/fp_q"
              }
            },
            "fp_vs_rtn_delay100ms": {
              "n": 20,
              "n11": 20,
              "n10": 0,
              "n01": 0,
              "n00": 0,
              "delta_sr": 0.0,
              "delta_ci95": [
                0.0,
                0.0
              ],
              "n10_rate": 0.0,
              "p_value": 1.0,
              "se": 0.0,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_spatial",
                  "task_id": 0,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_spatial",
                  "task_id": 1,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_spatial",
                  "task_id": 2,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_spatial",
                  "task_id": 3,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_spatial",
                  "task_id": 4,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 0.0,
              "gate": "PASS",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors calibration_source",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "rtn",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": null,
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 5
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "results/closed_loop_vla_adapter_spatial_v1/fp_fp",
                "variant": "results/closed_loop_vla_adapter_spatial_v1/q_q"
              }
            }
          }
        }
      },
      {
        "name": "closed_loop_vla_adapter_long_v1.json",
        "path": "results/closed_loop_vla_adapter_long_v1.json",
        "report": {
          "schema": "closed_loop_mixed_compare_v1",
          "status": "measured",
          "model": "VLA-Adapter (LIBERO-Long-Pro)",
          "benchmark": "libero",
          "task_suite": "libero_10",
          "seed": 42,
          "groups": {
            "fp16": {
              "label": "FP16 基线",
              "n": 40,
              "success": 39,
              "sr": 0.975,
              "mean_env_steps": 256.675,
              "weights_mib": 3036.9453125,
              "query_p50_ms": 100.00814609229565
            },
            "smoothquant_guarded_512": {
              "label": "SmoothQuant W8A8 (死通道保护+512行)",
              "n": 40,
              "success": 40,
              "sr": 1.0,
              "mean_env_steps": 250.075,
              "weights_mib": 1816.810546875,
              "query_p50_ms": 241.04920104146004
            },
            "fp8": {
              "label": "FP8 (E4M3FN)",
              "n": 40,
              "success": 39,
              "sr": 0.975,
              "mean_env_steps": 255.025,
              "weights_mib": 1807.80712890625,
              "query_p50_ms": 241.35958962142467
            },
            "rtn_fine_5pct": {
              "label": "RTN + Fine+Interaction (21层)",
              "n": 40,
              "success": 39,
              "sr": 0.975,
              "mean_env_steps": 261.3,
              "weights_mib": 1320.03759765625,
              "query_p50_ms": 131.76222182810307
            },
            "rtn_uniform": {
              "label": "Uniform RTN W4",
              "n": 40,
              "success": 38,
              "sr": 0.95,
              "mean_env_steps": 273.4,
              "weights_mib": 1299.89892578125,
              "query_p50_ms": 127.90993526577948
            },
            "rtn_isolated_5pct": {
              "label": "RTN + Isolated Top-5% (24层)",
              "n": 40,
              "success": 38,
              "sr": 0.95,
              "mean_env_steps": 268.875,
              "weights_mib": 1335.517578125,
              "query_p50_ms": 132.16244019567966
            },
            "gptq": {
              "label": "GPTQ W4G128 (64行)",
              "n": 40,
              "success": 38,
              "sr": 0.95,
              "mean_env_steps": 282.75,
              "weights_mib": 1314.92919921875,
              "query_p50_ms": 127.62988805770875
            },
            "gptq_512": {
              "label": "GPTQ W4G128 (512行)",
              "n": 40,
              "success": 36,
              "sr": 0.9,
              "mean_env_steps": 278.575,
              "weights_mib": 1305.79443359375,
              "query_p50_ms": 128.81226912140846
            },
            "awq_512": {
              "label": "AWQ W4G128 (512行验证)",
              "n": 40,
              "success": 36,
              "sr": 0.9,
              "mean_env_steps": 278.7,
              "weights_mib": 1285.15380859375,
              "query_p50_ms": 134.59754921495914
            },
            "smoothquant": {
              "label": "SmoothQuant (无保护, 64行)",
              "n": 40,
              "success": 4,
              "sr": 0.1,
              "mean_env_steps": 497.425,
              "weights_mib": 1822.55078125,
              "query_p50_ms": 243.1719195097685
            },
            "smoothquant_fine_5pct": {
              "label": "SmoothQuant (无保护)+RTN选层",
              "n": 40,
              "success": 2,
              "sr": 0.05,
              "mean_env_steps": 508.525,
              "weights_mib": 1838.66845703125,
              "query_p50_ms": 236.09037809073925
            }
          },
          "paired_comparisons": {
            "smoothquant_guarded_512": {
              "n": 40,
              "n11": 39,
              "n10": 0,
              "n01": 1,
              "n00": 0,
              "delta_sr": 0.025,
              "delta_ci95": [
                -0.023999099613501357,
                0.07399909961350136
              ],
              "n10_rate": 0.0,
              "p_value": 1.0,
              "se": 0.025,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 0,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 3,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 4,
                  "n": 4,
                  "n11": 3,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 0.25,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 6,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 7,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 8,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 9,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 0.0,
              "gate": "PASS",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors group_size",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "smoothquant",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W8",
                      "group_size": null,
                      "calibration_source": "846758cf13ca767e6839aa50e5fd6338a1ceb60c46653495c7ccb214d7c9bd19",
                      "kernel": "smoothquant"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 10
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/smoothquant_guarded_512"
              }
            },
            "fp8": {
              "n": 40,
              "n11": 39,
              "n10": 0,
              "n01": 0,
              "n00": 1,
              "delta_sr": 0.0,
              "delta_ci95": [
                0.0,
                0.0
              ],
              "n10_rate": 0.0,
              "p_value": 1.0,
              "se": 0.0,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 0,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 3,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 4,
                  "n": 4,
                  "n11": 3,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 6,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 7,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 8,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 9,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 0.0,
              "gate": "PASS",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors group_size",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "fp8",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W8",
                      "group_size": null,
                      "calibration_source": "626344c68a57b894b50399eb543a82b78b97d2bc8c09f3617e8fde48e0a11a1f",
                      "kernel": "fp8"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 10
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/fp8"
              }
            },
            "rtn_fine_5pct": {
              "n": 40,
              "n11": 39,
              "n10": 0,
              "n01": 0,
              "n00": 1,
              "delta_sr": 0.0,
              "delta_ci95": [
                0.0,
                0.0
              ],
              "n10_rate": 0.0,
              "p_value": 1.0,
              "se": 0.0,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 0,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 3,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 4,
                  "n": 4,
                  "n11": 3,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 6,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 7,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 8,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 9,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 0.0,
              "gate": "PASS",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors calibration_source",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "rtn_mixed",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": null,
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 10
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/rtn_fine_5pct"
              }
            },
            "rtn_uniform": {
              "n": 40,
              "n11": 38,
              "n10": 1,
              "n01": 0,
              "n00": 1,
              "delta_sr": -0.025,
              "delta_ci95": [
                -0.07399909961350136,
                0.023999099613501357
              ],
              "n10_rate": 0.025,
              "p_value": 1.0,
              "se": 0.025,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 0,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 3,
                  "n": 4,
                  "n11": 3,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.25,
                  "n10_rate": 0.25
                },
                {
                  "suite": "libero_10",
                  "task_id": 4,
                  "n": 4,
                  "n11": 3,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 6,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 7,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 8,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 9,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 0.25,
              "gate": "FAIL",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors calibration_source",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "rtn",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": null,
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 10
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/rtn_uniform"
              }
            },
            "rtn_isolated_5pct": {
              "n": 40,
              "n11": 38,
              "n10": 1,
              "n01": 0,
              "n00": 1,
              "delta_sr": -0.025,
              "delta_ci95": [
                -0.07399909961350136,
                0.023999099613501357
              ],
              "n10_rate": 0.025,
              "p_value": 1.0,
              "se": 0.025,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 0,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 3,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 4,
                  "n": 4,
                  "n11": 3,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 6,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 7,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 8,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 9,
                  "n": 4,
                  "n11": 3,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.25,
                  "n10_rate": 0.25
                }
              ],
              "max_n10_rate": 0.25,
              "gate": "FAIL",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors calibration_source",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "rtn_mixed",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": null,
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 10
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/rtn_isolated_5pct"
              }
            },
            "gptq": {
              "n": 40,
              "n11": 38,
              "n10": 1,
              "n01": 0,
              "n00": 1,
              "delta_sr": -0.025,
              "delta_ci95": [
                -0.07399909961350136,
                0.023999099613501357
              ],
              "n10_rate": 0.025,
              "p_value": 1.0,
              "se": 0.025,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 0,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 3,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 4,
                  "n": 4,
                  "n11": 2,
                  "n10": 1,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": -0.25,
                  "n10_rate": 0.25
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 6,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 7,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 8,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 9,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 0.25,
              "gate": "FAIL",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "gptq",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": "626344c68a57b894b50399eb543a82b78b97d2bc8c09f3617e8fde48e0a11a1f",
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 10
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/gptq"
              }
            },
            "gptq_512": {
              "n": 40,
              "n11": 36,
              "n10": 3,
              "n01": 0,
              "n00": 1,
              "delta_sr": -0.075,
              "delta_ci95": [
                -0.15986893005571287,
                0.009868930055712877
              ],
              "n10_rate": 0.075,
              "p_value": 0.25,
              "se": 0.04330127018922193,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 0,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 3,
                  "n": 4,
                  "n11": 3,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.25,
                  "n10_rate": 0.25
                },
                {
                  "suite": "libero_10",
                  "task_id": 4,
                  "n": 4,
                  "n11": 2,
                  "n10": 1,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": -0.25,
                  "n10_rate": 0.25
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 6,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 7,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 8,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 9,
                  "n": 4,
                  "n11": 3,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.25,
                  "n10_rate": 0.25
                }
              ],
              "max_n10_rate": 0.25,
              "gate": "FAIL",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "gptq",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": "846758cf13ca767e6839aa50e5fd6338a1ceb60c46653495c7ccb214d7c9bd19",
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 10
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/gptq_512"
              }
            },
            "awq_512": {
              "n": 40,
              "n11": 36,
              "n10": 3,
              "n01": 0,
              "n00": 1,
              "delta_sr": -0.075,
              "delta_ci95": [
                -0.15986893005571287,
                0.009868930055712877
              ],
              "n10_rate": 0.075,
              "p_value": 0.25,
              "se": 0.04330127018922193,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 0,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 4,
                  "n11": 2,
                  "n10": 2,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.5,
                  "n10_rate": 0.5
                },
                {
                  "suite": "libero_10",
                  "task_id": 3,
                  "n": 4,
                  "n11": 3,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.25,
                  "n10_rate": 0.25
                },
                {
                  "suite": "libero_10",
                  "task_id": 4,
                  "n": 4,
                  "n11": 3,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 6,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 7,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 8,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 9,
                  "n": 4,
                  "n11": 4,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 0.5,
              "gate": "FAIL",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "awq",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": "/workspace/embodiq/results/vla_adapter_long_calib_512.pt",
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 10
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/awq_512"
              }
            },
            "smoothquant": {
              "n": 40,
              "n11": 4,
              "n10": 35,
              "n01": 0,
              "n00": 1,
              "delta_sr": -0.875,
              "delta_ci95": [
                -1.1648825826135196,
                -0.5851174173864804
              ],
              "n10_rate": 0.875,
              "p_value": 5.820766091346741e-11,
              "se": 0.1479019945774904,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 0,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 4,
                  "n11": 2,
                  "n10": 2,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.5,
                  "n10_rate": 0.5
                },
                {
                  "suite": "libero_10",
                  "task_id": 3,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 4,
                  "n": 4,
                  "n11": 0,
                  "n10": 3,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": -0.75,
                  "n10_rate": 0.75
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 4,
                  "n11": 1,
                  "n10": 3,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.75,
                  "n10_rate": 0.75
                },
                {
                  "suite": "libero_10",
                  "task_id": 6,
                  "n": 4,
                  "n11": 1,
                  "n10": 3,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.75,
                  "n10_rate": 0.75
                },
                {
                  "suite": "libero_10",
                  "task_id": 7,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 8,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 9,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                }
              ],
              "max_n10_rate": 1.0,
              "gate": "FAIL",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors group_size",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "smoothquant",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W8",
                      "group_size": null,
                      "calibration_source": "626344c68a57b894b50399eb543a82b78b97d2bc8c09f3617e8fde48e0a11a1f",
                      "kernel": "smoothquant"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 10
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/smoothquant"
              }
            },
            "smoothquant_fine_5pct": {
              "n": 40,
              "n11": 2,
              "n10": 37,
              "n01": 0,
              "n00": 1,
              "delta_sr": -0.925,
              "delta_ci95": [
                -1.223049887147356,
                -0.626950112852644
              ],
              "n10_rate": 0.925,
              "p_value": 1.4551915228366852e-11,
              "se": 0.15206906325745548,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 0,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 4,
                  "n11": 2,
                  "n10": 2,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.5,
                  "n10_rate": 0.5
                },
                {
                  "suite": "libero_10",
                  "task_id": 3,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 4,
                  "n": 4,
                  "n11": 0,
                  "n10": 3,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": -0.75,
                  "n10_rate": 0.75
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 6,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 7,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 8,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 9,
                  "n": 4,
                  "n11": 0,
                  "n10": 4,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                }
              ],
              "max_n10_rate": 1.0,
              "gate": "FAIL",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors group_size",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "smoothquant",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W8",
                      "group_size": null,
                      "calibration_source": "626344c68a57b894b50399eb543a82b78b97d2bc8c09f3617e8fde48e0a11a1f",
                      "kernel": "smoothquant"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 10
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_long_v1/smoothquant_fine_5pct"
              }
            }
          }
        }
      },
      {
        "name": "closed_loop_vla_adapter_liberoplus_v1.json",
        "path": "results/closed_loop_vla_adapter_liberoplus_v1.json",
        "report": {
          "schema": "closed_loop_mixed_compare_v1",
          "status": "measured",
          "model": "VLA-Adapter (LIBERO-Long-Pro)",
          "benchmark": "liberoplus",
          "task_suite": "libero_10",
          "seed": 42,
          "groups": {
            "fp16": {
              "label": "FP16 基线",
              "n": 72,
              "success": 42,
              "sr": 0.5833333333333334,
              "mean_env_steps": 441.81944444444446,
              "weights_mib": 3036.9453125,
              "query_p50_ms": 99.60570972826746,
              "by_category": {
                "Background Textures": {
                  "success": 11,
                  "n": 12,
                  "sr": 0.9166666666666666
                },
                "Camera Viewpoints": {
                  "success": 3,
                  "n": 12,
                  "sr": 0.25
                },
                "Language Instructions": {
                  "success": 10,
                  "n": 12,
                  "sr": 0.8333333333333334
                },
                "Light Conditions": {
                  "success": 6,
                  "n": 12,
                  "sr": 0.5
                },
                "Objects Layout": {
                  "success": 8,
                  "n": 12,
                  "sr": 0.6666666666666666
                },
                "Robot Initial States": {
                  "success": 4,
                  "n": 12,
                  "sr": 0.3333333333333333
                }
              }
            },
            "rtn_fine_5pct": {
              "label": "RTN + Fine+Interaction (21层)",
              "n": 72,
              "success": 43,
              "sr": 0.5972222222222222,
              "mean_env_steps": 452.8333333333333,
              "weights_mib": 1316.71484375,
              "query_p50_ms": 130.5115124107235,
              "by_category": {
                "Background Textures": {
                  "success": 9,
                  "n": 12,
                  "sr": 0.75
                },
                "Camera Viewpoints": {
                  "success": 2,
                  "n": 12,
                  "sr": 0.16666666666666666
                },
                "Language Instructions": {
                  "success": 11,
                  "n": 12,
                  "sr": 0.9166666666666666
                },
                "Light Conditions": {
                  "success": 6,
                  "n": 12,
                  "sr": 0.5
                },
                "Objects Layout": {
                  "success": 10,
                  "n": 12,
                  "sr": 0.8333333333333334
                },
                "Robot Initial States": {
                  "success": 5,
                  "n": 12,
                  "sr": 0.4166666666666667
                }
              }
            },
            "smoothquant_guarded_512": {
              "label": "SmoothQuant W8A8 (死通道保护+512行)",
              "n": 36,
              "success": 23,
              "sr": 0.6388888888888888,
              "mean_env_steps": 410.97222222222223,
              "weights_mib": 1816.810546875,
              "query_p50_ms": 239.2068634637528,
              "by_category": {
                "Background Textures": {
                  "success": 6,
                  "n": 6,
                  "sr": 1.0
                },
                "Camera Viewpoints": {
                  "success": 2,
                  "n": 6,
                  "sr": 0.3333333333333333
                },
                "Language Instructions": {
                  "success": 4,
                  "n": 6,
                  "sr": 0.6666666666666666
                },
                "Light Conditions": {
                  "success": 4,
                  "n": 6,
                  "sr": 0.6666666666666666
                },
                "Objects Layout": {
                  "success": 5,
                  "n": 6,
                  "sr": 0.8333333333333334
                },
                "Robot Initial States": {
                  "success": 2,
                  "n": 6,
                  "sr": 0.3333333333333333
                }
              }
            },
            "rtn_uniform": {
              "label": "Uniform RTN W4",
              "n": 72,
              "success": 39,
              "sr": 0.5416666666666666,
              "mean_env_steps": 465.2638888888889,
              "weights_mib": 1299.89892578125,
              "query_p50_ms": 127.81538234816658,
              "by_category": {
                "Background Textures": {
                  "success": 9,
                  "n": 12,
                  "sr": 0.75
                },
                "Camera Viewpoints": {
                  "success": 2,
                  "n": 12,
                  "sr": 0.16666666666666666
                },
                "Language Instructions": {
                  "success": 9,
                  "n": 12,
                  "sr": 0.75
                },
                "Light Conditions": {
                  "success": 7,
                  "n": 12,
                  "sr": 0.5833333333333334
                },
                "Objects Layout": {
                  "success": 8,
                  "n": 12,
                  "sr": 0.6666666666666666
                },
                "Robot Initial States": {
                  "success": 4,
                  "n": 12,
                  "sr": 0.3333333333333333
                }
              }
            },
            "rtn_isolated_5pct": {
              "label": "RTN + Isolated Top-5% (24层)",
              "n": 72,
              "success": 40,
              "sr": 0.5555555555555556,
              "mean_env_steps": 470.30555555555554,
              "weights_mib": 1316.87548828125,
              "query_p50_ms": 127.91627391965854,
              "by_category": {
                "Background Textures": {
                  "success": 10,
                  "n": 12,
                  "sr": 0.8333333333333334
                },
                "Camera Viewpoints": {
                  "success": 1,
                  "n": 12,
                  "sr": 0.08333333333333333
                },
                "Language Instructions": {
                  "success": 11,
                  "n": 12,
                  "sr": 0.9166666666666666
                },
                "Light Conditions": {
                  "success": 6,
                  "n": 12,
                  "sr": 0.5
                },
                "Objects Layout": {
                  "success": 9,
                  "n": 12,
                  "sr": 0.75
                },
                "Robot Initial States": {
                  "success": 3,
                  "n": 12,
                  "sr": 0.25
                }
              }
            },
            "gptq_512": {
              "label": "GPTQ W4G128 (512行)",
              "n": 36,
              "success": 21,
              "sr": 0.5833333333333334,
              "mean_env_steps": 453.5833333333333,
              "weights_mib": 1305.79443359375,
              "query_p50_ms": 128.33607807341548,
              "by_category": {
                "Background Textures": {
                  "success": 5,
                  "n": 6,
                  "sr": 0.8333333333333334
                },
                "Camera Viewpoints": {
                  "success": 2,
                  "n": 6,
                  "sr": 0.3333333333333333
                },
                "Language Instructions": {
                  "success": 4,
                  "n": 6,
                  "sr": 0.6666666666666666
                },
                "Light Conditions": {
                  "success": 4,
                  "n": 6,
                  "sr": 0.6666666666666666
                },
                "Objects Layout": {
                  "success": 4,
                  "n": 6,
                  "sr": 0.6666666666666666
                },
                "Robot Initial States": {
                  "success": 2,
                  "n": 6,
                  "sr": 0.3333333333333333
                }
              }
            },
            "fp8": {
              "label": "FP8 (E4M3FN)",
              "n": 36,
              "success": 20,
              "sr": 0.5555555555555556,
              "mean_env_steps": 450.44444444444446,
              "weights_mib": 1807.80712890625,
              "query_p50_ms": 238.76258575667939,
              "by_category": {
                "Background Textures": {
                  "success": 6,
                  "n": 6,
                  "sr": 1.0
                },
                "Camera Viewpoints": {
                  "success": 1,
                  "n": 6,
                  "sr": 0.16666666666666666
                },
                "Language Instructions": {
                  "success": 4,
                  "n": 6,
                  "sr": 0.6666666666666666
                },
                "Light Conditions": {
                  "success": 4,
                  "n": 6,
                  "sr": 0.6666666666666666
                },
                "Objects Layout": {
                  "success": 3,
                  "n": 6,
                  "sr": 0.5
                },
                "Robot Initial States": {
                  "success": 2,
                  "n": 6,
                  "sr": 0.3333333333333333
                }
              }
            },
            "awq_512": {
              "label": "AWQ W4G128 (512行验证)",
              "n": 36,
              "success": 17,
              "sr": 0.4722222222222222,
              "mean_env_steps": 488.47222222222223,
              "weights_mib": 1285.15380859375,
              "query_p50_ms": 136.8117230013013,
              "by_category": {
                "Background Textures": {
                  "success": 4,
                  "n": 6,
                  "sr": 0.6666666666666666
                },
                "Camera Viewpoints": {
                  "success": 1,
                  "n": 6,
                  "sr": 0.16666666666666666
                },
                "Language Instructions": {
                  "success": 5,
                  "n": 6,
                  "sr": 0.8333333333333334
                },
                "Light Conditions": {
                  "success": 3,
                  "n": 6,
                  "sr": 0.5
                },
                "Objects Layout": {
                  "success": 2,
                  "n": 6,
                  "sr": 0.3333333333333333
                },
                "Robot Initial States": {
                  "success": 2,
                  "n": 6,
                  "sr": 0.3333333333333333
                }
              }
            },
            "gptq": {
              "label": "GPTQ W4G128 (64行)",
              "n": 36,
              "success": 13,
              "sr": 0.3611111111111111,
              "mean_env_steps": 546.7222222222222,
              "weights_mib": 1314.92919921875,
              "query_p50_ms": 127.30070431199339,
              "by_category": {
                "Background Textures": {
                  "success": 6,
                  "n": 6,
                  "sr": 1.0
                },
                "Camera Viewpoints": {
                  "success": 1,
                  "n": 6,
                  "sr": 0.16666666666666666
                },
                "Language Instructions": {
                  "success": 3,
                  "n": 6,
                  "sr": 0.5
                },
                "Light Conditions": {
                  "success": 1,
                  "n": 6,
                  "sr": 0.16666666666666666
                },
                "Objects Layout": {
                  "success": 1,
                  "n": 6,
                  "sr": 0.16666666666666666
                },
                "Robot Initial States": {
                  "success": 1,
                  "n": 6,
                  "sr": 0.16666666666666666
                }
              }
            }
          },
          "paired_comparisons": {
            "rtn_fine_5pct": {
              "n": 72,
              "n11": 38,
              "n10": 4,
              "n01": 5,
              "n00": 25,
              "delta_sr": 0.013888888888888888,
              "delta_ci95": [
                -0.06777627713361337,
                0.09555405491139113
              ],
              "n10_rate": 0.05555555555555555,
              "p_value": 1.0,
              "se": 0.041666666666666664,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 11,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 19,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 49,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 63,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 65,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 97,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 121,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 138,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 139,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 140,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 290,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 297,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 312,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 314,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 320,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 343,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 346,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 356,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 364,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 367,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 401,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 423,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 683,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 685,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 688,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 705,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 710,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 726,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 743,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 747,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 751,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 789,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 800,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 827,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1105,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1111,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1125,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1127,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1158,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1159,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1160,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1165,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1170,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1206,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1242,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1244,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1940,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1956,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1968,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1978,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1990,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2010,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2013,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2021,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2039,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2051,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2054,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2062,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2268,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2281,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2282,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2294,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2309,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2323,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2333,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2346,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2355,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2356,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2364,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2381,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 1.0,
              "gate": "FAIL",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors calibration_source",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "rtn_mixed",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": null,
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 72
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/rtn_fine_5pct"
              }
            },
            "smoothquant_guarded_512": {
              "n": 36,
              "n11": 21,
              "n10": 2,
              "n01": 2,
              "n00": 11,
              "delta_sr": 0.0,
              "delta_ci95": [
                -0.10888688803000299,
                0.10888688803000299
              ],
              "n10_rate": 0.05555555555555555,
              "p_value": 1.0,
              "se": 0.05555555555555555,
              "n_dropped_unpaired": 36,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 11,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 19,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 49,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 63,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 290,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 297,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 312,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 314,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 320,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 343,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 683,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 685,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 688,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 705,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 710,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 726,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1105,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1111,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1125,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1127,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1158,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1159,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1940,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1956,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1968,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1978,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1990,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2010,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2268,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2281,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2282,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2294,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2309,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2323,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                }
              ],
              "max_n10_rate": 1.0,
              "gate": "INVALID",
              "gate_limit": 0.05,
              "validation": {
                "status": "INVALID",
                "errors": [
                  "episode keys: unpaired_count=36, paired=36"
                ],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors group_size",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "smoothquant",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W8",
                      "group_size": null,
                      "calibration_source": "846758cf13ca767e6839aa50e5fd6338a1ceb60c46653495c7ccb214d7c9bd19",
                      "kernel": "smoothquant"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 36
                  },
                  "unpaired_count": 36,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 36
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/smoothquant_guarded_512"
              }
            },
            "rtn_uniform": {
              "n": 72,
              "n11": 37,
              "n10": 5,
              "n01": 2,
              "n00": 28,
              "delta_sr": -0.041666666666666664,
              "delta_ci95": [
                -0.11368857335744759,
                0.030355240024114265
              ],
              "n10_rate": 0.06944444444444445,
              "p_value": 0.453125,
              "se": 0.0367465459870082,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 11,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 19,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 49,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 63,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 65,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 97,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 121,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 138,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 139,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 140,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 290,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 297,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 312,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 314,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 320,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 343,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 346,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 356,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 364,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 367,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 401,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 423,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 683,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 685,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 688,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 705,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 710,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 726,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 743,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 747,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 751,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 789,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 800,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 827,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1105,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1111,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1125,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1127,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1158,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1159,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1160,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1165,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1170,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1206,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1242,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1244,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1940,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1956,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1968,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1978,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1990,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2010,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2013,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2021,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2039,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2051,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2054,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2062,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2268,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2281,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2282,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2294,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2309,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2323,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2333,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2346,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2355,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2356,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2364,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2381,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 1.0,
              "gate": "FAIL",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors calibration_source",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "rtn",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": null,
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 72
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/rtn_uniform"
              }
            },
            "rtn_isolated_5pct": {
              "n": 72,
              "n11": 36,
              "n10": 6,
              "n01": 4,
              "n00": 26,
              "delta_sr": -0.027777777777777776,
              "delta_ci95": [
                -0.11386042115341133,
                0.058304865597855776
              ],
              "n10_rate": 0.08333333333333333,
              "p_value": 0.75390625,
              "se": 0.04392052305789416,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 11,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 19,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 49,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 63,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 65,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 97,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 121,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 138,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 139,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 140,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 290,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 297,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 312,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 314,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 320,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 343,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 346,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 356,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 364,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 367,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 401,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 423,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 683,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 685,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 688,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 705,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 710,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 726,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 743,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 747,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 751,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 789,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 800,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 827,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1105,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1111,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1125,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1127,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1158,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1159,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1160,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1165,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1170,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1206,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1242,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1244,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1940,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1956,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1968,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1978,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1990,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2010,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2013,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2021,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2039,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2051,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2054,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2062,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2268,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2281,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2282,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2294,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2309,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2323,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2333,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2346,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2355,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2356,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2364,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2381,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 1.0,
              "gate": "FAIL",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors calibration_source",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "rtn_mixed",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": null,
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 72
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/rtn_isolated_5pct"
              }
            },
            "gptq_512": {
              "n": 36,
              "n11": 19,
              "n10": 4,
              "n01": 2,
              "n00": 11,
              "delta_sr": -0.05555555555555555,
              "delta_ci95": [
                -0.18891421323209193,
                0.07780310212098082
              ],
              "n10_rate": 0.1111111111111111,
              "p_value": 0.6875,
              "se": 0.06804138174397717,
              "n_dropped_unpaired": 36,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 11,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 19,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 49,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 63,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 290,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 297,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 312,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 314,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 320,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 343,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 683,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 685,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 688,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 705,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 710,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 726,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1105,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1111,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1125,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1127,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1158,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1159,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1940,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1956,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1968,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1978,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1990,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2010,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2268,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2281,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2282,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2294,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2309,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2323,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                }
              ],
              "max_n10_rate": 1.0,
              "gate": "INVALID",
              "gate_limit": 0.05,
              "validation": {
                "status": "INVALID",
                "errors": [
                  "episode keys: unpaired_count=36, paired=36"
                ],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "gptq",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": "846758cf13ca767e6839aa50e5fd6338a1ceb60c46653495c7ccb214d7c9bd19",
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 36
                  },
                  "unpaired_count": 36,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 36
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/gptq_512"
              }
            },
            "fp8": {
              "n": 36,
              "n11": 19,
              "n10": 4,
              "n01": 1,
              "n00": 12,
              "delta_sr": -0.08333333333333333,
              "delta_ci95": [
                -0.20507257508008075,
                0.03840590841341411
              ],
              "n10_rate": 0.1111111111111111,
              "p_value": 0.375,
              "se": 0.06211299937499416,
              "n_dropped_unpaired": 36,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 11,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 19,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 49,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 63,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 290,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 297,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 312,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 314,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 320,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 343,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 683,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 685,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 688,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 705,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 710,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 726,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1105,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1111,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1125,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1127,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1158,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1159,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1940,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1956,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1968,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1978,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1990,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2010,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2268,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2281,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 1.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2282,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2294,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2309,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2323,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                }
              ],
              "max_n10_rate": 1.0,
              "gate": "INVALID",
              "gate_limit": 0.05,
              "validation": {
                "status": "INVALID",
                "errors": [
                  "episode keys: unpaired_count=36, paired=36"
                ],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors group_size",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "fp8",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W8",
                      "group_size": null,
                      "calibration_source": "626344c68a57b894b50399eb543a82b78b97d2bc8c09f3617e8fde48e0a11a1f",
                      "kernel": "fp8"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 36
                  },
                  "unpaired_count": 36,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 36
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/fp8"
              }
            },
            "awq_512": {
              "n": 36,
              "n11": 17,
              "n10": 6,
              "n01": 0,
              "n00": 13,
              "delta_sr": -0.16666666666666666,
              "delta_ci95": [
                -0.30002532434320306,
                -0.03330800899013028
              ],
              "n10_rate": 0.16666666666666666,
              "p_value": 0.03125,
              "se": 0.06804138174397717,
              "n_dropped_unpaired": 36,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 11,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 19,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 49,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 63,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 290,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 297,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 312,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 314,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 320,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 343,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 683,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 685,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 688,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 705,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 710,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 726,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1105,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1111,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1125,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1127,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1158,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1159,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1940,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1956,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1968,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1978,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1990,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2010,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2268,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2281,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2282,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2294,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2309,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2323,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                }
              ],
              "max_n10_rate": 1.0,
              "gate": "INVALID",
              "gate_limit": 0.05,
              "validation": {
                "status": "INVALID",
                "errors": [
                  "episode keys: unpaired_count=36, paired=36"
                ],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "awq",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": "/workspace/embodiq/results/vla_adapter_long_calib_512.pt",
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 36
                  },
                  "unpaired_count": 36,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 36
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/awq_512"
              }
            },
            "gptq": {
              "n": 36,
              "n11": 13,
              "n10": 10,
              "n01": 0,
              "n00": 13,
              "delta_sr": -0.2777777777777778,
              "delta_ci95": [
                -0.44994306452904487,
                -0.10561249102651069
              ],
              "n10_rate": 0.2777777777777778,
              "p_value": 0.001953125,
              "se": 0.08784104611578832,
              "n_dropped_unpaired": 36,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 5,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 11,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 19,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 49,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 63,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 290,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 297,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 312,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 314,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 320,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 343,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 683,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 685,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 688,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 705,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 710,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 726,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1105,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1111,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1125,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1127,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1158,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1159,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1940,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1956,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1968,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1978,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1990,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2010,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2268,
                  "n": 1,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2281,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2282,
                  "n": 1,
                  "n11": 0,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2294,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2309,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2323,
                  "n": 1,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -1.0,
                  "n10_rate": 1.0
                }
              ],
              "max_n10_rate": 1.0,
              "gate": "INVALID",
              "gate_limit": 0.05,
              "validation": {
                "status": "INVALID",
                "errors": [
                  "episode keys: unpaired_count=36, paired=36"
                ],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "gptq",
                      "scope": [
                        "llm",
                        "vision_dino",
                        "vision_siglip",
                        "projector",
                        "action_head"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": "626344c68a57b894b50399eb543a82b78b97d2bc8c09f3617e8fde48e0a11a1f",
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 36
                  },
                  "unpaired_count": 36,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 36
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_vla_adapter_liberoplus_v1/gptq"
              }
            }
          }
        }
      },
      {
        "name": "kernel_bench_vla_adapter_v1.json",
        "path": "results/kernel_bench_vla_adapter_v1.json",
        "report": {
          "schema": "kernel_bench_v1",
          "status": "measured",
          "device": "NVIDIA A800-SXM4-80GB",
          "torch_version": "2.2.0+cu121",
          "triton_version": "2.2.0",
          "checkpoint": "/workspace/emb_env/checkpoints/LIBERO-Long-Pro",
          "batch_size": 1,
          "warmup": 10,
          "iters": 40,
          "results": {
            "fp16": {
              "p50_ms": 83.97450298070908,
              "p95_ms": 87.56209462881088,
              "mean_ms": 84.76089434698224,
              "min_ms": 82.73914456367493,
              "weights_mib": 2998.1536235809326,
              "peak_alloc_mib": 3629.2900390625,
              "iters": 40
            },
            "rtn_tinygemm": {
              "p50_ms": 115.27302861213684,
              "p95_ms": 116.71677436679602,
              "mean_ms": 115.50013395026326,
              "min_ms": 113.93838003277779,
              "weights_mib": 1257.5396099090576,
              "peak_alloc_mib": 3300.35009765625,
              "iters": 40
            },
            "rtn_triton": {
              "p50_ms": 116.31834506988525,
              "p95_ms": 121.92763593047856,
              "mean_ms": 117.0763541944325,
              "min_ms": 113.70924487709999,
              "weights_mib": 1257.5396099090576,
              "peak_alloc_mib": 3748.89453125,
              "iters": 40
            },
            "smoothquant_int8": {
              "p50_ms": 220.3819677233696,
              "p95_ms": 223.44097886234522,
              "mean_ms": 221.1439521983266,
              "min_ms": 217.39038452506065,
              "weights_mib": 1777.7517642974854,
              "peak_alloc_mib": 2418.333984375,
              "iters": 40
            },
            "fp8_e4m3fn": {
              "p50_ms": 211.10554970800877,
              "p95_ms": 213.39376755058765,
              "mean_ms": 211.4001203328371,
              "min_ms": 209.44755151867867,
              "weights_mib": 1774.5755558013916,
              "peak_alloc_mib": 3152.98046875,
              "iters": 40
            }
          }
        }
      },
      {
        "name": "closed_loop_openvla7b_long_v1.json",
        "path": "results/closed_loop_openvla7b_long_v1.json",
        "report": {
          "schema": "closed_loop_mixed_compare_v1",
          "status": "measured",
          "model": "OpenVLA-7B (openvla-7b-finetuned-libero-10)",
          "task_suite": "libero_10",
          "tasks": [
            0,
            1,
            2,
            3,
            4
          ],
          "trials_per_task": 2,
          "seed": 42,
          "protocol": "official.openvla",
          "groups": {
            "fp16": {
              "label": "FP16 基线",
              "n": 10,
              "success": 8,
              "sr": 0.8,
              "mean_env_steps": 340.5,
              "weights_mib": 14428.66796875,
              "query_p50_ms": 217.72805899381638
            },
            "rtn_uniform": {
              "label": "Uniform RTN W4",
              "n": 10,
              "success": 6,
              "sr": 0.6,
              "mean_env_steps": 362.4,
              "weights_mib": 5359.26171875,
              "query_p50_ms": 403.3872179687023
            },
            "fp8": {
              "label": "FP8 (E4M3FN)",
              "n": 10,
              "success": 6,
              "sr": 0.6,
              "mean_env_steps": 392.9,
              "weights_mib": 8257.85546875,
              "query_p50_ms": 940.4003381729126
            }
          },
          "paired_comparisons": {
            "rtn_uniform": {
              "n": 10,
              "n11": 5,
              "n10": 3,
              "n01": 1,
              "n00": 1,
              "delta_sr": -0.2,
              "delta_ci95": [
                -0.5919927969080109,
                0.19199279690801085
              ],
              "n10_rate": 0.3,
              "p_value": 0.625,
              "se": 0.2,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 0,
                  "n": 2,
                  "n11": 1,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.5,
                  "n10_rate": 0.5
                },
                {
                  "suite": "libero_10",
                  "task_id": 1,
                  "n": 2,
                  "n11": 1,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 0.5,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 2,
                  "n11": 1,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.5,
                  "n10_rate": 0.5
                },
                {
                  "suite": "libero_10",
                  "task_id": 3,
                  "n": 2,
                  "n11": 1,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.5,
                  "n10_rate": 0.5
                },
                {
                  "suite": "libero_10",
                  "task_id": 4,
                  "n": 2,
                  "n11": 1,
                  "n10": 0,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                }
              ],
              "max_n10_rate": 0.5,
              "gate": "FAIL",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors calibration_source",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "rtn",
                      "scope": [
                        "llm"
                      ],
                      "format": "W4",
                      "group_size": 128,
                      "calibration_source": null,
                      "kernel": "tinygemm"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 5
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_openvla7b_long_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_openvla7b_long_v1/rtn_uniform"
              }
            },
            "fp8": {
              "n": 10,
              "n11": 5,
              "n10": 3,
              "n01": 1,
              "n00": 1,
              "delta_sr": -0.2,
              "delta_ci95": [
                -0.5919927969080109,
                0.19199279690801085
              ],
              "n10_rate": 0.3,
              "p_value": 0.625,
              "se": 0.2,
              "n_dropped_unpaired": 0,
              "by_task": [
                {
                  "suite": "libero_10",
                  "task_id": 0,
                  "n": 2,
                  "n11": 2,
                  "n10": 0,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": 0.0,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 1,
                  "n": 2,
                  "n11": 1,
                  "n10": 0,
                  "n01": 1,
                  "n00": 0,
                  "delta_sr": 0.5,
                  "n10_rate": 0.0
                },
                {
                  "suite": "libero_10",
                  "task_id": 2,
                  "n": 2,
                  "n11": 1,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.5,
                  "n10_rate": 0.5
                },
                {
                  "suite": "libero_10",
                  "task_id": 3,
                  "n": 2,
                  "n11": 1,
                  "n10": 1,
                  "n01": 0,
                  "n00": 0,
                  "delta_sr": -0.5,
                  "n10_rate": 0.5
                },
                {
                  "suite": "libero_10",
                  "task_id": 4,
                  "n": 2,
                  "n11": 0,
                  "n10": 1,
                  "n01": 0,
                  "n00": 1,
                  "delta_sr": -0.5,
                  "n10_rate": 0.5
                }
              ],
              "max_n10_rate": 0.5,
              "gate": "FAIL",
              "gate_limit": 0.05,
              "validation": {
                "status": "VALID",
                "errors": [],
                "warnings": [
                  "baseline: unknown factors calibration_source, format, group_size, kernel",
                  "variant: unknown factors calibration_source, group_size",
                  "checkpoint_sha256 unknown"
                ],
                "checks": {
                  "factors": {
                    "baseline": {
                      "quantizer": "fp16",
                      "scope": [],
                      "format": null,
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": null
                    },
                    "variant": {
                      "quantizer": "fp8",
                      "scope": [
                        "llm"
                      ],
                      "format": "W8",
                      "group_size": null,
                      "calibration_source": null,
                      "kernel": "fp8"
                    }
                  },
                  "coverage": {
                    "baseline": 0,
                    "variant": 5
                  },
                  "unpaired_count": 0,
                  "checkpoint_sha256": "unknown",
                  "split_overlap": 0
                },
                "unpaired_count": 0
              },
              "sources": {
                "baseline": "/workspace/embodiq/results/closed_loop_openvla7b_long_v1/fp16",
                "variant": "/workspace/embodiq/results/closed_loop_openvla7b_long_v1/fp8"
              }
            }
          }
        }
      }
    ],
    "comparisons": {
      "openvla|rtn": {
        "n": 2000,
        "n11": 1244,
        "n10": 295,
        "n01": 237,
        "n00": 224,
        "delta_sr": -0.029,
        "delta_ci95": [
          -0.05160340733500856,
          -0.006396592664991443
        ],
        "n10_rate": 0.1475,
        "p_value": 0.013389115934675786,
        "se": 0.011532562594670797,
        "n_dropped_unpaired": 0,
        "by_task": [
          {
            "suite": "libero_10",
            "task_id": 0,
            "n": 50,
            "n11": 19,
            "n10": 13,
            "n01": 7,
            "n00": 11,
            "delta_sr": -0.12,
            "n10_rate": 0.26
          },
          {
            "suite": "libero_10",
            "task_id": 1,
            "n": 50,
            "n11": 27,
            "n10": 8,
            "n01": 6,
            "n00": 9,
            "delta_sr": -0.04,
            "n10_rate": 0.16
          },
          {
            "suite": "libero_10",
            "task_id": 2,
            "n": 50,
            "n11": 10,
            "n10": 13,
            "n01": 11,
            "n00": 16,
            "delta_sr": -0.04,
            "n10_rate": 0.26
          },
          {
            "suite": "libero_10",
            "task_id": 3,
            "n": 50,
            "n11": 8,
            "n10": 11,
            "n01": 10,
            "n00": 21,
            "delta_sr": -0.02,
            "n10_rate": 0.22
          },
          {
            "suite": "libero_10",
            "task_id": 4,
            "n": 50,
            "n11": 7,
            "n10": 13,
            "n01": 11,
            "n00": 19,
            "delta_sr": -0.04,
            "n10_rate": 0.26
          },
          {
            "suite": "libero_10",
            "task_id": 5,
            "n": 50,
            "n11": 24,
            "n10": 11,
            "n01": 12,
            "n00": 3,
            "delta_sr": 0.02,
            "n10_rate": 0.22
          },
          {
            "suite": "libero_10",
            "task_id": 6,
            "n": 50,
            "n11": 12,
            "n10": 13,
            "n01": 8,
            "n00": 17,
            "delta_sr": -0.1,
            "n10_rate": 0.26
          },
          {
            "suite": "libero_10",
            "task_id": 7,
            "n": 50,
            "n11": 26,
            "n10": 6,
            "n01": 11,
            "n00": 7,
            "delta_sr": 0.1,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_10",
            "task_id": 8,
            "n": 50,
            "n11": 7,
            "n10": 10,
            "n01": 11,
            "n00": 22,
            "delta_sr": 0.02,
            "n10_rate": 0.2
          },
          {
            "suite": "libero_10",
            "task_id": 9,
            "n": 50,
            "n11": 13,
            "n10": 10,
            "n01": 11,
            "n00": 16,
            "delta_sr": 0.02,
            "n10_rate": 0.2
          },
          {
            "suite": "libero_goal",
            "task_id": 0,
            "n": 50,
            "n11": 12,
            "n10": 11,
            "n01": 12,
            "n00": 15,
            "delta_sr": 0.02,
            "n10_rate": 0.22
          },
          {
            "suite": "libero_goal",
            "task_id": 1,
            "n": 50,
            "n11": 38,
            "n10": 4,
            "n01": 7,
            "n00": 1,
            "delta_sr": 0.06,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_goal",
            "task_id": 2,
            "n": 50,
            "n11": 38,
            "n10": 5,
            "n01": 4,
            "n00": 3,
            "delta_sr": -0.02,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_goal",
            "task_id": 3,
            "n": 50,
            "n11": 11,
            "n10": 17,
            "n01": 11,
            "n00": 11,
            "delta_sr": -0.12,
            "n10_rate": 0.34
          },
          {
            "suite": "libero_goal",
            "task_id": 4,
            "n": 50,
            "n11": 41,
            "n10": 5,
            "n01": 3,
            "n00": 1,
            "delta_sr": -0.04,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_goal",
            "task_id": 5,
            "n": 50,
            "n11": 39,
            "n10": 4,
            "n01": 4,
            "n00": 3,
            "delta_sr": 0.0,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_goal",
            "task_id": 6,
            "n": 50,
            "n11": 33,
            "n10": 6,
            "n01": 6,
            "n00": 5,
            "delta_sr": 0.0,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_goal",
            "task_id": 7,
            "n": 50,
            "n11": 44,
            "n10": 2,
            "n01": 1,
            "n00": 3,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_goal",
            "task_id": 8,
            "n": 50,
            "n11": 40,
            "n10": 4,
            "n01": 5,
            "n00": 1,
            "delta_sr": 0.02,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_goal",
            "task_id": 9,
            "n": 50,
            "n11": 21,
            "n10": 16,
            "n01": 8,
            "n00": 5,
            "delta_sr": -0.16,
            "n10_rate": 0.32
          },
          {
            "suite": "libero_object",
            "task_id": 0,
            "n": 50,
            "n11": 39,
            "n10": 8,
            "n01": 3,
            "n00": 0,
            "delta_sr": -0.1,
            "n10_rate": 0.16
          },
          {
            "suite": "libero_object",
            "task_id": 1,
            "n": 50,
            "n11": 35,
            "n10": 6,
            "n01": 7,
            "n00": 2,
            "delta_sr": 0.02,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_object",
            "task_id": 2,
            "n": 50,
            "n11": 43,
            "n10": 3,
            "n01": 3,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_object",
            "task_id": 3,
            "n": 50,
            "n11": 25,
            "n10": 12,
            "n01": 7,
            "n00": 6,
            "delta_sr": -0.1,
            "n10_rate": 0.24
          },
          {
            "suite": "libero_object",
            "task_id": 4,
            "n": 50,
            "n11": 43,
            "n10": 2,
            "n01": 5,
            "n00": 0,
            "delta_sr": 0.06,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 5,
            "n": 50,
            "n11": 35,
            "n10": 8,
            "n01": 5,
            "n00": 2,
            "delta_sr": -0.06,
            "n10_rate": 0.16
          },
          {
            "suite": "libero_object",
            "task_id": 6,
            "n": 50,
            "n11": 40,
            "n10": 3,
            "n01": 5,
            "n00": 2,
            "delta_sr": 0.04,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_object",
            "task_id": 7,
            "n": 50,
            "n11": 46,
            "n10": 2,
            "n01": 2,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 8,
            "n": 50,
            "n11": 45,
            "n10": 2,
            "n01": 2,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 9,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 0,
            "n": 50,
            "n11": 42,
            "n10": 4,
            "n01": 3,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_spatial",
            "task_id": 1,
            "n": 50,
            "n11": 39,
            "n10": 5,
            "n01": 6,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_spatial",
            "task_id": 2,
            "n": 50,
            "n11": 43,
            "n10": 6,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.1,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_spatial",
            "task_id": 3,
            "n": 50,
            "n11": 46,
            "n10": 3,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_spatial",
            "task_id": 4,
            "n": 50,
            "n11": 25,
            "n10": 12,
            "n01": 7,
            "n00": 6,
            "delta_sr": -0.1,
            "n10_rate": 0.24
          },
          {
            "suite": "libero_spatial",
            "task_id": 5,
            "n": 50,
            "n11": 40,
            "n10": 7,
            "n01": 3,
            "n00": 0,
            "delta_sr": -0.08,
            "n10_rate": 0.14
          },
          {
            "suite": "libero_spatial",
            "task_id": 6,
            "n": 50,
            "n11": 47,
            "n10": 1,
            "n01": 2,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 7,
            "n": 50,
            "n11": 32,
            "n10": 13,
            "n01": 0,
            "n00": 5,
            "delta_sr": -0.26,
            "n10_rate": 0.26
          },
          {
            "suite": "libero_spatial",
            "task_id": 8,
            "n": 50,
            "n11": 36,
            "n10": 4,
            "n01": 5,
            "n00": 5,
            "delta_sr": 0.02,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_spatial",
            "task_id": 9,
            "n": 50,
            "n11": 25,
            "n10": 11,
            "n01": 10,
            "n00": 4,
            "delta_sr": -0.02,
            "n10_rate": 0.22
          }
        ],
        "max_n10_rate": 0.34,
        "gate": "FAIL",
        "gate_limit": 0.05,
        "validation": {
          "status": "VALID",
          "errors": [],
          "warnings": [
            "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
            "variant: unknown factors calibration_source, scope"
          ],
          "checks": {
            "factors": {
              "baseline": {
                "quantizer": "fp16",
                "scope": null,
                "format": null,
                "group_size": null,
                "calibration_source": null,
                "kernel": null
              },
              "variant": {
                "quantizer": "rtn",
                "scope": null,
                "format": "W4",
                "group_size": 128,
                "calibration_source": null,
                "kernel": "tinygemm"
              }
            },
            "coverage": {
              "baseline": 0,
              "variant": 0
            },
            "unpaired_count": 0,
            "checkpoint_sha256": "match",
            "split_overlap": 0
          },
          "unpaired_count": 0
        },
        "sources": {
          "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
          "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
        }
      },
      "openvla|rtn_mixed": {
        "n": 2000,
        "n11": 1260,
        "n10": 279,
        "n01": 250,
        "n00": 211,
        "delta_sr": -0.0145,
        "delta_ci95": [
          -0.03703958582221062,
          0.00803958582221062
        ],
        "n10_rate": 0.1395,
        "p_value": 0.22342035211003822,
        "se": 0.0115,
        "n_dropped_unpaired": 0,
        "by_task": [
          {
            "suite": "libero_10",
            "task_id": 0,
            "n": 50,
            "n11": 23,
            "n10": 9,
            "n01": 9,
            "n00": 9,
            "delta_sr": 0.0,
            "n10_rate": 0.18
          },
          {
            "suite": "libero_10",
            "task_id": 1,
            "n": 50,
            "n11": 29,
            "n10": 6,
            "n01": 8,
            "n00": 7,
            "delta_sr": 0.04,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_10",
            "task_id": 2,
            "n": 50,
            "n11": 10,
            "n10": 13,
            "n01": 15,
            "n00": 12,
            "delta_sr": 0.04,
            "n10_rate": 0.26
          },
          {
            "suite": "libero_10",
            "task_id": 3,
            "n": 50,
            "n11": 8,
            "n10": 11,
            "n01": 7,
            "n00": 24,
            "delta_sr": -0.08,
            "n10_rate": 0.22
          },
          {
            "suite": "libero_10",
            "task_id": 4,
            "n": 50,
            "n11": 10,
            "n10": 10,
            "n01": 8,
            "n00": 22,
            "delta_sr": -0.04,
            "n10_rate": 0.2
          },
          {
            "suite": "libero_10",
            "task_id": 5,
            "n": 50,
            "n11": 25,
            "n10": 10,
            "n01": 13,
            "n00": 2,
            "delta_sr": 0.06,
            "n10_rate": 0.2
          },
          {
            "suite": "libero_10",
            "task_id": 6,
            "n": 50,
            "n11": 15,
            "n10": 10,
            "n01": 14,
            "n00": 11,
            "delta_sr": 0.08,
            "n10_rate": 0.2
          },
          {
            "suite": "libero_10",
            "task_id": 7,
            "n": 50,
            "n11": 28,
            "n10": 4,
            "n01": 11,
            "n00": 7,
            "delta_sr": 0.14,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_10",
            "task_id": 8,
            "n": 50,
            "n11": 9,
            "n10": 8,
            "n01": 10,
            "n00": 23,
            "delta_sr": 0.04,
            "n10_rate": 0.16
          },
          {
            "suite": "libero_10",
            "task_id": 9,
            "n": 50,
            "n11": 13,
            "n10": 10,
            "n01": 17,
            "n00": 10,
            "delta_sr": 0.14,
            "n10_rate": 0.2
          },
          {
            "suite": "libero_goal",
            "task_id": 0,
            "n": 50,
            "n11": 11,
            "n10": 12,
            "n01": 15,
            "n00": 12,
            "delta_sr": 0.06,
            "n10_rate": 0.24
          },
          {
            "suite": "libero_goal",
            "task_id": 1,
            "n": 50,
            "n11": 40,
            "n10": 2,
            "n01": 7,
            "n00": 1,
            "delta_sr": 0.1,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_goal",
            "task_id": 2,
            "n": 50,
            "n11": 38,
            "n10": 5,
            "n01": 5,
            "n00": 2,
            "delta_sr": 0.0,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_goal",
            "task_id": 3,
            "n": 50,
            "n11": 9,
            "n10": 19,
            "n01": 9,
            "n00": 13,
            "delta_sr": -0.2,
            "n10_rate": 0.38
          },
          {
            "suite": "libero_goal",
            "task_id": 4,
            "n": 50,
            "n11": 40,
            "n10": 6,
            "n01": 4,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_goal",
            "task_id": 5,
            "n": 50,
            "n11": 39,
            "n10": 4,
            "n01": 5,
            "n00": 2,
            "delta_sr": 0.02,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_goal",
            "task_id": 6,
            "n": 50,
            "n11": 31,
            "n10": 8,
            "n01": 5,
            "n00": 6,
            "delta_sr": -0.06,
            "n10_rate": 0.16
          },
          {
            "suite": "libero_goal",
            "task_id": 7,
            "n": 50,
            "n11": 43,
            "n10": 3,
            "n01": 3,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_goal",
            "task_id": 8,
            "n": 50,
            "n11": 37,
            "n10": 7,
            "n01": 5,
            "n00": 1,
            "delta_sr": -0.04,
            "n10_rate": 0.14
          },
          {
            "suite": "libero_goal",
            "task_id": 9,
            "n": 50,
            "n11": 20,
            "n10": 17,
            "n01": 5,
            "n00": 8,
            "delta_sr": -0.24,
            "n10_rate": 0.34
          },
          {
            "suite": "libero_object",
            "task_id": 0,
            "n": 50,
            "n11": 39,
            "n10": 8,
            "n01": 2,
            "n00": 1,
            "delta_sr": -0.12,
            "n10_rate": 0.16
          },
          {
            "suite": "libero_object",
            "task_id": 1,
            "n": 50,
            "n11": 33,
            "n10": 8,
            "n01": 7,
            "n00": 2,
            "delta_sr": -0.02,
            "n10_rate": 0.16
          },
          {
            "suite": "libero_object",
            "task_id": 2,
            "n": 50,
            "n11": 44,
            "n10": 2,
            "n01": 4,
            "n00": 0,
            "delta_sr": 0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 3,
            "n": 50,
            "n11": 21,
            "n10": 16,
            "n01": 5,
            "n00": 8,
            "delta_sr": -0.22,
            "n10_rate": 0.32
          },
          {
            "suite": "libero_object",
            "task_id": 4,
            "n": 50,
            "n11": 42,
            "n10": 3,
            "n01": 4,
            "n00": 1,
            "delta_sr": 0.02,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_object",
            "task_id": 5,
            "n": 50,
            "n11": 38,
            "n10": 5,
            "n01": 7,
            "n00": 0,
            "delta_sr": 0.04,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_object",
            "task_id": 6,
            "n": 50,
            "n11": 41,
            "n10": 2,
            "n01": 7,
            "n00": 0,
            "delta_sr": 0.1,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 7,
            "n": 50,
            "n11": 46,
            "n10": 2,
            "n01": 2,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 8,
            "n": 50,
            "n11": 44,
            "n10": 3,
            "n01": 2,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_object",
            "task_id": 9,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 0,
            "n": 50,
            "n11": 38,
            "n10": 8,
            "n01": 2,
            "n00": 2,
            "delta_sr": -0.12,
            "n10_rate": 0.16
          },
          {
            "suite": "libero_spatial",
            "task_id": 1,
            "n": 50,
            "n11": 42,
            "n10": 2,
            "n01": 4,
            "n00": 2,
            "delta_sr": 0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 2,
            "n": 50,
            "n11": 44,
            "n10": 5,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.08,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_spatial",
            "task_id": 3,
            "n": 50,
            "n11": 46,
            "n10": 3,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_spatial",
            "task_id": 4,
            "n": 50,
            "n11": 24,
            "n10": 13,
            "n01": 5,
            "n00": 8,
            "delta_sr": -0.16,
            "n10_rate": 0.26
          },
          {
            "suite": "libero_spatial",
            "task_id": 5,
            "n": 50,
            "n11": 42,
            "n10": 5,
            "n01": 3,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_spatial",
            "task_id": 6,
            "n": 50,
            "n11": 46,
            "n10": 2,
            "n01": 2,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 7,
            "n": 50,
            "n11": 43,
            "n10": 2,
            "n01": 1,
            "n00": 4,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 8,
            "n": 50,
            "n11": 36,
            "n10": 4,
            "n01": 8,
            "n00": 2,
            "delta_sr": 0.08,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_spatial",
            "task_id": 9,
            "n": 50,
            "n11": 25,
            "n10": 11,
            "n01": 7,
            "n00": 7,
            "delta_sr": -0.08,
            "n10_rate": 0.22
          }
        ],
        "max_n10_rate": 0.38,
        "gate": "FAIL",
        "gate_limit": 0.05,
        "validation": {
          "status": "VALID",
          "errors": [],
          "warnings": [
            "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
            "variant: unknown factors calibration_source, scope"
          ],
          "checks": {
            "factors": {
              "baseline": {
                "quantizer": "fp16",
                "scope": null,
                "format": null,
                "group_size": null,
                "calibration_source": null,
                "kernel": null
              },
              "variant": {
                "quantizer": "rtn_mixed",
                "scope": null,
                "format": "W4",
                "group_size": 128,
                "calibration_source": null,
                "kernel": "tinygemm"
              }
            },
            "coverage": {
              "baseline": 0,
              "variant": 0
            },
            "unpaired_count": 0,
            "checkpoint_sha256": "match",
            "split_overlap": 0
          },
          "unpaired_count": 0
        },
        "sources": {
          "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
          "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
        }
      },
      "openvla|awq": {
        "n": 2000,
        "n11": 1306,
        "n10": 233,
        "n01": 250,
        "n00": 211,
        "delta_sr": 0.0085,
        "delta_ci95": [
          -0.013037319995737994,
          0.030037319995737995
        ],
        "n10_rate": 0.1165,
        "p_value": 0.466634522952991,
        "se": 0.010988630487917955,
        "n_dropped_unpaired": 0,
        "by_task": [
          {
            "suite": "libero_10",
            "task_id": 0,
            "n": 50,
            "n11": 23,
            "n10": 9,
            "n01": 8,
            "n00": 10,
            "delta_sr": -0.02,
            "n10_rate": 0.18
          },
          {
            "suite": "libero_10",
            "task_id": 1,
            "n": 50,
            "n11": 29,
            "n10": 6,
            "n01": 9,
            "n00": 6,
            "delta_sr": 0.06,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_10",
            "task_id": 2,
            "n": 50,
            "n11": 14,
            "n10": 9,
            "n01": 16,
            "n00": 11,
            "delta_sr": 0.14,
            "n10_rate": 0.18
          },
          {
            "suite": "libero_10",
            "task_id": 3,
            "n": 50,
            "n11": 10,
            "n10": 9,
            "n01": 7,
            "n00": 24,
            "delta_sr": -0.04,
            "n10_rate": 0.18
          },
          {
            "suite": "libero_10",
            "task_id": 4,
            "n": 50,
            "n11": 13,
            "n10": 7,
            "n01": 14,
            "n00": 16,
            "delta_sr": 0.14,
            "n10_rate": 0.14
          },
          {
            "suite": "libero_10",
            "task_id": 5,
            "n": 50,
            "n11": 29,
            "n10": 6,
            "n01": 13,
            "n00": 2,
            "delta_sr": 0.14,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_10",
            "task_id": 6,
            "n": 50,
            "n11": 17,
            "n10": 8,
            "n01": 7,
            "n00": 18,
            "delta_sr": -0.02,
            "n10_rate": 0.16
          },
          {
            "suite": "libero_10",
            "task_id": 7,
            "n": 50,
            "n11": 22,
            "n10": 10,
            "n01": 11,
            "n00": 7,
            "delta_sr": 0.02,
            "n10_rate": 0.2
          },
          {
            "suite": "libero_10",
            "task_id": 8,
            "n": 50,
            "n11": 6,
            "n10": 11,
            "n01": 17,
            "n00": 16,
            "delta_sr": 0.12,
            "n10_rate": 0.22
          },
          {
            "suite": "libero_10",
            "task_id": 9,
            "n": 50,
            "n11": 11,
            "n10": 12,
            "n01": 12,
            "n00": 15,
            "delta_sr": 0.0,
            "n10_rate": 0.24
          },
          {
            "suite": "libero_goal",
            "task_id": 0,
            "n": 50,
            "n11": 19,
            "n10": 4,
            "n01": 11,
            "n00": 16,
            "delta_sr": 0.14,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_goal",
            "task_id": 1,
            "n": 50,
            "n11": 38,
            "n10": 4,
            "n01": 6,
            "n00": 2,
            "delta_sr": 0.04,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_goal",
            "task_id": 2,
            "n": 50,
            "n11": 38,
            "n10": 5,
            "n01": 4,
            "n00": 3,
            "delta_sr": -0.02,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_goal",
            "task_id": 3,
            "n": 50,
            "n11": 15,
            "n10": 13,
            "n01": 10,
            "n00": 12,
            "delta_sr": -0.06,
            "n10_rate": 0.26
          },
          {
            "suite": "libero_goal",
            "task_id": 4,
            "n": 50,
            "n11": 43,
            "n10": 3,
            "n01": 2,
            "n00": 2,
            "delta_sr": -0.02,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_goal",
            "task_id": 5,
            "n": 50,
            "n11": 40,
            "n10": 3,
            "n01": 4,
            "n00": 3,
            "delta_sr": 0.02,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_goal",
            "task_id": 6,
            "n": 50,
            "n11": 33,
            "n10": 6,
            "n01": 4,
            "n00": 7,
            "delta_sr": -0.04,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_goal",
            "task_id": 7,
            "n": 50,
            "n11": 46,
            "n10": 0,
            "n01": 2,
            "n00": 2,
            "delta_sr": 0.04,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 8,
            "n": 50,
            "n11": 38,
            "n10": 6,
            "n01": 4,
            "n00": 2,
            "delta_sr": -0.04,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_goal",
            "task_id": 9,
            "n": 50,
            "n11": 22,
            "n10": 15,
            "n01": 8,
            "n00": 5,
            "delta_sr": -0.14,
            "n10_rate": 0.3
          },
          {
            "suite": "libero_object",
            "task_id": 0,
            "n": 50,
            "n11": 44,
            "n10": 3,
            "n01": 3,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_object",
            "task_id": 1,
            "n": 50,
            "n11": 37,
            "n10": 4,
            "n01": 7,
            "n00": 2,
            "delta_sr": 0.06,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_object",
            "task_id": 2,
            "n": 50,
            "n11": 42,
            "n10": 4,
            "n01": 3,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_object",
            "task_id": 3,
            "n": 50,
            "n11": 30,
            "n10": 7,
            "n01": 6,
            "n00": 7,
            "delta_sr": -0.02,
            "n10_rate": 0.14
          },
          {
            "suite": "libero_object",
            "task_id": 4,
            "n": 50,
            "n11": 39,
            "n10": 6,
            "n01": 4,
            "n00": 1,
            "delta_sr": -0.04,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_object",
            "task_id": 5,
            "n": 50,
            "n11": 35,
            "n10": 8,
            "n01": 7,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.16
          },
          {
            "suite": "libero_object",
            "task_id": 6,
            "n": 50,
            "n11": 37,
            "n10": 6,
            "n01": 6,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_object",
            "task_id": 7,
            "n": 50,
            "n11": 46,
            "n10": 2,
            "n01": 1,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 8,
            "n": 50,
            "n11": 44,
            "n10": 3,
            "n01": 3,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_object",
            "task_id": 9,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 0,
            "n": 50,
            "n11": 45,
            "n10": 1,
            "n01": 3,
            "n00": 1,
            "delta_sr": 0.04,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 1,
            "n": 50,
            "n11": 42,
            "n10": 2,
            "n01": 6,
            "n00": 0,
            "delta_sr": 0.08,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 2,
            "n": 50,
            "n11": 44,
            "n10": 5,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.08,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_spatial",
            "task_id": 3,
            "n": 50,
            "n11": 45,
            "n10": 4,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.06,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_spatial",
            "task_id": 4,
            "n": 50,
            "n11": 29,
            "n10": 8,
            "n01": 5,
            "n00": 8,
            "delta_sr": -0.06,
            "n10_rate": 0.16
          },
          {
            "suite": "libero_spatial",
            "task_id": 5,
            "n": 50,
            "n11": 45,
            "n10": 2,
            "n01": 3,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 6,
            "n": 50,
            "n11": 45,
            "n10": 3,
            "n01": 2,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_spatial",
            "task_id": 7,
            "n": 50,
            "n11": 42,
            "n10": 3,
            "n01": 1,
            "n00": 4,
            "delta_sr": -0.04,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_spatial",
            "task_id": 8,
            "n": 50,
            "n11": 33,
            "n10": 7,
            "n01": 7,
            "n00": 3,
            "delta_sr": 0.0,
            "n10_rate": 0.14
          },
          {
            "suite": "libero_spatial",
            "task_id": 9,
            "n": 50,
            "n11": 28,
            "n10": 8,
            "n01": 11,
            "n00": 3,
            "delta_sr": 0.06,
            "n10_rate": 0.16
          }
        ],
        "max_n10_rate": 0.3,
        "gate": "FAIL",
        "gate_limit": 0.05,
        "validation": {
          "status": "VALID",
          "errors": [],
          "warnings": [
            "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
            "variant: unknown factors calibration_source, scope"
          ],
          "checks": {
            "factors": {
              "baseline": {
                "quantizer": "fp16",
                "scope": null,
                "format": null,
                "group_size": null,
                "calibration_source": null,
                "kernel": null
              },
              "variant": {
                "quantizer": "awq",
                "scope": null,
                "format": "W4",
                "group_size": 128,
                "calibration_source": null,
                "kernel": "tinygemm"
              }
            },
            "coverage": {
              "baseline": 0,
              "variant": 0
            },
            "unpaired_count": 0,
            "checkpoint_sha256": "match",
            "split_overlap": 0
          },
          "unpaired_count": 0
        },
        "sources": {
          "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
          "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
        }
      },
      "vla_adapter|rtn": {
        "n": 2000,
        "n11": 1844,
        "n10": 108,
        "n01": 33,
        "n00": 15,
        "delta_sr": -0.0375,
        "delta_ci95": [
          -0.04913664141535125,
          -0.02586335858464875
        ],
        "n10_rate": 0.054,
        "p_value": 1.6862794099851315e-10,
        "se": 0.005937171043518958,
        "n_dropped_unpaired": 0,
        "by_task": [
          {
            "suite": "libero_10",
            "task_id": 0,
            "n": 50,
            "n11": 44,
            "n10": 2,
            "n01": 1,
            "n00": 3,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_10",
            "task_id": 1,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 0,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 2,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 3,
            "n": 50,
            "n11": 41,
            "n10": 6,
            "n01": 3,
            "n00": 0,
            "delta_sr": -0.06,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_10",
            "task_id": 4,
            "n": 50,
            "n11": 40,
            "n10": 5,
            "n01": 3,
            "n00": 2,
            "delta_sr": -0.04,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_10",
            "task_id": 5,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 6,
            "n": 50,
            "n11": 41,
            "n10": 3,
            "n01": 4,
            "n00": 2,
            "delta_sr": 0.02,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_10",
            "task_id": 7,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 8,
            "n": 50,
            "n11": 48,
            "n10": 0,
            "n01": 1,
            "n00": 1,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 9,
            "n": 50,
            "n11": 46,
            "n10": 3,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_goal",
            "task_id": 0,
            "n": 50,
            "n11": 40,
            "n10": 9,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.16,
            "n10_rate": 0.18
          },
          {
            "suite": "libero_goal",
            "task_id": 1,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 2,
            "n": 50,
            "n11": 42,
            "n10": 4,
            "n01": 3,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_goal",
            "task_id": 3,
            "n": 50,
            "n11": 37,
            "n10": 12,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.22,
            "n10_rate": 0.24
          },
          {
            "suite": "libero_goal",
            "task_id": 4,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 5,
            "n": 50,
            "n11": 42,
            "n10": 7,
            "n01": 0,
            "n00": 1,
            "delta_sr": -0.14,
            "n10_rate": 0.14
          },
          {
            "suite": "libero_goal",
            "task_id": 6,
            "n": 50,
            "n11": 26,
            "n10": 21,
            "n01": 2,
            "n00": 1,
            "delta_sr": -0.38,
            "n10_rate": 0.42
          },
          {
            "suite": "libero_goal",
            "task_id": 7,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 8,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 9,
            "n": 50,
            "n11": 46,
            "n10": 3,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_object",
            "task_id": 0,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 1,
            "n": 50,
            "n11": 48,
            "n10": 2,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 2,
            "n": 50,
            "n11": 48,
            "n10": 2,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 3,
            "n": 50,
            "n11": 38,
            "n10": 11,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.2,
            "n10_rate": 0.22
          },
          {
            "suite": "libero_object",
            "task_id": 4,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 5,
            "n": 50,
            "n11": 48,
            "n10": 2,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 6,
            "n": 50,
            "n11": 47,
            "n10": 3,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.06,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_object",
            "task_id": 7,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 8,
            "n": 50,
            "n11": 47,
            "n10": 3,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.06,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_object",
            "task_id": 9,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 0,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 1,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 2,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 3,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 4,
            "n": 50,
            "n11": 47,
            "n10": 1,
            "n01": 2,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 5,
            "n": 50,
            "n11": 47,
            "n10": 2,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 6,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 7,
            "n": 50,
            "n11": 47,
            "n10": 0,
            "n01": 0,
            "n00": 3,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 8,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 9,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          }
        ],
        "max_n10_rate": 0.42,
        "gate": "FAIL",
        "gate_limit": 0.05,
        "validation": {
          "status": "VALID",
          "errors": [],
          "warnings": [
            "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
            "variant: unknown factors calibration_source, scope"
          ],
          "checks": {
            "factors": {
              "baseline": {
                "quantizer": "fp16",
                "scope": null,
                "format": null,
                "group_size": null,
                "calibration_source": null,
                "kernel": null
              },
              "variant": {
                "quantizer": "rtn",
                "scope": null,
                "format": "W4",
                "group_size": 128,
                "calibration_source": null,
                "kernel": "tinygemm"
              }
            },
            "coverage": {
              "baseline": 0,
              "variant": 0
            },
            "unpaired_count": 0,
            "checkpoint_sha256": "match",
            "split_overlap": 0
          },
          "unpaired_count": 0
        },
        "sources": {
          "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
          "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
        }
      },
      "vla_adapter|rtn_mixed": {
        "n": 2000,
        "n11": 1910,
        "n10": 42,
        "n01": 33,
        "n00": 15,
        "delta_sr": -0.0045,
        "delta_ci95": [
          -0.012986893005571286,
          0.003986893005571287
        ],
        "n10_rate": 0.021,
        "p_value": 0.3556992390814875,
        "se": 0.004330127018922193,
        "n_dropped_unpaired": 0,
        "by_task": [
          {
            "suite": "libero_10",
            "task_id": 0,
            "n": 50,
            "n11": 44,
            "n10": 2,
            "n01": 2,
            "n00": 2,
            "delta_sr": 0.0,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_10",
            "task_id": 1,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 2,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 3,
            "n": 50,
            "n11": 42,
            "n10": 5,
            "n01": 1,
            "n00": 2,
            "delta_sr": -0.08,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_10",
            "task_id": 4,
            "n": 50,
            "n11": 41,
            "n10": 4,
            "n01": 3,
            "n00": 2,
            "delta_sr": -0.02,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_10",
            "task_id": 5,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 6,
            "n": 50,
            "n11": 38,
            "n10": 6,
            "n01": 4,
            "n00": 2,
            "delta_sr": -0.04,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_10",
            "task_id": 7,
            "n": 50,
            "n11": 47,
            "n10": 2,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_10",
            "task_id": 8,
            "n": 50,
            "n11": 47,
            "n10": 1,
            "n01": 0,
            "n00": 2,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 9,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 0,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 1,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 2,
            "n": 50,
            "n11": 43,
            "n10": 3,
            "n01": 4,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_goal",
            "task_id": 3,
            "n": 50,
            "n11": 44,
            "n10": 5,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.08,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_goal",
            "task_id": 4,
            "n": 50,
            "n11": 47,
            "n10": 3,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.06,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_goal",
            "task_id": 5,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 6,
            "n": 50,
            "n11": 46,
            "n10": 1,
            "n01": 3,
            "n00": 0,
            "delta_sr": 0.04,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 7,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 8,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 9,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 0,
            "n": 50,
            "n11": 48,
            "n10": 2,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 1,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 2,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 3,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 4,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_object",
            "task_id": 5,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 6,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 7,
            "n": 50,
            "n11": 47,
            "n10": 2,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 8,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 9,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 0,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 1,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 2,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 3,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 4,
            "n": 50,
            "n11": 47,
            "n10": 1,
            "n01": 0,
            "n00": 2,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 5,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 6,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 7,
            "n": 50,
            "n11": 46,
            "n10": 1,
            "n01": 0,
            "n00": 3,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 8,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 9,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          }
        ],
        "max_n10_rate": 0.12,
        "gate": "FAIL",
        "gate_limit": 0.05,
        "validation": {
          "status": "VALID",
          "errors": [],
          "warnings": [
            "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
            "variant: unknown factors calibration_source, scope"
          ],
          "checks": {
            "factors": {
              "baseline": {
                "quantizer": "fp16",
                "scope": null,
                "format": null,
                "group_size": null,
                "calibration_source": null,
                "kernel": null
              },
              "variant": {
                "quantizer": "rtn_mixed",
                "scope": null,
                "format": "W4",
                "group_size": 128,
                "calibration_source": null,
                "kernel": "tinygemm"
              }
            },
            "coverage": {
              "baseline": 0,
              "variant": 0
            },
            "unpaired_count": 0,
            "checkpoint_sha256": "match",
            "split_overlap": 0
          },
          "unpaired_count": 0
        },
        "sources": {
          "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
          "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
        }
      },
      "vla_adapter|awq": {
        "n": 2000,
        "n11": 1909,
        "n10": 43,
        "n01": 33,
        "n00": 15,
        "delta_sr": -0.005,
        "delta_ci95": [
          -0.013543284941589413,
          0.003543284941589412
        ],
        "n10_rate": 0.0215,
        "p_value": 0.3018724904870077,
        "se": 0.004358898943540674,
        "n_dropped_unpaired": 0,
        "by_task": [
          {
            "suite": "libero_10",
            "task_id": 0,
            "n": 50,
            "n11": 45,
            "n10": 1,
            "n01": 2,
            "n00": 2,
            "delta_sr": 0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 1,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 2,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 3,
            "n": 50,
            "n11": 44,
            "n10": 3,
            "n01": 2,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_10",
            "task_id": 4,
            "n": 50,
            "n11": 42,
            "n10": 3,
            "n01": 3,
            "n00": 2,
            "delta_sr": 0.0,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_10",
            "task_id": 5,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 6,
            "n": 50,
            "n11": 42,
            "n10": 2,
            "n01": 5,
            "n00": 1,
            "delta_sr": 0.06,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_10",
            "task_id": 7,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 8,
            "n": 50,
            "n11": 47,
            "n10": 1,
            "n01": 1,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 9,
            "n": 50,
            "n11": 46,
            "n10": 3,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_goal",
            "task_id": 0,
            "n": 50,
            "n11": 47,
            "n10": 2,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_goal",
            "task_id": 1,
            "n": 50,
            "n11": 46,
            "n10": 3,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_goal",
            "task_id": 2,
            "n": 50,
            "n11": 45,
            "n10": 1,
            "n01": 3,
            "n00": 1,
            "delta_sr": 0.04,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 3,
            "n": 50,
            "n11": 46,
            "n10": 3,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_goal",
            "task_id": 4,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 5,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 6,
            "n": 50,
            "n11": 42,
            "n10": 5,
            "n01": 3,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_goal",
            "task_id": 7,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 8,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 9,
            "n": 50,
            "n11": 45,
            "n10": 4,
            "n01": 0,
            "n00": 1,
            "delta_sr": -0.08,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_object",
            "task_id": 0,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 1,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 2,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 3,
            "n": 50,
            "n11": 43,
            "n10": 6,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.1,
            "n10_rate": 0.12
          },
          {
            "suite": "libero_object",
            "task_id": 4,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 5,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 6,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 7,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 8,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 9,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 0,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 1,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 0,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 2,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 3,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 4,
            "n": 50,
            "n11": 47,
            "n10": 1,
            "n01": 0,
            "n00": 2,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 5,
            "n": 50,
            "n11": 47,
            "n10": 2,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 6,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 7,
            "n": 50,
            "n11": 47,
            "n10": 0,
            "n01": 0,
            "n00": 3,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 8,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 9,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          }
        ],
        "max_n10_rate": 0.12,
        "gate": "FAIL",
        "gate_limit": 0.05,
        "validation": {
          "status": "VALID",
          "errors": [],
          "warnings": [
            "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
            "variant: unknown factors calibration_source, scope"
          ],
          "checks": {
            "factors": {
              "baseline": {
                "quantizer": "fp16",
                "scope": null,
                "format": null,
                "group_size": null,
                "calibration_source": null,
                "kernel": null
              },
              "variant": {
                "quantizer": "awq",
                "scope": null,
                "format": "W4",
                "group_size": 128,
                "calibration_source": null,
                "kernel": "tinygemm"
              }
            },
            "coverage": {
              "baseline": 0,
              "variant": 0
            },
            "unpaired_count": 0,
            "checkpoint_sha256": "match",
            "split_overlap": 0
          },
          "unpaired_count": 0
        },
        "sources": {
          "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
          "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
        }
      },
      "fastwam|rtn": {
        "n": 2000,
        "n11": 1902,
        "n10": 33,
        "n01": 35,
        "n00": 30,
        "delta_sr": 0.001,
        "delta_ci95": [
          -0.007081138530665102,
          0.009081138530665101
        ],
        "n10_rate": 0.0165,
        "p_value": 0.9035973456835125,
        "se": 0.00412310562561766,
        "n_dropped_unpaired": 0,
        "by_task": [
          {
            "suite": "libero_10",
            "task_id": 0,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 0,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 1,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 2,
            "n": 50,
            "n11": 45,
            "n10": 0,
            "n01": 3,
            "n00": 2,
            "delta_sr": 0.06,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 3,
            "n": 50,
            "n11": 46,
            "n10": 1,
            "n01": 1,
            "n00": 2,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 4,
            "n": 50,
            "n11": 39,
            "n10": 5,
            "n01": 3,
            "n00": 3,
            "delta_sr": -0.04,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_10",
            "task_id": 5,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 6,
            "n": 50,
            "n11": 42,
            "n10": 0,
            "n01": 2,
            "n00": 6,
            "delta_sr": 0.04,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 7,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 0,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 8,
            "n": 50,
            "n11": 43,
            "n10": 2,
            "n01": 4,
            "n00": 1,
            "delta_sr": 0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_10",
            "task_id": 9,
            "n": 50,
            "n11": 46,
            "n10": 1,
            "n01": 2,
            "n00": 1,
            "delta_sr": 0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 0,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 1,
            "n": 50,
            "n11": 47,
            "n10": 2,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_goal",
            "task_id": 2,
            "n": 50,
            "n11": 48,
            "n10": 2,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_goal",
            "task_id": 3,
            "n": 50,
            "n11": 46,
            "n10": 1,
            "n01": 1,
            "n00": 2,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 4,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 5,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 6,
            "n": 50,
            "n11": 45,
            "n10": 1,
            "n01": 2,
            "n00": 2,
            "delta_sr": 0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 7,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 8,
            "n": 50,
            "n11": 48,
            "n10": 0,
            "n01": 2,
            "n00": 0,
            "delta_sr": 0.04,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 9,
            "n": 50,
            "n11": 47,
            "n10": 1,
            "n01": 0,
            "n00": 2,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_object",
            "task_id": 0,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 1,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 2,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 3,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 4,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 5,
            "n": 50,
            "n11": 46,
            "n10": 1,
            "n01": 2,
            "n00": 1,
            "delta_sr": 0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_object",
            "task_id": 6,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_object",
            "task_id": 7,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 8,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 9,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 0,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 0,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 1,
            "n": 50,
            "n11": 47,
            "n10": 2,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 2,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 0,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 3,
            "n": 50,
            "n11": 45,
            "n10": 3,
            "n01": 2,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_spatial",
            "task_id": 4,
            "n": 50,
            "n11": 46,
            "n10": 0,
            "n01": 1,
            "n00": 3,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 5,
            "n": 50,
            "n11": 46,
            "n10": 2,
            "n01": 1,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 6,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 7,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 8,
            "n": 50,
            "n11": 47,
            "n10": 3,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.06,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_spatial",
            "task_id": 9,
            "n": 50,
            "n11": 45,
            "n10": 1,
            "n01": 4,
            "n00": 0,
            "delta_sr": 0.06,
            "n10_rate": 0.02
          }
        ],
        "max_n10_rate": 0.1,
        "gate": "FAIL",
        "gate_limit": 0.05,
        "validation": {
          "status": "VALID",
          "errors": [],
          "warnings": [
            "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
            "variant: unknown factors calibration_source, scope"
          ],
          "checks": {
            "factors": {
              "baseline": {
                "quantizer": "fp16",
                "scope": null,
                "format": null,
                "group_size": null,
                "calibration_source": null,
                "kernel": null
              },
              "variant": {
                "quantizer": "rtn",
                "scope": null,
                "format": "W4",
                "group_size": 128,
                "calibration_source": null,
                "kernel": "tinygemm"
              }
            },
            "coverage": {
              "baseline": 0,
              "variant": 0
            },
            "unpaired_count": 0,
            "checkpoint_sha256": "match",
            "split_overlap": 0
          },
          "unpaired_count": 0
        },
        "sources": {
          "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
          "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
        }
      },
      "fastwam|rtn_mixed": {
        "n": 2000,
        "n11": 1895,
        "n10": 40,
        "n01": 32,
        "n00": 33,
        "delta_sr": -0.004,
        "delta_ci95": [
          -0.012315422946098067,
          0.004315422946098067
        ],
        "n10_rate": 0.02,
        "p_value": 0.4095793959270717,
        "se": 0.004242640687119285,
        "n_dropped_unpaired": 0,
        "by_task": [
          {
            "suite": "libero_10",
            "task_id": 0,
            "n": 50,
            "n11": 46,
            "n10": 3,
            "n01": 0,
            "n00": 1,
            "delta_sr": -0.06,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_10",
            "task_id": 1,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 2,
            "n": 50,
            "n11": 44,
            "n10": 1,
            "n01": 1,
            "n00": 4,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 3,
            "n": 50,
            "n11": 46,
            "n10": 1,
            "n01": 3,
            "n00": 0,
            "delta_sr": 0.04,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 4,
            "n": 50,
            "n11": 40,
            "n10": 4,
            "n01": 2,
            "n00": 4,
            "delta_sr": -0.04,
            "n10_rate": 0.08
          },
          {
            "suite": "libero_10",
            "task_id": 5,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 6,
            "n": 50,
            "n11": 40,
            "n10": 2,
            "n01": 3,
            "n00": 5,
            "delta_sr": 0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_10",
            "task_id": 7,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 0,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_10",
            "task_id": 8,
            "n": 50,
            "n11": 40,
            "n10": 5,
            "n01": 3,
            "n00": 2,
            "delta_sr": -0.04,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_10",
            "task_id": 9,
            "n": 50,
            "n11": 45,
            "n10": 2,
            "n01": 2,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_goal",
            "task_id": 0,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 1,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 0,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 2,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 3,
            "n": 50,
            "n11": 46,
            "n10": 1,
            "n01": 1,
            "n00": 2,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 4,
            "n": 50,
            "n11": 48,
            "n10": 1,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 5,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 6,
            "n": 50,
            "n11": 46,
            "n10": 0,
            "n01": 2,
            "n00": 2,
            "delta_sr": 0.04,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 7,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 8,
            "n": 50,
            "n11": 47,
            "n10": 1,
            "n01": 2,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 9,
            "n": 50,
            "n11": 46,
            "n10": 2,
            "n01": 0,
            "n00": 2,
            "delta_sr": -0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 0,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 1,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 2,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_object",
            "task_id": 3,
            "n": 50,
            "n11": 47,
            "n10": 2,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 4,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 5,
            "n": 50,
            "n11": 46,
            "n10": 1,
            "n01": 2,
            "n00": 1,
            "delta_sr": 0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_object",
            "task_id": 6,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 7,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 8,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 9,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 0,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 0,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 1,
            "n": 50,
            "n11": 47,
            "n10": 2,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 2,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 0,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 3,
            "n": 50,
            "n11": 48,
            "n10": 0,
            "n01": 2,
            "n00": 0,
            "delta_sr": 0.04,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 4,
            "n": 50,
            "n11": 46,
            "n10": 0,
            "n01": 1,
            "n00": 3,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 5,
            "n": 50,
            "n11": 45,
            "n10": 3,
            "n01": 1,
            "n00": 1,
            "delta_sr": -0.04,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_spatial",
            "task_id": 6,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 7,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 8,
            "n": 50,
            "n11": 47,
            "n10": 3,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.06,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_spatial",
            "task_id": 9,
            "n": 50,
            "n11": 45,
            "n10": 1,
            "n01": 3,
            "n00": 1,
            "delta_sr": 0.04,
            "n10_rate": 0.02
          }
        ],
        "max_n10_rate": 0.1,
        "gate": "FAIL",
        "gate_limit": 0.05,
        "validation": {
          "status": "VALID",
          "errors": [],
          "warnings": [
            "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
            "variant: unknown factors calibration_source, scope"
          ],
          "checks": {
            "factors": {
              "baseline": {
                "quantizer": "fp16",
                "scope": null,
                "format": null,
                "group_size": null,
                "calibration_source": null,
                "kernel": null
              },
              "variant": {
                "quantizer": "rtn_mixed",
                "scope": null,
                "format": "W4",
                "group_size": 128,
                "calibration_source": null,
                "kernel": "tinygemm"
              }
            },
            "coverage": {
              "baseline": 0,
              "variant": 0
            },
            "unpaired_count": 0,
            "checkpoint_sha256": "match",
            "split_overlap": 0
          },
          "unpaired_count": 0
        },
        "sources": {
          "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
          "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
        }
      },
      "fastwam|awq": {
        "n": 2000,
        "n11": 1886,
        "n10": 49,
        "n01": 31,
        "n00": 34,
        "delta_sr": -0.009,
        "delta_ci95": [
          -0.017765225405765816,
          -0.0002347745942341828
        ],
        "n10_rate": 0.0245,
        "p_value": 0.05666442634512114,
        "se": 0.00447213595499958,
        "n_dropped_unpaired": 0,
        "by_task": [
          {
            "suite": "libero_10",
            "task_id": 0,
            "n": 50,
            "n11": 46,
            "n10": 3,
            "n01": 0,
            "n00": 1,
            "delta_sr": -0.06,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_10",
            "task_id": 1,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 2,
            "n": 50,
            "n11": 45,
            "n10": 0,
            "n01": 0,
            "n00": 5,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 3,
            "n": 50,
            "n11": 45,
            "n10": 2,
            "n01": 1,
            "n00": 2,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_10",
            "task_id": 4,
            "n": 50,
            "n11": 34,
            "n10": 10,
            "n01": 3,
            "n00": 3,
            "delta_sr": -0.14,
            "n10_rate": 0.2
          },
          {
            "suite": "libero_10",
            "task_id": 5,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 6,
            "n": 50,
            "n11": 40,
            "n10": 2,
            "n01": 4,
            "n00": 4,
            "delta_sr": 0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_10",
            "task_id": 7,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 0,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_10",
            "task_id": 8,
            "n": 50,
            "n11": 40,
            "n10": 5,
            "n01": 4,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.1
          },
          {
            "suite": "libero_10",
            "task_id": 9,
            "n": 50,
            "n11": 45,
            "n10": 2,
            "n01": 1,
            "n00": 2,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_goal",
            "task_id": 0,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 1,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 0,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 2,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 3,
            "n": 50,
            "n11": 44,
            "n10": 3,
            "n01": 0,
            "n00": 3,
            "delta_sr": -0.06,
            "n10_rate": 0.06
          },
          {
            "suite": "libero_goal",
            "task_id": 4,
            "n": 50,
            "n11": 47,
            "n10": 2,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_goal",
            "task_id": 5,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 6,
            "n": 50,
            "n11": 46,
            "n10": 0,
            "n01": 3,
            "n00": 1,
            "delta_sr": 0.06,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 7,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_goal",
            "task_id": 8,
            "n": 50,
            "n11": 47,
            "n10": 1,
            "n01": 2,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_goal",
            "task_id": 9,
            "n": 50,
            "n11": 48,
            "n10": 0,
            "n01": 0,
            "n00": 2,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 0,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_object",
            "task_id": 1,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 2,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 3,
            "n": 50,
            "n11": 47,
            "n10": 2,
            "n01": 1,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_object",
            "task_id": 4,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 5,
            "n": 50,
            "n11": 46,
            "n10": 1,
            "n01": 2,
            "n00": 1,
            "delta_sr": 0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_object",
            "task_id": 6,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 7,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 8,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_object",
            "task_id": 9,
            "n": 50,
            "n11": 49,
            "n10": 1,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.02,
            "n10_rate": 0.02
          },
          {
            "suite": "libero_spatial",
            "task_id": 0,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 0,
            "n00": 1,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 1,
            "n": 50,
            "n11": 49,
            "n10": 0,
            "n01": 1,
            "n00": 0,
            "delta_sr": 0.02,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 2,
            "n": 50,
            "n11": 47,
            "n10": 2,
            "n01": 0,
            "n00": 1,
            "delta_sr": -0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 3,
            "n": 50,
            "n11": 46,
            "n10": 2,
            "n01": 1,
            "n00": 1,
            "delta_sr": -0.02,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 4,
            "n": 50,
            "n11": 44,
            "n10": 2,
            "n01": 0,
            "n00": 4,
            "delta_sr": -0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 5,
            "n": 50,
            "n11": 46,
            "n10": 2,
            "n01": 2,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 6,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 7,
            "n": 50,
            "n11": 50,
            "n10": 0,
            "n01": 0,
            "n00": 0,
            "delta_sr": 0.0,
            "n10_rate": 0.0
          },
          {
            "suite": "libero_spatial",
            "task_id": 8,
            "n": 50,
            "n11": 48,
            "n10": 2,
            "n01": 0,
            "n00": 0,
            "delta_sr": -0.04,
            "n10_rate": 0.04
          },
          {
            "suite": "libero_spatial",
            "task_id": 9,
            "n": 50,
            "n11": 44,
            "n10": 2,
            "n01": 4,
            "n00": 0,
            "delta_sr": 0.04,
            "n10_rate": 0.04
          }
        ],
        "max_n10_rate": 0.2,
        "gate": "FAIL",
        "gate_limit": 0.05,
        "validation": {
          "status": "VALID",
          "errors": [],
          "warnings": [
            "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
            "variant: unknown factors calibration_source, scope"
          ],
          "checks": {
            "factors": {
              "baseline": {
                "quantizer": "fp16",
                "scope": null,
                "format": null,
                "group_size": null,
                "calibration_source": null,
                "kernel": null
              },
              "variant": {
                "quantizer": "awq",
                "scope": null,
                "format": "W4",
                "group_size": 128,
                "calibration_source": null,
                "kernel": "tinygemm"
              }
            },
            "coverage": {
              "baseline": 0,
              "variant": 0
            },
            "unpaired_count": 0,
            "checkpoint_sha256": "match",
            "split_overlap": 0
          },
          "unpaired_count": 0
        },
        "sources": {
          "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
          "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
        }
      }
    }
  },
  "comparisons": {
    "openvla|rtn": {
      "n": 2000,
      "n11": 1244,
      "n10": 295,
      "n01": 237,
      "n00": 224,
      "delta_sr": -0.029,
      "delta_ci95": [
        -0.05160340733500856,
        -0.006396592664991443
      ],
      "n10_rate": 0.1475,
      "p_value": 0.013389115934675786,
      "se": 0.011532562594670797,
      "n_dropped_unpaired": 0,
      "by_task": [
        {
          "suite": "libero_10",
          "task_id": 0,
          "n": 50,
          "n11": 19,
          "n10": 13,
          "n01": 7,
          "n00": 11,
          "delta_sr": -0.12,
          "n10_rate": 0.26
        },
        {
          "suite": "libero_10",
          "task_id": 1,
          "n": 50,
          "n11": 27,
          "n10": 8,
          "n01": 6,
          "n00": 9,
          "delta_sr": -0.04,
          "n10_rate": 0.16
        },
        {
          "suite": "libero_10",
          "task_id": 2,
          "n": 50,
          "n11": 10,
          "n10": 13,
          "n01": 11,
          "n00": 16,
          "delta_sr": -0.04,
          "n10_rate": 0.26
        },
        {
          "suite": "libero_10",
          "task_id": 3,
          "n": 50,
          "n11": 8,
          "n10": 11,
          "n01": 10,
          "n00": 21,
          "delta_sr": -0.02,
          "n10_rate": 0.22
        },
        {
          "suite": "libero_10",
          "task_id": 4,
          "n": 50,
          "n11": 7,
          "n10": 13,
          "n01": 11,
          "n00": 19,
          "delta_sr": -0.04,
          "n10_rate": 0.26
        },
        {
          "suite": "libero_10",
          "task_id": 5,
          "n": 50,
          "n11": 24,
          "n10": 11,
          "n01": 12,
          "n00": 3,
          "delta_sr": 0.02,
          "n10_rate": 0.22
        },
        {
          "suite": "libero_10",
          "task_id": 6,
          "n": 50,
          "n11": 12,
          "n10": 13,
          "n01": 8,
          "n00": 17,
          "delta_sr": -0.1,
          "n10_rate": 0.26
        },
        {
          "suite": "libero_10",
          "task_id": 7,
          "n": 50,
          "n11": 26,
          "n10": 6,
          "n01": 11,
          "n00": 7,
          "delta_sr": 0.1,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_10",
          "task_id": 8,
          "n": 50,
          "n11": 7,
          "n10": 10,
          "n01": 11,
          "n00": 22,
          "delta_sr": 0.02,
          "n10_rate": 0.2
        },
        {
          "suite": "libero_10",
          "task_id": 9,
          "n": 50,
          "n11": 13,
          "n10": 10,
          "n01": 11,
          "n00": 16,
          "delta_sr": 0.02,
          "n10_rate": 0.2
        },
        {
          "suite": "libero_goal",
          "task_id": 0,
          "n": 50,
          "n11": 12,
          "n10": 11,
          "n01": 12,
          "n00": 15,
          "delta_sr": 0.02,
          "n10_rate": 0.22
        },
        {
          "suite": "libero_goal",
          "task_id": 1,
          "n": 50,
          "n11": 38,
          "n10": 4,
          "n01": 7,
          "n00": 1,
          "delta_sr": 0.06,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_goal",
          "task_id": 2,
          "n": 50,
          "n11": 38,
          "n10": 5,
          "n01": 4,
          "n00": 3,
          "delta_sr": -0.02,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_goal",
          "task_id": 3,
          "n": 50,
          "n11": 11,
          "n10": 17,
          "n01": 11,
          "n00": 11,
          "delta_sr": -0.12,
          "n10_rate": 0.34
        },
        {
          "suite": "libero_goal",
          "task_id": 4,
          "n": 50,
          "n11": 41,
          "n10": 5,
          "n01": 3,
          "n00": 1,
          "delta_sr": -0.04,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_goal",
          "task_id": 5,
          "n": 50,
          "n11": 39,
          "n10": 4,
          "n01": 4,
          "n00": 3,
          "delta_sr": 0.0,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_goal",
          "task_id": 6,
          "n": 50,
          "n11": 33,
          "n10": 6,
          "n01": 6,
          "n00": 5,
          "delta_sr": 0.0,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_goal",
          "task_id": 7,
          "n": 50,
          "n11": 44,
          "n10": 2,
          "n01": 1,
          "n00": 3,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_goal",
          "task_id": 8,
          "n": 50,
          "n11": 40,
          "n10": 4,
          "n01": 5,
          "n00": 1,
          "delta_sr": 0.02,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_goal",
          "task_id": 9,
          "n": 50,
          "n11": 21,
          "n10": 16,
          "n01": 8,
          "n00": 5,
          "delta_sr": -0.16,
          "n10_rate": 0.32
        },
        {
          "suite": "libero_object",
          "task_id": 0,
          "n": 50,
          "n11": 39,
          "n10": 8,
          "n01": 3,
          "n00": 0,
          "delta_sr": -0.1,
          "n10_rate": 0.16
        },
        {
          "suite": "libero_object",
          "task_id": 1,
          "n": 50,
          "n11": 35,
          "n10": 6,
          "n01": 7,
          "n00": 2,
          "delta_sr": 0.02,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_object",
          "task_id": 2,
          "n": 50,
          "n11": 43,
          "n10": 3,
          "n01": 3,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_object",
          "task_id": 3,
          "n": 50,
          "n11": 25,
          "n10": 12,
          "n01": 7,
          "n00": 6,
          "delta_sr": -0.1,
          "n10_rate": 0.24
        },
        {
          "suite": "libero_object",
          "task_id": 4,
          "n": 50,
          "n11": 43,
          "n10": 2,
          "n01": 5,
          "n00": 0,
          "delta_sr": 0.06,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 5,
          "n": 50,
          "n11": 35,
          "n10": 8,
          "n01": 5,
          "n00": 2,
          "delta_sr": -0.06,
          "n10_rate": 0.16
        },
        {
          "suite": "libero_object",
          "task_id": 6,
          "n": 50,
          "n11": 40,
          "n10": 3,
          "n01": 5,
          "n00": 2,
          "delta_sr": 0.04,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_object",
          "task_id": 7,
          "n": 50,
          "n11": 46,
          "n10": 2,
          "n01": 2,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 8,
          "n": 50,
          "n11": 45,
          "n10": 2,
          "n01": 2,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 9,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 0,
          "n": 50,
          "n11": 42,
          "n10": 4,
          "n01": 3,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_spatial",
          "task_id": 1,
          "n": 50,
          "n11": 39,
          "n10": 5,
          "n01": 6,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_spatial",
          "task_id": 2,
          "n": 50,
          "n11": 43,
          "n10": 6,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.1,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_spatial",
          "task_id": 3,
          "n": 50,
          "n11": 46,
          "n10": 3,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_spatial",
          "task_id": 4,
          "n": 50,
          "n11": 25,
          "n10": 12,
          "n01": 7,
          "n00": 6,
          "delta_sr": -0.1,
          "n10_rate": 0.24
        },
        {
          "suite": "libero_spatial",
          "task_id": 5,
          "n": 50,
          "n11": 40,
          "n10": 7,
          "n01": 3,
          "n00": 0,
          "delta_sr": -0.08,
          "n10_rate": 0.14
        },
        {
          "suite": "libero_spatial",
          "task_id": 6,
          "n": 50,
          "n11": 47,
          "n10": 1,
          "n01": 2,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 7,
          "n": 50,
          "n11": 32,
          "n10": 13,
          "n01": 0,
          "n00": 5,
          "delta_sr": -0.26,
          "n10_rate": 0.26
        },
        {
          "suite": "libero_spatial",
          "task_id": 8,
          "n": 50,
          "n11": 36,
          "n10": 4,
          "n01": 5,
          "n00": 5,
          "delta_sr": 0.02,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_spatial",
          "task_id": 9,
          "n": 50,
          "n11": 25,
          "n10": 11,
          "n01": 10,
          "n00": 4,
          "delta_sr": -0.02,
          "n10_rate": 0.22
        }
      ],
      "max_n10_rate": 0.34,
      "gate": "FAIL",
      "gate_limit": 0.05,
      "validation": {
        "status": "VALID",
        "errors": [],
        "warnings": [
          "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
          "variant: unknown factors calibration_source, scope"
        ],
        "checks": {
          "factors": {
            "baseline": {
              "quantizer": "fp16",
              "scope": null,
              "format": null,
              "group_size": null,
              "calibration_source": null,
              "kernel": null
            },
            "variant": {
              "quantizer": "rtn",
              "scope": null,
              "format": "W4",
              "group_size": 128,
              "calibration_source": null,
              "kernel": "tinygemm"
            }
          },
          "coverage": {
            "baseline": 0,
            "variant": 0
          },
          "unpaired_count": 0,
          "checkpoint_sha256": "match",
          "split_overlap": 0
        },
        "unpaired_count": 0
      },
      "sources": {
        "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
        "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
      }
    },
    "openvla|rtn_mixed": {
      "n": 2000,
      "n11": 1260,
      "n10": 279,
      "n01": 250,
      "n00": 211,
      "delta_sr": -0.0145,
      "delta_ci95": [
        -0.03703958582221062,
        0.00803958582221062
      ],
      "n10_rate": 0.1395,
      "p_value": 0.22342035211003822,
      "se": 0.0115,
      "n_dropped_unpaired": 0,
      "by_task": [
        {
          "suite": "libero_10",
          "task_id": 0,
          "n": 50,
          "n11": 23,
          "n10": 9,
          "n01": 9,
          "n00": 9,
          "delta_sr": 0.0,
          "n10_rate": 0.18
        },
        {
          "suite": "libero_10",
          "task_id": 1,
          "n": 50,
          "n11": 29,
          "n10": 6,
          "n01": 8,
          "n00": 7,
          "delta_sr": 0.04,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_10",
          "task_id": 2,
          "n": 50,
          "n11": 10,
          "n10": 13,
          "n01": 15,
          "n00": 12,
          "delta_sr": 0.04,
          "n10_rate": 0.26
        },
        {
          "suite": "libero_10",
          "task_id": 3,
          "n": 50,
          "n11": 8,
          "n10": 11,
          "n01": 7,
          "n00": 24,
          "delta_sr": -0.08,
          "n10_rate": 0.22
        },
        {
          "suite": "libero_10",
          "task_id": 4,
          "n": 50,
          "n11": 10,
          "n10": 10,
          "n01": 8,
          "n00": 22,
          "delta_sr": -0.04,
          "n10_rate": 0.2
        },
        {
          "suite": "libero_10",
          "task_id": 5,
          "n": 50,
          "n11": 25,
          "n10": 10,
          "n01": 13,
          "n00": 2,
          "delta_sr": 0.06,
          "n10_rate": 0.2
        },
        {
          "suite": "libero_10",
          "task_id": 6,
          "n": 50,
          "n11": 15,
          "n10": 10,
          "n01": 14,
          "n00": 11,
          "delta_sr": 0.08,
          "n10_rate": 0.2
        },
        {
          "suite": "libero_10",
          "task_id": 7,
          "n": 50,
          "n11": 28,
          "n10": 4,
          "n01": 11,
          "n00": 7,
          "delta_sr": 0.14,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_10",
          "task_id": 8,
          "n": 50,
          "n11": 9,
          "n10": 8,
          "n01": 10,
          "n00": 23,
          "delta_sr": 0.04,
          "n10_rate": 0.16
        },
        {
          "suite": "libero_10",
          "task_id": 9,
          "n": 50,
          "n11": 13,
          "n10": 10,
          "n01": 17,
          "n00": 10,
          "delta_sr": 0.14,
          "n10_rate": 0.2
        },
        {
          "suite": "libero_goal",
          "task_id": 0,
          "n": 50,
          "n11": 11,
          "n10": 12,
          "n01": 15,
          "n00": 12,
          "delta_sr": 0.06,
          "n10_rate": 0.24
        },
        {
          "suite": "libero_goal",
          "task_id": 1,
          "n": 50,
          "n11": 40,
          "n10": 2,
          "n01": 7,
          "n00": 1,
          "delta_sr": 0.1,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_goal",
          "task_id": 2,
          "n": 50,
          "n11": 38,
          "n10": 5,
          "n01": 5,
          "n00": 2,
          "delta_sr": 0.0,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_goal",
          "task_id": 3,
          "n": 50,
          "n11": 9,
          "n10": 19,
          "n01": 9,
          "n00": 13,
          "delta_sr": -0.2,
          "n10_rate": 0.38
        },
        {
          "suite": "libero_goal",
          "task_id": 4,
          "n": 50,
          "n11": 40,
          "n10": 6,
          "n01": 4,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_goal",
          "task_id": 5,
          "n": 50,
          "n11": 39,
          "n10": 4,
          "n01": 5,
          "n00": 2,
          "delta_sr": 0.02,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_goal",
          "task_id": 6,
          "n": 50,
          "n11": 31,
          "n10": 8,
          "n01": 5,
          "n00": 6,
          "delta_sr": -0.06,
          "n10_rate": 0.16
        },
        {
          "suite": "libero_goal",
          "task_id": 7,
          "n": 50,
          "n11": 43,
          "n10": 3,
          "n01": 3,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_goal",
          "task_id": 8,
          "n": 50,
          "n11": 37,
          "n10": 7,
          "n01": 5,
          "n00": 1,
          "delta_sr": -0.04,
          "n10_rate": 0.14
        },
        {
          "suite": "libero_goal",
          "task_id": 9,
          "n": 50,
          "n11": 20,
          "n10": 17,
          "n01": 5,
          "n00": 8,
          "delta_sr": -0.24,
          "n10_rate": 0.34
        },
        {
          "suite": "libero_object",
          "task_id": 0,
          "n": 50,
          "n11": 39,
          "n10": 8,
          "n01": 2,
          "n00": 1,
          "delta_sr": -0.12,
          "n10_rate": 0.16
        },
        {
          "suite": "libero_object",
          "task_id": 1,
          "n": 50,
          "n11": 33,
          "n10": 8,
          "n01": 7,
          "n00": 2,
          "delta_sr": -0.02,
          "n10_rate": 0.16
        },
        {
          "suite": "libero_object",
          "task_id": 2,
          "n": 50,
          "n11": 44,
          "n10": 2,
          "n01": 4,
          "n00": 0,
          "delta_sr": 0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 3,
          "n": 50,
          "n11": 21,
          "n10": 16,
          "n01": 5,
          "n00": 8,
          "delta_sr": -0.22,
          "n10_rate": 0.32
        },
        {
          "suite": "libero_object",
          "task_id": 4,
          "n": 50,
          "n11": 42,
          "n10": 3,
          "n01": 4,
          "n00": 1,
          "delta_sr": 0.02,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_object",
          "task_id": 5,
          "n": 50,
          "n11": 38,
          "n10": 5,
          "n01": 7,
          "n00": 0,
          "delta_sr": 0.04,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_object",
          "task_id": 6,
          "n": 50,
          "n11": 41,
          "n10": 2,
          "n01": 7,
          "n00": 0,
          "delta_sr": 0.1,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 7,
          "n": 50,
          "n11": 46,
          "n10": 2,
          "n01": 2,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 8,
          "n": 50,
          "n11": 44,
          "n10": 3,
          "n01": 2,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_object",
          "task_id": 9,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 0,
          "n": 50,
          "n11": 38,
          "n10": 8,
          "n01": 2,
          "n00": 2,
          "delta_sr": -0.12,
          "n10_rate": 0.16
        },
        {
          "suite": "libero_spatial",
          "task_id": 1,
          "n": 50,
          "n11": 42,
          "n10": 2,
          "n01": 4,
          "n00": 2,
          "delta_sr": 0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 2,
          "n": 50,
          "n11": 44,
          "n10": 5,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.08,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_spatial",
          "task_id": 3,
          "n": 50,
          "n11": 46,
          "n10": 3,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_spatial",
          "task_id": 4,
          "n": 50,
          "n11": 24,
          "n10": 13,
          "n01": 5,
          "n00": 8,
          "delta_sr": -0.16,
          "n10_rate": 0.26
        },
        {
          "suite": "libero_spatial",
          "task_id": 5,
          "n": 50,
          "n11": 42,
          "n10": 5,
          "n01": 3,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_spatial",
          "task_id": 6,
          "n": 50,
          "n11": 46,
          "n10": 2,
          "n01": 2,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 7,
          "n": 50,
          "n11": 43,
          "n10": 2,
          "n01": 1,
          "n00": 4,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 8,
          "n": 50,
          "n11": 36,
          "n10": 4,
          "n01": 8,
          "n00": 2,
          "delta_sr": 0.08,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_spatial",
          "task_id": 9,
          "n": 50,
          "n11": 25,
          "n10": 11,
          "n01": 7,
          "n00": 7,
          "delta_sr": -0.08,
          "n10_rate": 0.22
        }
      ],
      "max_n10_rate": 0.38,
      "gate": "FAIL",
      "gate_limit": 0.05,
      "validation": {
        "status": "VALID",
        "errors": [],
        "warnings": [
          "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
          "variant: unknown factors calibration_source, scope"
        ],
        "checks": {
          "factors": {
            "baseline": {
              "quantizer": "fp16",
              "scope": null,
              "format": null,
              "group_size": null,
              "calibration_source": null,
              "kernel": null
            },
            "variant": {
              "quantizer": "rtn_mixed",
              "scope": null,
              "format": "W4",
              "group_size": 128,
              "calibration_source": null,
              "kernel": "tinygemm"
            }
          },
          "coverage": {
            "baseline": 0,
            "variant": 0
          },
          "unpaired_count": 0,
          "checkpoint_sha256": "match",
          "split_overlap": 0
        },
        "unpaired_count": 0
      },
      "sources": {
        "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
        "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
      }
    },
    "openvla|awq": {
      "n": 2000,
      "n11": 1306,
      "n10": 233,
      "n01": 250,
      "n00": 211,
      "delta_sr": 0.0085,
      "delta_ci95": [
        -0.013037319995737994,
        0.030037319995737995
      ],
      "n10_rate": 0.1165,
      "p_value": 0.466634522952991,
      "se": 0.010988630487917955,
      "n_dropped_unpaired": 0,
      "by_task": [
        {
          "suite": "libero_10",
          "task_id": 0,
          "n": 50,
          "n11": 23,
          "n10": 9,
          "n01": 8,
          "n00": 10,
          "delta_sr": -0.02,
          "n10_rate": 0.18
        },
        {
          "suite": "libero_10",
          "task_id": 1,
          "n": 50,
          "n11": 29,
          "n10": 6,
          "n01": 9,
          "n00": 6,
          "delta_sr": 0.06,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_10",
          "task_id": 2,
          "n": 50,
          "n11": 14,
          "n10": 9,
          "n01": 16,
          "n00": 11,
          "delta_sr": 0.14,
          "n10_rate": 0.18
        },
        {
          "suite": "libero_10",
          "task_id": 3,
          "n": 50,
          "n11": 10,
          "n10": 9,
          "n01": 7,
          "n00": 24,
          "delta_sr": -0.04,
          "n10_rate": 0.18
        },
        {
          "suite": "libero_10",
          "task_id": 4,
          "n": 50,
          "n11": 13,
          "n10": 7,
          "n01": 14,
          "n00": 16,
          "delta_sr": 0.14,
          "n10_rate": 0.14
        },
        {
          "suite": "libero_10",
          "task_id": 5,
          "n": 50,
          "n11": 29,
          "n10": 6,
          "n01": 13,
          "n00": 2,
          "delta_sr": 0.14,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_10",
          "task_id": 6,
          "n": 50,
          "n11": 17,
          "n10": 8,
          "n01": 7,
          "n00": 18,
          "delta_sr": -0.02,
          "n10_rate": 0.16
        },
        {
          "suite": "libero_10",
          "task_id": 7,
          "n": 50,
          "n11": 22,
          "n10": 10,
          "n01": 11,
          "n00": 7,
          "delta_sr": 0.02,
          "n10_rate": 0.2
        },
        {
          "suite": "libero_10",
          "task_id": 8,
          "n": 50,
          "n11": 6,
          "n10": 11,
          "n01": 17,
          "n00": 16,
          "delta_sr": 0.12,
          "n10_rate": 0.22
        },
        {
          "suite": "libero_10",
          "task_id": 9,
          "n": 50,
          "n11": 11,
          "n10": 12,
          "n01": 12,
          "n00": 15,
          "delta_sr": 0.0,
          "n10_rate": 0.24
        },
        {
          "suite": "libero_goal",
          "task_id": 0,
          "n": 50,
          "n11": 19,
          "n10": 4,
          "n01": 11,
          "n00": 16,
          "delta_sr": 0.14,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_goal",
          "task_id": 1,
          "n": 50,
          "n11": 38,
          "n10": 4,
          "n01": 6,
          "n00": 2,
          "delta_sr": 0.04,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_goal",
          "task_id": 2,
          "n": 50,
          "n11": 38,
          "n10": 5,
          "n01": 4,
          "n00": 3,
          "delta_sr": -0.02,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_goal",
          "task_id": 3,
          "n": 50,
          "n11": 15,
          "n10": 13,
          "n01": 10,
          "n00": 12,
          "delta_sr": -0.06,
          "n10_rate": 0.26
        },
        {
          "suite": "libero_goal",
          "task_id": 4,
          "n": 50,
          "n11": 43,
          "n10": 3,
          "n01": 2,
          "n00": 2,
          "delta_sr": -0.02,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_goal",
          "task_id": 5,
          "n": 50,
          "n11": 40,
          "n10": 3,
          "n01": 4,
          "n00": 3,
          "delta_sr": 0.02,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_goal",
          "task_id": 6,
          "n": 50,
          "n11": 33,
          "n10": 6,
          "n01": 4,
          "n00": 7,
          "delta_sr": -0.04,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_goal",
          "task_id": 7,
          "n": 50,
          "n11": 46,
          "n10": 0,
          "n01": 2,
          "n00": 2,
          "delta_sr": 0.04,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 8,
          "n": 50,
          "n11": 38,
          "n10": 6,
          "n01": 4,
          "n00": 2,
          "delta_sr": -0.04,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_goal",
          "task_id": 9,
          "n": 50,
          "n11": 22,
          "n10": 15,
          "n01": 8,
          "n00": 5,
          "delta_sr": -0.14,
          "n10_rate": 0.3
        },
        {
          "suite": "libero_object",
          "task_id": 0,
          "n": 50,
          "n11": 44,
          "n10": 3,
          "n01": 3,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_object",
          "task_id": 1,
          "n": 50,
          "n11": 37,
          "n10": 4,
          "n01": 7,
          "n00": 2,
          "delta_sr": 0.06,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_object",
          "task_id": 2,
          "n": 50,
          "n11": 42,
          "n10": 4,
          "n01": 3,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_object",
          "task_id": 3,
          "n": 50,
          "n11": 30,
          "n10": 7,
          "n01": 6,
          "n00": 7,
          "delta_sr": -0.02,
          "n10_rate": 0.14
        },
        {
          "suite": "libero_object",
          "task_id": 4,
          "n": 50,
          "n11": 39,
          "n10": 6,
          "n01": 4,
          "n00": 1,
          "delta_sr": -0.04,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_object",
          "task_id": 5,
          "n": 50,
          "n11": 35,
          "n10": 8,
          "n01": 7,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.16
        },
        {
          "suite": "libero_object",
          "task_id": 6,
          "n": 50,
          "n11": 37,
          "n10": 6,
          "n01": 6,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_object",
          "task_id": 7,
          "n": 50,
          "n11": 46,
          "n10": 2,
          "n01": 1,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 8,
          "n": 50,
          "n11": 44,
          "n10": 3,
          "n01": 3,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_object",
          "task_id": 9,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 0,
          "n": 50,
          "n11": 45,
          "n10": 1,
          "n01": 3,
          "n00": 1,
          "delta_sr": 0.04,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 1,
          "n": 50,
          "n11": 42,
          "n10": 2,
          "n01": 6,
          "n00": 0,
          "delta_sr": 0.08,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 2,
          "n": 50,
          "n11": 44,
          "n10": 5,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.08,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_spatial",
          "task_id": 3,
          "n": 50,
          "n11": 45,
          "n10": 4,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.06,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_spatial",
          "task_id": 4,
          "n": 50,
          "n11": 29,
          "n10": 8,
          "n01": 5,
          "n00": 8,
          "delta_sr": -0.06,
          "n10_rate": 0.16
        },
        {
          "suite": "libero_spatial",
          "task_id": 5,
          "n": 50,
          "n11": 45,
          "n10": 2,
          "n01": 3,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 6,
          "n": 50,
          "n11": 45,
          "n10": 3,
          "n01": 2,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_spatial",
          "task_id": 7,
          "n": 50,
          "n11": 42,
          "n10": 3,
          "n01": 1,
          "n00": 4,
          "delta_sr": -0.04,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_spatial",
          "task_id": 8,
          "n": 50,
          "n11": 33,
          "n10": 7,
          "n01": 7,
          "n00": 3,
          "delta_sr": 0.0,
          "n10_rate": 0.14
        },
        {
          "suite": "libero_spatial",
          "task_id": 9,
          "n": 50,
          "n11": 28,
          "n10": 8,
          "n01": 11,
          "n00": 3,
          "delta_sr": 0.06,
          "n10_rate": 0.16
        }
      ],
      "max_n10_rate": 0.3,
      "gate": "FAIL",
      "gate_limit": 0.05,
      "validation": {
        "status": "VALID",
        "errors": [],
        "warnings": [
          "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
          "variant: unknown factors calibration_source, scope"
        ],
        "checks": {
          "factors": {
            "baseline": {
              "quantizer": "fp16",
              "scope": null,
              "format": null,
              "group_size": null,
              "calibration_source": null,
              "kernel": null
            },
            "variant": {
              "quantizer": "awq",
              "scope": null,
              "format": "W4",
              "group_size": 128,
              "calibration_source": null,
              "kernel": "tinygemm"
            }
          },
          "coverage": {
            "baseline": 0,
            "variant": 0
          },
          "unpaired_count": 0,
          "checkpoint_sha256": "match",
          "split_overlap": 0
        },
        "unpaired_count": 0
      },
      "sources": {
        "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
        "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
      }
    },
    "vla_adapter|rtn": {
      "n": 2000,
      "n11": 1844,
      "n10": 108,
      "n01": 33,
      "n00": 15,
      "delta_sr": -0.0375,
      "delta_ci95": [
        -0.04913664141535125,
        -0.02586335858464875
      ],
      "n10_rate": 0.054,
      "p_value": 1.6862794099851315e-10,
      "se": 0.005937171043518958,
      "n_dropped_unpaired": 0,
      "by_task": [
        {
          "suite": "libero_10",
          "task_id": 0,
          "n": 50,
          "n11": 44,
          "n10": 2,
          "n01": 1,
          "n00": 3,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_10",
          "task_id": 1,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 0,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 2,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 3,
          "n": 50,
          "n11": 41,
          "n10": 6,
          "n01": 3,
          "n00": 0,
          "delta_sr": -0.06,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_10",
          "task_id": 4,
          "n": 50,
          "n11": 40,
          "n10": 5,
          "n01": 3,
          "n00": 2,
          "delta_sr": -0.04,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_10",
          "task_id": 5,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 6,
          "n": 50,
          "n11": 41,
          "n10": 3,
          "n01": 4,
          "n00": 2,
          "delta_sr": 0.02,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_10",
          "task_id": 7,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 8,
          "n": 50,
          "n11": 48,
          "n10": 0,
          "n01": 1,
          "n00": 1,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 9,
          "n": 50,
          "n11": 46,
          "n10": 3,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_goal",
          "task_id": 0,
          "n": 50,
          "n11": 40,
          "n10": 9,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.16,
          "n10_rate": 0.18
        },
        {
          "suite": "libero_goal",
          "task_id": 1,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 2,
          "n": 50,
          "n11": 42,
          "n10": 4,
          "n01": 3,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_goal",
          "task_id": 3,
          "n": 50,
          "n11": 37,
          "n10": 12,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.22,
          "n10_rate": 0.24
        },
        {
          "suite": "libero_goal",
          "task_id": 4,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 5,
          "n": 50,
          "n11": 42,
          "n10": 7,
          "n01": 0,
          "n00": 1,
          "delta_sr": -0.14,
          "n10_rate": 0.14
        },
        {
          "suite": "libero_goal",
          "task_id": 6,
          "n": 50,
          "n11": 26,
          "n10": 21,
          "n01": 2,
          "n00": 1,
          "delta_sr": -0.38,
          "n10_rate": 0.42
        },
        {
          "suite": "libero_goal",
          "task_id": 7,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 8,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 9,
          "n": 50,
          "n11": 46,
          "n10": 3,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_object",
          "task_id": 0,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 1,
          "n": 50,
          "n11": 48,
          "n10": 2,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 2,
          "n": 50,
          "n11": 48,
          "n10": 2,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 3,
          "n": 50,
          "n11": 38,
          "n10": 11,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.2,
          "n10_rate": 0.22
        },
        {
          "suite": "libero_object",
          "task_id": 4,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 5,
          "n": 50,
          "n11": 48,
          "n10": 2,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 6,
          "n": 50,
          "n11": 47,
          "n10": 3,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.06,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_object",
          "task_id": 7,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 8,
          "n": 50,
          "n11": 47,
          "n10": 3,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.06,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_object",
          "task_id": 9,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 0,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 1,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 2,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 3,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 4,
          "n": 50,
          "n11": 47,
          "n10": 1,
          "n01": 2,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 5,
          "n": 50,
          "n11": 47,
          "n10": 2,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 6,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 7,
          "n": 50,
          "n11": 47,
          "n10": 0,
          "n01": 0,
          "n00": 3,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 8,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 9,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        }
      ],
      "max_n10_rate": 0.42,
      "gate": "FAIL",
      "gate_limit": 0.05,
      "validation": {
        "status": "VALID",
        "errors": [],
        "warnings": [
          "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
          "variant: unknown factors calibration_source, scope"
        ],
        "checks": {
          "factors": {
            "baseline": {
              "quantizer": "fp16",
              "scope": null,
              "format": null,
              "group_size": null,
              "calibration_source": null,
              "kernel": null
            },
            "variant": {
              "quantizer": "rtn",
              "scope": null,
              "format": "W4",
              "group_size": 128,
              "calibration_source": null,
              "kernel": "tinygemm"
            }
          },
          "coverage": {
            "baseline": 0,
            "variant": 0
          },
          "unpaired_count": 0,
          "checkpoint_sha256": "match",
          "split_overlap": 0
        },
        "unpaired_count": 0
      },
      "sources": {
        "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
        "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
      }
    },
    "vla_adapter|rtn_mixed": {
      "n": 2000,
      "n11": 1910,
      "n10": 42,
      "n01": 33,
      "n00": 15,
      "delta_sr": -0.0045,
      "delta_ci95": [
        -0.012986893005571286,
        0.003986893005571287
      ],
      "n10_rate": 0.021,
      "p_value": 0.3556992390814875,
      "se": 0.004330127018922193,
      "n_dropped_unpaired": 0,
      "by_task": [
        {
          "suite": "libero_10",
          "task_id": 0,
          "n": 50,
          "n11": 44,
          "n10": 2,
          "n01": 2,
          "n00": 2,
          "delta_sr": 0.0,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_10",
          "task_id": 1,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 2,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 3,
          "n": 50,
          "n11": 42,
          "n10": 5,
          "n01": 1,
          "n00": 2,
          "delta_sr": -0.08,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_10",
          "task_id": 4,
          "n": 50,
          "n11": 41,
          "n10": 4,
          "n01": 3,
          "n00": 2,
          "delta_sr": -0.02,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_10",
          "task_id": 5,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 6,
          "n": 50,
          "n11": 38,
          "n10": 6,
          "n01": 4,
          "n00": 2,
          "delta_sr": -0.04,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_10",
          "task_id": 7,
          "n": 50,
          "n11": 47,
          "n10": 2,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_10",
          "task_id": 8,
          "n": 50,
          "n11": 47,
          "n10": 1,
          "n01": 0,
          "n00": 2,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 9,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 0,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 1,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 2,
          "n": 50,
          "n11": 43,
          "n10": 3,
          "n01": 4,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_goal",
          "task_id": 3,
          "n": 50,
          "n11": 44,
          "n10": 5,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.08,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_goal",
          "task_id": 4,
          "n": 50,
          "n11": 47,
          "n10": 3,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.06,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_goal",
          "task_id": 5,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 6,
          "n": 50,
          "n11": 46,
          "n10": 1,
          "n01": 3,
          "n00": 0,
          "delta_sr": 0.04,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 7,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 8,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 9,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 0,
          "n": 50,
          "n11": 48,
          "n10": 2,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 1,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 2,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 3,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 4,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_object",
          "task_id": 5,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 6,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 7,
          "n": 50,
          "n11": 47,
          "n10": 2,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 8,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 9,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 0,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 1,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 2,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 3,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 4,
          "n": 50,
          "n11": 47,
          "n10": 1,
          "n01": 0,
          "n00": 2,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 5,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 6,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 7,
          "n": 50,
          "n11": 46,
          "n10": 1,
          "n01": 0,
          "n00": 3,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 8,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 9,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        }
      ],
      "max_n10_rate": 0.12,
      "gate": "FAIL",
      "gate_limit": 0.05,
      "validation": {
        "status": "VALID",
        "errors": [],
        "warnings": [
          "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
          "variant: unknown factors calibration_source, scope"
        ],
        "checks": {
          "factors": {
            "baseline": {
              "quantizer": "fp16",
              "scope": null,
              "format": null,
              "group_size": null,
              "calibration_source": null,
              "kernel": null
            },
            "variant": {
              "quantizer": "rtn_mixed",
              "scope": null,
              "format": "W4",
              "group_size": 128,
              "calibration_source": null,
              "kernel": "tinygemm"
            }
          },
          "coverage": {
            "baseline": 0,
            "variant": 0
          },
          "unpaired_count": 0,
          "checkpoint_sha256": "match",
          "split_overlap": 0
        },
        "unpaired_count": 0
      },
      "sources": {
        "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
        "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
      }
    },
    "vla_adapter|awq": {
      "n": 2000,
      "n11": 1909,
      "n10": 43,
      "n01": 33,
      "n00": 15,
      "delta_sr": -0.005,
      "delta_ci95": [
        -0.013543284941589413,
        0.003543284941589412
      ],
      "n10_rate": 0.0215,
      "p_value": 0.3018724904870077,
      "se": 0.004358898943540674,
      "n_dropped_unpaired": 0,
      "by_task": [
        {
          "suite": "libero_10",
          "task_id": 0,
          "n": 50,
          "n11": 45,
          "n10": 1,
          "n01": 2,
          "n00": 2,
          "delta_sr": 0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 1,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 2,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 3,
          "n": 50,
          "n11": 44,
          "n10": 3,
          "n01": 2,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_10",
          "task_id": 4,
          "n": 50,
          "n11": 42,
          "n10": 3,
          "n01": 3,
          "n00": 2,
          "delta_sr": 0.0,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_10",
          "task_id": 5,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 6,
          "n": 50,
          "n11": 42,
          "n10": 2,
          "n01": 5,
          "n00": 1,
          "delta_sr": 0.06,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_10",
          "task_id": 7,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 8,
          "n": 50,
          "n11": 47,
          "n10": 1,
          "n01": 1,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 9,
          "n": 50,
          "n11": 46,
          "n10": 3,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_goal",
          "task_id": 0,
          "n": 50,
          "n11": 47,
          "n10": 2,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_goal",
          "task_id": 1,
          "n": 50,
          "n11": 46,
          "n10": 3,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_goal",
          "task_id": 2,
          "n": 50,
          "n11": 45,
          "n10": 1,
          "n01": 3,
          "n00": 1,
          "delta_sr": 0.04,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 3,
          "n": 50,
          "n11": 46,
          "n10": 3,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_goal",
          "task_id": 4,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 5,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 6,
          "n": 50,
          "n11": 42,
          "n10": 5,
          "n01": 3,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_goal",
          "task_id": 7,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 8,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 9,
          "n": 50,
          "n11": 45,
          "n10": 4,
          "n01": 0,
          "n00": 1,
          "delta_sr": -0.08,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_object",
          "task_id": 0,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 1,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 2,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 3,
          "n": 50,
          "n11": 43,
          "n10": 6,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.1,
          "n10_rate": 0.12
        },
        {
          "suite": "libero_object",
          "task_id": 4,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 5,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 6,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 7,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 8,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 9,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 0,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 1,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 0,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 2,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 3,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 4,
          "n": 50,
          "n11": 47,
          "n10": 1,
          "n01": 0,
          "n00": 2,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 5,
          "n": 50,
          "n11": 47,
          "n10": 2,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 6,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 7,
          "n": 50,
          "n11": 47,
          "n10": 0,
          "n01": 0,
          "n00": 3,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 8,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 9,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        }
      ],
      "max_n10_rate": 0.12,
      "gate": "FAIL",
      "gate_limit": 0.05,
      "validation": {
        "status": "VALID",
        "errors": [],
        "warnings": [
          "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
          "variant: unknown factors calibration_source, scope"
        ],
        "checks": {
          "factors": {
            "baseline": {
              "quantizer": "fp16",
              "scope": null,
              "format": null,
              "group_size": null,
              "calibration_source": null,
              "kernel": null
            },
            "variant": {
              "quantizer": "awq",
              "scope": null,
              "format": "W4",
              "group_size": 128,
              "calibration_source": null,
              "kernel": "tinygemm"
            }
          },
          "coverage": {
            "baseline": 0,
            "variant": 0
          },
          "unpaired_count": 0,
          "checkpoint_sha256": "match",
          "split_overlap": 0
        },
        "unpaired_count": 0
      },
      "sources": {
        "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
        "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
      }
    },
    "fastwam|rtn": {
      "n": 2000,
      "n11": 1902,
      "n10": 33,
      "n01": 35,
      "n00": 30,
      "delta_sr": 0.001,
      "delta_ci95": [
        -0.007081138530665102,
        0.009081138530665101
      ],
      "n10_rate": 0.0165,
      "p_value": 0.9035973456835125,
      "se": 0.00412310562561766,
      "n_dropped_unpaired": 0,
      "by_task": [
        {
          "suite": "libero_10",
          "task_id": 0,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 0,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 1,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 2,
          "n": 50,
          "n11": 45,
          "n10": 0,
          "n01": 3,
          "n00": 2,
          "delta_sr": 0.06,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 3,
          "n": 50,
          "n11": 46,
          "n10": 1,
          "n01": 1,
          "n00": 2,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 4,
          "n": 50,
          "n11": 39,
          "n10": 5,
          "n01": 3,
          "n00": 3,
          "delta_sr": -0.04,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_10",
          "task_id": 5,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 6,
          "n": 50,
          "n11": 42,
          "n10": 0,
          "n01": 2,
          "n00": 6,
          "delta_sr": 0.04,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 7,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 0,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 8,
          "n": 50,
          "n11": 43,
          "n10": 2,
          "n01": 4,
          "n00": 1,
          "delta_sr": 0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_10",
          "task_id": 9,
          "n": 50,
          "n11": 46,
          "n10": 1,
          "n01": 2,
          "n00": 1,
          "delta_sr": 0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 0,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 1,
          "n": 50,
          "n11": 47,
          "n10": 2,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_goal",
          "task_id": 2,
          "n": 50,
          "n11": 48,
          "n10": 2,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_goal",
          "task_id": 3,
          "n": 50,
          "n11": 46,
          "n10": 1,
          "n01": 1,
          "n00": 2,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 4,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 5,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 6,
          "n": 50,
          "n11": 45,
          "n10": 1,
          "n01": 2,
          "n00": 2,
          "delta_sr": 0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 7,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 8,
          "n": 50,
          "n11": 48,
          "n10": 0,
          "n01": 2,
          "n00": 0,
          "delta_sr": 0.04,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 9,
          "n": 50,
          "n11": 47,
          "n10": 1,
          "n01": 0,
          "n00": 2,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_object",
          "task_id": 0,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 1,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 2,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 3,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 4,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 5,
          "n": 50,
          "n11": 46,
          "n10": 1,
          "n01": 2,
          "n00": 1,
          "delta_sr": 0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_object",
          "task_id": 6,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_object",
          "task_id": 7,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 8,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 9,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 0,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 0,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 1,
          "n": 50,
          "n11": 47,
          "n10": 2,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 2,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 0,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 3,
          "n": 50,
          "n11": 45,
          "n10": 3,
          "n01": 2,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_spatial",
          "task_id": 4,
          "n": 50,
          "n11": 46,
          "n10": 0,
          "n01": 1,
          "n00": 3,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 5,
          "n": 50,
          "n11": 46,
          "n10": 2,
          "n01": 1,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 6,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 7,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 8,
          "n": 50,
          "n11": 47,
          "n10": 3,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.06,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_spatial",
          "task_id": 9,
          "n": 50,
          "n11": 45,
          "n10": 1,
          "n01": 4,
          "n00": 0,
          "delta_sr": 0.06,
          "n10_rate": 0.02
        }
      ],
      "max_n10_rate": 0.1,
      "gate": "FAIL",
      "gate_limit": 0.05,
      "validation": {
        "status": "VALID",
        "errors": [],
        "warnings": [
          "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
          "variant: unknown factors calibration_source, scope"
        ],
        "checks": {
          "factors": {
            "baseline": {
              "quantizer": "fp16",
              "scope": null,
              "format": null,
              "group_size": null,
              "calibration_source": null,
              "kernel": null
            },
            "variant": {
              "quantizer": "rtn",
              "scope": null,
              "format": "W4",
              "group_size": 128,
              "calibration_source": null,
              "kernel": "tinygemm"
            }
          },
          "coverage": {
            "baseline": 0,
            "variant": 0
          },
          "unpaired_count": 0,
          "checkpoint_sha256": "match",
          "split_overlap": 0
        },
        "unpaired_count": 0
      },
      "sources": {
        "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
        "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
      }
    },
    "fastwam|rtn_mixed": {
      "n": 2000,
      "n11": 1895,
      "n10": 40,
      "n01": 32,
      "n00": 33,
      "delta_sr": -0.004,
      "delta_ci95": [
        -0.012315422946098067,
        0.004315422946098067
      ],
      "n10_rate": 0.02,
      "p_value": 0.4095793959270717,
      "se": 0.004242640687119285,
      "n_dropped_unpaired": 0,
      "by_task": [
        {
          "suite": "libero_10",
          "task_id": 0,
          "n": 50,
          "n11": 46,
          "n10": 3,
          "n01": 0,
          "n00": 1,
          "delta_sr": -0.06,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_10",
          "task_id": 1,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 2,
          "n": 50,
          "n11": 44,
          "n10": 1,
          "n01": 1,
          "n00": 4,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 3,
          "n": 50,
          "n11": 46,
          "n10": 1,
          "n01": 3,
          "n00": 0,
          "delta_sr": 0.04,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 4,
          "n": 50,
          "n11": 40,
          "n10": 4,
          "n01": 2,
          "n00": 4,
          "delta_sr": -0.04,
          "n10_rate": 0.08
        },
        {
          "suite": "libero_10",
          "task_id": 5,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 6,
          "n": 50,
          "n11": 40,
          "n10": 2,
          "n01": 3,
          "n00": 5,
          "delta_sr": 0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_10",
          "task_id": 7,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 0,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_10",
          "task_id": 8,
          "n": 50,
          "n11": 40,
          "n10": 5,
          "n01": 3,
          "n00": 2,
          "delta_sr": -0.04,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_10",
          "task_id": 9,
          "n": 50,
          "n11": 45,
          "n10": 2,
          "n01": 2,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_goal",
          "task_id": 0,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 1,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 0,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 2,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 3,
          "n": 50,
          "n11": 46,
          "n10": 1,
          "n01": 1,
          "n00": 2,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 4,
          "n": 50,
          "n11": 48,
          "n10": 1,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 5,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 6,
          "n": 50,
          "n11": 46,
          "n10": 0,
          "n01": 2,
          "n00": 2,
          "delta_sr": 0.04,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 7,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 8,
          "n": 50,
          "n11": 47,
          "n10": 1,
          "n01": 2,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 9,
          "n": 50,
          "n11": 46,
          "n10": 2,
          "n01": 0,
          "n00": 2,
          "delta_sr": -0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 0,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 1,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 2,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_object",
          "task_id": 3,
          "n": 50,
          "n11": 47,
          "n10": 2,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 4,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 5,
          "n": 50,
          "n11": 46,
          "n10": 1,
          "n01": 2,
          "n00": 1,
          "delta_sr": 0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_object",
          "task_id": 6,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 7,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 8,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 9,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 0,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 0,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 1,
          "n": 50,
          "n11": 47,
          "n10": 2,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 2,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 0,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 3,
          "n": 50,
          "n11": 48,
          "n10": 0,
          "n01": 2,
          "n00": 0,
          "delta_sr": 0.04,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 4,
          "n": 50,
          "n11": 46,
          "n10": 0,
          "n01": 1,
          "n00": 3,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 5,
          "n": 50,
          "n11": 45,
          "n10": 3,
          "n01": 1,
          "n00": 1,
          "delta_sr": -0.04,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_spatial",
          "task_id": 6,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 7,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 8,
          "n": 50,
          "n11": 47,
          "n10": 3,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.06,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_spatial",
          "task_id": 9,
          "n": 50,
          "n11": 45,
          "n10": 1,
          "n01": 3,
          "n00": 1,
          "delta_sr": 0.04,
          "n10_rate": 0.02
        }
      ],
      "max_n10_rate": 0.1,
      "gate": "FAIL",
      "gate_limit": 0.05,
      "validation": {
        "status": "VALID",
        "errors": [],
        "warnings": [
          "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
          "variant: unknown factors calibration_source, scope"
        ],
        "checks": {
          "factors": {
            "baseline": {
              "quantizer": "fp16",
              "scope": null,
              "format": null,
              "group_size": null,
              "calibration_source": null,
              "kernel": null
            },
            "variant": {
              "quantizer": "rtn_mixed",
              "scope": null,
              "format": "W4",
              "group_size": 128,
              "calibration_source": null,
              "kernel": "tinygemm"
            }
          },
          "coverage": {
            "baseline": 0,
            "variant": 0
          },
          "unpaired_count": 0,
          "checkpoint_sha256": "match",
          "split_overlap": 0
        },
        "unpaired_count": 0
      },
      "sources": {
        "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
        "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
      }
    },
    "fastwam|awq": {
      "n": 2000,
      "n11": 1886,
      "n10": 49,
      "n01": 31,
      "n00": 34,
      "delta_sr": -0.009,
      "delta_ci95": [
        -0.017765225405765816,
        -0.0002347745942341828
      ],
      "n10_rate": 0.0245,
      "p_value": 0.05666442634512114,
      "se": 0.00447213595499958,
      "n_dropped_unpaired": 0,
      "by_task": [
        {
          "suite": "libero_10",
          "task_id": 0,
          "n": 50,
          "n11": 46,
          "n10": 3,
          "n01": 0,
          "n00": 1,
          "delta_sr": -0.06,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_10",
          "task_id": 1,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 2,
          "n": 50,
          "n11": 45,
          "n10": 0,
          "n01": 0,
          "n00": 5,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 3,
          "n": 50,
          "n11": 45,
          "n10": 2,
          "n01": 1,
          "n00": 2,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_10",
          "task_id": 4,
          "n": 50,
          "n11": 34,
          "n10": 10,
          "n01": 3,
          "n00": 3,
          "delta_sr": -0.14,
          "n10_rate": 0.2
        },
        {
          "suite": "libero_10",
          "task_id": 5,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 6,
          "n": 50,
          "n11": 40,
          "n10": 2,
          "n01": 4,
          "n00": 4,
          "delta_sr": 0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_10",
          "task_id": 7,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 0,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_10",
          "task_id": 8,
          "n": 50,
          "n11": 40,
          "n10": 5,
          "n01": 4,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.1
        },
        {
          "suite": "libero_10",
          "task_id": 9,
          "n": 50,
          "n11": 45,
          "n10": 2,
          "n01": 1,
          "n00": 2,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_goal",
          "task_id": 0,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 1,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 0,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 2,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 3,
          "n": 50,
          "n11": 44,
          "n10": 3,
          "n01": 0,
          "n00": 3,
          "delta_sr": -0.06,
          "n10_rate": 0.06
        },
        {
          "suite": "libero_goal",
          "task_id": 4,
          "n": 50,
          "n11": 47,
          "n10": 2,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_goal",
          "task_id": 5,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 6,
          "n": 50,
          "n11": 46,
          "n10": 0,
          "n01": 3,
          "n00": 1,
          "delta_sr": 0.06,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 7,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_goal",
          "task_id": 8,
          "n": 50,
          "n11": 47,
          "n10": 1,
          "n01": 2,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_goal",
          "task_id": 9,
          "n": 50,
          "n11": 48,
          "n10": 0,
          "n01": 0,
          "n00": 2,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 0,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_object",
          "task_id": 1,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 2,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 3,
          "n": 50,
          "n11": 47,
          "n10": 2,
          "n01": 1,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_object",
          "task_id": 4,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 5,
          "n": 50,
          "n11": 46,
          "n10": 1,
          "n01": 2,
          "n00": 1,
          "delta_sr": 0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_object",
          "task_id": 6,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 7,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 8,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_object",
          "task_id": 9,
          "n": 50,
          "n11": 49,
          "n10": 1,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.02,
          "n10_rate": 0.02
        },
        {
          "suite": "libero_spatial",
          "task_id": 0,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 0,
          "n00": 1,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 1,
          "n": 50,
          "n11": 49,
          "n10": 0,
          "n01": 1,
          "n00": 0,
          "delta_sr": 0.02,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 2,
          "n": 50,
          "n11": 47,
          "n10": 2,
          "n01": 0,
          "n00": 1,
          "delta_sr": -0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 3,
          "n": 50,
          "n11": 46,
          "n10": 2,
          "n01": 1,
          "n00": 1,
          "delta_sr": -0.02,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 4,
          "n": 50,
          "n11": 44,
          "n10": 2,
          "n01": 0,
          "n00": 4,
          "delta_sr": -0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 5,
          "n": 50,
          "n11": 46,
          "n10": 2,
          "n01": 2,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 6,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 7,
          "n": 50,
          "n11": 50,
          "n10": 0,
          "n01": 0,
          "n00": 0,
          "delta_sr": 0.0,
          "n10_rate": 0.0
        },
        {
          "suite": "libero_spatial",
          "task_id": 8,
          "n": 50,
          "n11": 48,
          "n10": 2,
          "n01": 0,
          "n00": 0,
          "delta_sr": -0.04,
          "n10_rate": 0.04
        },
        {
          "suite": "libero_spatial",
          "task_id": 9,
          "n": 50,
          "n11": 44,
          "n10": 2,
          "n01": 4,
          "n00": 0,
          "delta_sr": 0.04,
          "n10_rate": 0.04
        }
      ],
      "max_n10_rate": 0.2,
      "gate": "FAIL",
      "gate_limit": 0.05,
      "validation": {
        "status": "VALID",
        "errors": [],
        "warnings": [
          "baseline: unknown factors calibration_source, format, group_size, kernel, scope",
          "variant: unknown factors calibration_source, scope"
        ],
        "checks": {
          "factors": {
            "baseline": {
              "quantizer": "fp16",
              "scope": null,
              "format": null,
              "group_size": null,
              "calibration_source": null,
              "kernel": null
            },
            "variant": {
              "quantizer": "awq",
              "scope": null,
              "format": "W4",
              "group_size": 128,
              "calibration_source": null,
              "kernel": "tinygemm"
            }
          },
          "coverage": {
            "baseline": 0,
            "variant": 0
          },
          "unpaired_count": 0,
          "checkpoint_sha256": "match",
          "split_overlap": 0
        },
        "unpaired_count": 0
      },
      "sources": {
        "baseline": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json",
        "variant": "/workspace/embodiq/baselines/libero_quant_v1/baseline.json"
      }
    }
  },
  "read_only": true,
  "demo_note": "离线展示使用已生成的 π0.5 诊断报告和冻结基线的实际逐局配对统计。"
};
