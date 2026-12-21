from embodiq.core.latency_matrix import execute_latency_matrix, summarize_latency_matrix
from embodiq.core.rollout import InferenceDelay


def test_effect_decomposition():
    out = summarize_latency_matrix({"fp_fp": 10, "q_fp": 8, "fp_q": 9, "q_q": 6})
    assert out["numeric_effect"] == -2
    assert out["timing_effect"] == -1
    assert out["net_effect"] == -4
    assert out["interaction"] == -1
    assert out["ranking_reversal"] is False


def test_execute_reuses_two_delay_objects():
    seen = []

    def run(strategy, delay):
        seen.append((strategy, delay))
        return {"score": {"fp": 10, "q": 8}[strategy] + (0 if delay.mode == "none" else -1)}

    fp_delay = InferenceDelay()
    q_delay = InferenceDelay(mode="async", steps=2, ms=100)
    out = execute_latency_matrix(run, "fp", "q", fp_delay, q_delay)
    assert len(seen) == 4
    assert out["cells"]["fp_fp"]["score"] == 10
    assert out["cells"]["q_q"]["score"] == 7
    assert out["delays"]["q"] is q_delay
