import numpy as np
import pytest

from src.evaluate import per_step, summary, topk_table
from src.splits import walk_forward_train_mask


def test_summary_handmade():
    # 6 samples: 3 illicit (indices 0, 1, 3), 3 licit (indices 2, 4, 5)
    y_true = np.array([1, 1, 0, 1, 0, 0])
    prob = np.array([0.9, 0.6, 0.7, 0.2, 0.1, 0.05])

    res = summary(y_true, prob, threshold=0.5)
    # Predictions >= 0.5: indices 0, 1, 2 -> TP=2, FP=1, FN=1
    assert res["alerts"] == 3
    assert res["precision"] == pytest.approx(2 / 3)
    assert res["recall"] == pytest.approx(2 / 3)
    assert res["f1"] == pytest.approx(2 / 3)
    # Sorted by prob descending: [1, 0, 1, 1, 0, 0] -> AP = (1/1 + 2/3 + 3/4) / 3
    expected_ap = (1.0 + 2 / 3 + 3 / 4) / 3
    assert res["pr_auc"] == pytest.approx(expected_ap)


def test_summary_zero_alerts():
    y_true = np.array([1, 0, 1, 0])
    prob = np.array([0.2, 0.1, 0.3, 0.05])
    res = summary(y_true, prob, threshold=0.5)
    assert res["alerts"] == 0
    assert res["precision"] == 0.0
    assert res["recall"] == 0.0
    assert res["f1"] == 0.0


def test_topk_table_handmade():
    y_true = np.array([0, 1, 0, 1, 1, 0])
    prob = np.array([0.1, 0.95, 0.8, 0.7, 0.4, 0.2])
    # Descending order of prob: idx 1 (1), idx 2 (0), idx 3 (1), idx 4 (1), idx 5 (0), idx 0 (0)
    rows = topk_table(y_true, prob, ks=(1, 3, 4))
    assert rows[0] == {"k": 1, "precision": pytest.approx(1.0), "recall": pytest.approx(1 / 3)}
    assert rows[1] == {"k": 3, "precision": pytest.approx(2 / 3), "recall": pytest.approx(2 / 3)}
    assert rows[2] == {"k": 4, "precision": pytest.approx(3 / 4), "recall": pytest.approx(1.0)}


def test_per_step_handmade():
    y_true = np.array([1, 0, 1, 1, 0, 0])
    prob = np.array([0.8, 0.6, 0.3, 0.9, 0.2, 0.1])
    steps = np.array([35, 35, 35, 36, 36, 37])

    rows = per_step(y_true, prob, steps, threshold=0.5)
    assert [r["step"] for r in rows] == [35, 36, 37]

    # Step 35: 2 illicit, 2 alerts (0.8, 0.6), 1 caught -> P=0.5, R=0.5
    assert rows[0]["illicit"] == 2
    assert rows[0]["alerts"] == 2
    assert rows[0]["caught"] == 1
    assert rows[0]["precision"] == pytest.approx(0.5)
    assert rows[0]["recall"] == pytest.approx(0.5)

    # Step 36: 1 illicit, 1 alert (0.9), 1 caught -> P=1.0, R=1.0
    assert rows[1]["illicit"] == 1
    assert rows[1]["alerts"] == 1
    assert rows[1]["caught"] == 1
    assert rows[1]["precision"] == pytest.approx(1.0)
    assert rows[1]["recall"] == pytest.approx(1.0)

    # Step 37: 0 illicit, 0 alerts -> precision and recall are NaN
    assert rows[2]["illicit"] == 0
    assert rows[2]["alerts"] == 0
    assert rows[2]["caught"] == 0
    assert np.isnan(rows[2]["precision"])
    assert np.isnan(rows[2]["recall"])


@pytest.mark.parametrize("delay", [2, 6])
@pytest.mark.parametrize("policy", ["expanding", "sliding"])
def test_walk_forward_no_leakage(delay, policy):
    # Synthetic node time steps 1..49, 4 labeled nodes per step plus 2 unlabeled nodes per step
    ts = np.repeat(np.arange(1, 50), 6)
    labeled = np.tile([True, True, True, True, False, False], 49)

    for s in range(35, 50):
        mask = walk_forward_train_mask(labeled, ts, target_step=s, delay=delay, policy=policy, window=10)
        assert mask.any(), f"Empty training mask at step={s}, delay={delay}, policy={policy}"
        assert labeled[mask].all(), "Training mask must include only labeled nodes"
        assert ts[mask].max() <= s - delay, (
            f"Label leakage detected at step={s}, delay={delay}, policy={policy}: "
            f"max train step {ts[mask].max()} > {s - delay}"
        )
        if policy == "sliding":
            assert ts[mask].min() >= max(1, (s - delay) - 9)
            assert len(np.unique(ts[mask])) <= 10
