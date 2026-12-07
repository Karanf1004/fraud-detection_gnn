import numpy as np

from src.data import labeled_mask, period_mask

TRAIN_STEPS = (1, 24)
VAL_STEPS = (25, 34)
FULL_TRAIN_STEPS = (1, 34)
TEST_STEPS = (35, 49)
EARLY_TEST_STEPS = (35, 42)
LATE_TEST_STEPS = (43, 49)


def get_validation_split(graph, ts):
    """Return train (steps 1-24) and validation (steps 25-34) boolean masks."""
    return {
        "train": period_mask(graph, ts, *TRAIN_STEPS),
        "val": period_mask(graph, ts, *VAL_STEPS),
    }


def get_test_split(graph, ts):
    """Return full-train (steps 1-34) and test period masks (all, early, late)."""
    return {
        "train": period_mask(graph, ts, *FULL_TRAIN_STEPS),
        "all (35-49)": period_mask(graph, ts, *TEST_STEPS),
        "early (35-42)": period_mask(graph, ts, *EARLY_TEST_STEPS),
        "late (43-49)": period_mask(graph, ts, *LATE_TEST_STEPS),
    }


def walk_forward_train_mask(labeled, ts, target_step, delay, policy, window=10):
    """Build a training mask for scoring `target_step` under a label delay `delay`.

    Only labeled nodes with time step <= target_step - delay are eligible for
    walk-forward policies ('expanding' or 'sliding').
    """
    labeled = np.asarray(labeled, dtype=bool)
    ts = np.asarray(ts)
    if policy == "static":
        return labeled & (ts >= FULL_TRAIN_STEPS[0]) & (ts <= FULL_TRAIN_STEPS[1])

    max_train_step = int(target_step) - int(delay)
    if max_train_step < 1:
        raise ValueError(
            f"No training steps available for target_step={target_step} with delay={delay}."
        )

    if policy == "expanding":
        min_train_step = 1
    elif policy == "sliding":
        min_train_step = max(1, max_train_step - int(window) + 1)
    else:
        raise ValueError(f"Unknown policy '{policy}'. Choose from 'static', 'expanding', 'sliding'.")

    return labeled & (ts >= min_train_step) & (ts <= max_train_step)


def walk_forward_graph_mask(graph, ts, target_step, delay, policy, window=10):
    """Convenience wrapper around `walk_forward_train_mask` for a PyG graph."""
    return walk_forward_train_mask(labeled_mask(graph), ts, target_step, delay, policy, window=window)
