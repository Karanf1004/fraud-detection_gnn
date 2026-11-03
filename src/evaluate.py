import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support


def summary(y_true, prob, threshold=0.5):
    """Illicit-class precision, recall, F1 at a threshold, plus threshold-free PR-AUC."""
    pred = (prob >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, labels=[1], zero_division=0)
    return {
        "precision": float(p[0]), "recall": float(r[0]), "f1": float(f[0]),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "alerts": int(pred.sum()),
    }


def topk_table(y_true, prob, ks=(25, 50, 100, 200)):
    """Precision and recall if analysts review only the k highest-scored transactions."""
    order = np.argsort(-prob)
    labels = y_true[order]
    n_pos = y_true.sum()
    return [{"k": k,
             "precision": float(labels[:k].sum() / k),
             "recall": float(labels[:k].sum() / n_pos)} for k in ks]


def per_step(y_true, prob, steps, threshold=0.5):
    """Precision and recall for each time step separately."""
    rows = []
    for t in sorted(np.unique(steps)):
        m = steps == t
        pred = prob[m] >= threshold
        tp = int((pred & (y_true[m] == 1)).sum())
        alerts = int(pred.sum())
        n_ill = int(y_true[m].sum())
        rows.append({"step": int(t), "illicit": n_ill, "alerts": alerts, "caught": tp,
                     "precision": tp / alerts if alerts else float("nan"),
                     "recall": tp / n_ill if n_ill else float("nan")})
    return rows
