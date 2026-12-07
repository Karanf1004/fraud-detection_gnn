import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from torch_geometric.utils import to_undirected

from src.data import period_mask
from src.evaluate import summary
from src.models import build_model
from src.splits import (
    EARLY_TEST_STEPS,
    LATE_TEST_STEPS,
    TEST_STEPS,
    get_test_split,
    get_validation_split,
    walk_forward_graph_mask,
)
from src.train import predict_proba, train_gnn

CPU_THREADS = 4
BUDGET_PCT = 0.05
COST_BUDGET_PCTS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50)
MISSED_COSTS = (10, 50, 100, 500)
WALK_FORWARD_BLOCKS = (
    ("35-42", 35, 42),
    ("43-46", 43, 46),
    ("47-49", 47, 49),
)


def configure_cpu(threads=CPU_THREADS):
    """Restrict PyTorch to CPU with a fixed thread count."""
    torch.set_num_threads(threads)


def select_threshold_f1(y_true, prob):
    """Pick the probability threshold maximizing illicit-class F1 on validation."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, prob)
    if len(thresholds) == 0:
        return 0.5
    p = precisions[:-1]
    r = recalls[:-1]
    f1s = 2.0 * p * r / np.maximum(p + r, 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def top_pct_predictions(prob, steps, pct=BUDGET_PCT):
    """Return boolean alert mask selecting the top `pct` scored transactions per step."""
    prob = np.asarray(prob)
    steps = np.asarray(steps)
    alerts = np.zeros(len(prob), dtype=bool)
    for t in np.unique(steps):
        idx = np.where(steps == t)[0]
        k = max(1, min(len(idx), int(round(pct * len(idx)))))
        chosen = idx[np.argsort(-prob[idx], kind="mergesort")[:k]]
        alerts[chosen] = True
    return alerts


def evaluate_at_budget(y_true, prob, steps, pct=BUDGET_PCT):
    """Compute illicit precision, recall, F1, alerts, and caught at top-`pct` per step."""
    alerts_mask = top_pct_predictions(prob, steps, pct=pct)
    res = summary(y_true, alerts_mask.astype(float), threshold=0.5)
    caught = int((alerts_mask & (y_true == 1)).sum())
    return {
        "precision": res["precision"],
        "recall": res["recall"],
        "f1": res["f1"],
        "alerts": res["alerts"],
        "caught": caught,
    }


def _forward_with_dropout(model, name, x, edge_index, dropout):
    """Apply `src.models` layers while allowing configurable dropout during tuning."""
    if abs(dropout - 0.5) < 1e-9:
        return model(x, edge_index)
    if name in ("gcn", "sage"):
        h = F.relu(model.conv1(x, edge_index))
        h = F.dropout(h, p=dropout, training=model.training)
        return model.conv2(h, edge_index)
    if name == "gat":
        h = F.elu(model.conv1(x, edge_index))
        h = F.dropout(h, p=dropout, training=model.training)
        return model.conv2(h, edge_index)
    raise ValueError(f"Unsupported GNN name '{name}'.")


def train_gnn_configurable(
    name,
    graph,
    y,
    train_mask,
    val_mask=None,
    epochs=200,
    lr=0.01,
    hidden=64,
    dropout=0.5,
    seed=42,
    eval_every=10,
    min_epochs=40,
    patience=40,
    log_every=50,
):
    """Train a GNN reusing `src.models` / `src.train`, optionally tuning dropout and early stopping.

    When `dropout == 0.5` and `val_mask is None`, delegates directly to `src.train.train_gnn`.
    Returns `(model, edge_index, best_epoch, best_val_pr_auc)`.
    """
    if abs(dropout - 0.5) < 1e-9 and val_mask is None:
        model, edge_index = train_gnn(
            name, graph, y, train_mask, epochs=epochs, lr=lr, hidden=hidden,
            seed=seed, log_every=log_every,
        )
        return model, edge_index, epochs, None

    torch.manual_seed(seed)
    edge_index = to_undirected(graph.edge_index)
    y_t = torch.from_numpy(y).long()
    tr = torch.from_numpy(train_mask)

    n_pos = int(y[train_mask].sum())
    n_neg = int(train_mask.sum()) - n_pos
    class_weights = torch.tensor([1.0, n_neg / n_pos])

    model = build_model(name, graph.num_node_features, hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    best_val_ap = -1.0
    best_epoch = epochs
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = _forward_with_dropout(model, name, graph.x, edge_index, dropout)
        loss = F.cross_entropy(out[tr], y_t[tr], weight=class_weights)
        loss.backward()
        optimizer.step()

        if val_mask is not None and epoch >= min_epochs and (epoch % eval_every == 0 or epoch == epochs):
            prob = predict_proba(model, graph, edge_index)
            val_ap = float(average_precision_score(y[val_mask], prob[val_mask]))
            if val_ap > best_val_ap + 1e-4:
                best_val_ap = val_ap
                best_epoch = epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += eval_every
                if no_improve >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, edge_index, best_epoch, (best_val_ap if val_mask is not None else None)


def fit_tabular(model_name, X_train, y_train, X_all, seed=42, **params):
    """Fit Logistic Regression or Random Forest on training rows and score all nodes."""
    if model_name == "Logistic Regression":
        scaler = StandardScaler().fit(X_train)
        clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
        clf.fit(scaler.transform(X_train), y_train)
        return clf.predict_proba(scaler.transform(X_all))[:, 1]
    if model_name == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 100),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            class_weight="balanced",
            n_jobs=CPU_THREADS,
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        return clf.predict_proba(X_all)[:, 1]
    raise ValueError(f"Unknown tabular model '{model_name}'.")


def evaluate_periods(y, ts, graph, prob, threshold, budget_pct=BUDGET_PCT):
    """Evaluate a score vector on all (35-49), early (35-42), and late (43-49) periods."""
    test_split = get_test_split(graph, ts)
    rows = {}
    for period_name in ("all (35-49)", "early (35-42)", "late (43-49)"):
        m = test_split[period_name]
        res = summary(y[m], prob[m], threshold=threshold)
        bud = evaluate_at_budget(y[m], prob[m], ts[m], pct=budget_pct)
        rows[period_name] = {
            "pr_auc": res["pr_auc"],
            "precision": res["precision"],
            "recall": res["recall"],
            "f1": res["f1"],
            "alerts": res["alerts"],
            "budget_precision": bud["precision"],
            "budget_recall": bud["recall"],
            "budget_f1": bud["f1"],
            "budget_alerts": bud["alerts"],
            "budget_caught": bud["caught"],
        }
    return rows


def run_walk_forward(
    graph,
    ts,
    y,
    delays=(2, 6),
    window=10,
    budget_pct=BUDGET_PCT,
    seed=42,
    out_dir="results",
    docs_dir="docs",
):
    """Run Task 2: static vs expanding vs sliding-window Random Forest walk-forward evaluation.

    Returns `(df_steps, df_blocks, scores_by_key)` where `scores_by_key[(delay, policy)]`
    holds the out-of-sample test scores aligned with `ts` for test steps 35-49.
    """
    t_start = time.time()
    X = graph.x.numpy()
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(docs_dir, exist_ok=True)

    # Static RF trained once on steps 1-34
    static_mask = period_mask(graph, ts, 1, 34)
    static_prob_all = fit_tabular("Random Forest", X[static_mask], y[static_mask], X, seed=seed, n_estimators=100)

    step_rows = []
    block_rows = []
    scores_by_key = {}

    for delay in delays:
        for policy in ("static", "expanding", "sliding"):
            policy_scores = np.full(len(y), np.nan, dtype=float)

            for s in range(TEST_STEPS[0], TEST_STEPS[1] + 1):
                test_step_mask = period_mask(graph, ts, s, s)
                if policy == "static":
                    step_prob = static_prob_all[test_step_mask]
                else:
                    tr_mask = walk_forward_graph_mask(graph, ts, target_step=s, delay=delay, policy=policy, window=window)
                    # Runtime leakage guard
                    assert int(ts[tr_mask].max()) <= s - delay, (
                        f"Leakage at step={s}, delay={delay}, policy={policy}: max train step {ts[tr_mask].max()}"
                    )
                    clf = RandomForestClassifier(
                        n_estimators=100,
                        class_weight="balanced",
                        n_jobs=CPU_THREADS,
                        random_state=seed,
                    )
                    clf.fit(X[tr_mask], y[tr_mask])
                    step_prob = clf.predict_proba(X[test_step_mask])[:, 1]

                policy_scores[test_step_mask] = step_prob
                y_s = y[test_step_mask]
                ts_s = ts[test_step_mask]
                bud = evaluate_at_budget(y_s, step_prob, ts_s, pct=budget_pct)
                t05 = summary(y_s, step_prob, threshold=0.5)
                n_ill = int(y_s.sum())
                pr_auc = float(average_precision_score(y_s, step_prob)) if n_ill > 0 else float("nan")

                step_rows.append({
                    "delay": delay,
                    "policy": policy,
                    "step": s,
                    "n_labeled": int(test_step_mask.sum()),
                    "illicit": n_ill,
                    "alerts": bud["alerts"],
                    "caught": bud["caught"],
                    "precision_budget": bud["precision"],
                    "recall_budget": bud["recall"],
                    "pr_auc": pr_auc,
                    "noisy_step": bool(n_ill < 10),
                    "alerts_t05": t05["alerts"],
                    "caught_t05": int(((step_prob >= 0.5) & (y_s == 1)).sum()),
                    "recall_t05": t05["recall"],
                })

            scores_by_key[(delay, policy)] = policy_scores

            # Block summaries (35-42, 43-46, 47-49)
            for block_name, a, b in WALK_FORWARD_BLOCKS:
                bm = period_mask(graph, ts, a, b)
                y_b = y[bm]
                p_b = policy_scores[bm]
                ts_b = ts[bm]
                bud_b = evaluate_at_budget(y_b, p_b, ts_b, pct=budget_pct)
                n_ill_b = int(y_b.sum())
                noisy_cnt = sum(
                    1 for r in step_rows
                    if r["delay"] == delay and r["policy"] == policy and a <= r["step"] <= b and r["noisy_step"]
                )
                block_rows.append({
                    "delay": delay,
                    "policy": policy,
                    "block": block_name,
                    "n_labeled": int(bm.sum()),
                    "illicit": n_ill_b,
                    "alerts": bud_b["alerts"],
                    "caught": bud_b["caught"],
                    "precision_budget": bud_b["precision"],
                    "recall_budget": bud_b["recall"],
                    "pr_auc": float(average_precision_score(y_b, p_b)),
                    "noisy_steps_in_block": noisy_cnt,
                })

            # Also compute 43-49 combined summary for convenience
            bm_late = period_mask(graph, ts, *LATE_TEST_STEPS)
            bud_late = evaluate_at_budget(y[bm_late], policy_scores[bm_late], ts[bm_late], pct=budget_pct)
            block_rows.append({
                "delay": delay,
                "policy": policy,
                "block": "43-49",
                "n_labeled": int(bm_late.sum()),
                "illicit": int(y[bm_late].sum()),
                "alerts": bud_late["alerts"],
                "caught": bud_late["caught"],
                "precision_budget": bud_late["precision"],
                "recall_budget": bud_late["recall"],
                "pr_auc": float(average_precision_score(y[bm_late], policy_scores[bm_late])),
                "noisy_steps_in_block": sum(
                    1 for r in step_rows
                    if r["delay"] == delay and r["policy"] == policy and 43 <= r["step"] <= 49 and r["noisy_step"]
                ),
            })

    df_steps = pd.DataFrame(step_rows)
    df_blocks = pd.DataFrame(block_rows)
    df_steps.to_csv(os.path.join(out_dir, "walk_forward.csv"), index=False)
    df_blocks.to_csv(os.path.join(out_dir, "walk_forward_blocks.csv"), index=False)

    _plot_walk_forward(df_steps, delays=delays, out_path=os.path.join(docs_dir, "walk_forward.png"))
    print(f"Walk-forward finished in {time.time() - t_start:.1f}s -> {out_dir}/walk_forward.csv", flush=True)
    return df_steps, df_blocks, scores_by_key


def _plot_walk_forward(df_steps, delays=(2, 6), out_path="docs/walk_forward.png"):
    """Plot recall at top-5% alert budget over time for static and walk-forward policies."""
    fig, axes = plt.subplots(1, len(delays), figsize=(13, 5), sharey=True)
    if len(delays) == 1:
        axes = [axes]

    styles = {
        "static": {"label": "Static (trained 1–34)", "color": "#475569", "ls": "--", "marker": "o"},
        "expanding": {"label": "Walk-forward Expanding", "color": "#2563eb", "ls": "-", "marker": "s"},
        "sliding": {"label": "Walk-forward Sliding (10 steps)", "color": "#16a34a", "ls": "-", "marker": "^"},
    }

    for ax, delay in zip(axes, delays):
        sub = df_steps[df_steps["delay"] == delay]
        ax.axvspan(42.5, 49.5, color="#fee2e2", alpha=0.45, label="Drift period (step 43+)")
        ax.axvline(43.0, color="#dc2626", linestyle=":", linewidth=1.8, label="Step 43 break")

        for policy in ("static", "expanding", "sliding"):
            p_df = sub[sub["policy"] == policy].sort_values("step")
            st = styles[policy]
            ax.plot(
                p_df["step"],
                p_df["recall_budget"],
                label=st["label"],
                color=st["color"],
                linestyle=st["ls"],
                marker=st["marker"],
                linewidth=2.0,
                markersize=5,
            )

        # Highlight noisy steps (< 10 illicit) without floating text overlapping markers
        noisy_steps = sorted(sub[sub["noisy_step"]]["step"].unique())
        for idx_ns, ns in enumerate(noisy_steps):
            ax.axvspan(
                ns - 0.35,
                ns + 0.35,
                color="#fef3c7",
                alpha=0.55,
                label=f"Low-count steps ({', '.join(map(str, noisy_steps))}: <10 illicit)" if idx_ns == 0 else None,
            )

        ax.set_title(f"Label Delay D = {delay} steps", fontsize=11, fontweight="bold")
        ax.set_xlabel("Test Time Step", fontsize=10)
        ax.set_xticks(range(35, 50))
        ax.set_ylim(-0.04, 1.05)
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Recall at Top-5% Alert Budget", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Random Forest Recall at Top-5% Per-Step Budget: Static vs. Walk-Forward Retraining",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.11, 1, 0.94])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_cost_curves(
    graph,
    ts,
    y,
    scores_by_key,
    delay=2,
    budgets=COST_BUDGET_PCTS,
    missed_costs=MISSED_COSTS,
    out_dir="results",
    docs_dir="docs",
):
    """Run Task 3: compute and plot cost curves for static vs walk-forward (D=2)."""
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(docs_dir, exist_ok=True)

    periods = (
        ("early (35-42)", EARLY_TEST_STEPS),
        ("late (43-49)", LATE_TEST_STEPS),
    )
    policies = ("static", "expanding", "sliding")

    rows = []
    for period_name, (a, b) in periods:
        m = period_mask(graph, ts, a, b)
        y_p = y[m]
        ts_p = ts[m]
        total_labeled = int(m.sum())
        total_illicit = int(y_p.sum())

        for policy in policies:
            prob_p = scores_by_key[(delay, policy)][m]
            for pct_int in budgets:
                bud = evaluate_at_budget(y_p, prob_p, ts_p, pct=pct_int / 100.0)
                alerts = bud["alerts"]
                caught = bud["caught"]
                missed = total_illicit - caught
                for fn_cost in missed_costs:
                    total_cost = int(alerts + fn_cost * missed)
                    rows.append({
                        "period": period_name,
                        "delay": delay,
                        "policy": policy,
                        "budget_pct": pct_int,
                        "alert_cost_unit": 1,
                        "missed_cost_unit": fn_cost,
                        "total_labeled": total_labeled,
                        "total_illicit": total_illicit,
                        "alerts": alerts,
                        "caught": caught,
                        "missed": missed,
                        "total_cost": total_cost,
                    })

    df = pd.DataFrame(rows)
    # Mark minimum total cost budget per (period, policy, missed_cost_unit)
    df["is_min_cost"] = False
    for (period_name, policy, fn_cost), grp in df.groupby(["period", "policy", "missed_cost_unit"]):
        min_idx = grp["total_cost"].idxmin()
        df.loc[min_idx, "is_min_cost"] = True

    df.to_csv(os.path.join(out_dir, "cost_curves.csv"), index=False)
    _plot_cost_curves(df, missed_costs=missed_costs, out_path=os.path.join(docs_dir, "cost_curve.png"))
    print(f"Cost curves finished in {time.time() - t_start:.1f}s -> {out_dir}/cost_curves.csv", flush=True)
    return df


def _plot_cost_curves(df, missed_costs=MISSED_COSTS, out_path="docs/cost_curve.png"):
    """Plot total assumed cost vs. top-k% alert budget for early (35-42) and late (43-49)."""
    periods = ("early (35-42)", "late (43-49)")
    period_titles = {
        "early (35-42)": "Early Test Period (Steps 35–42)",
        "late (43-49)": "Late Test Period (Steps 43–49, Drift)",
    }
    policy_styles = {
        "static": {"label": "Static (1–34)", "color": "#475569", "ls": "--"},
        "expanding": {"label": "Walk-forward Expanding (D=2)", "color": "#2563eb", "ls": "-"},
        "sliding": {"label": "Walk-forward Sliding-10 (D=2)", "color": "#16a34a", "ls": "-"},
    }

    fig, axes = plt.subplots(len(periods), len(missed_costs), figsize=(16, 7.8), sharex=True)

    for r_idx, period_name in enumerate(periods):
        for c_idx, fn_cost in enumerate(missed_costs):
            ax = axes[r_idx, c_idx]
            sub = df[(df["period"] == period_name) & (df["missed_cost_unit"] == fn_cost)]

            for policy, st in policy_styles.items():
                p_df = sub[sub["policy"] == policy].sort_values("budget_pct")
                ax.plot(
                    p_df["budget_pct"],
                    p_df["total_cost"],
                    label=st["label"],
                    color=st["color"],
                    linestyle=st["ls"],
                    linewidth=2.0,
                )
                min_row = p_df[p_df["is_min_cost"]].iloc[0]
                ax.scatter(
                    [min_row["budget_pct"]],
                    [min_row["total_cost"]],
                    color=st["color"],
                    marker="*",
                    s=110,
                    zorder=5,
                    edgecolor="black",
                    linewidth=0.6,
                )

            if r_idx == 0:
                ax.set_title(f"Missed Fraud Cost = {fn_cost} units\n{period_titles[period_name]}", fontsize=10, fontweight="bold")
            else:
                ax.set_title(f"{period_titles[period_name]}", fontsize=10, fontweight="bold")
                ax.set_xlabel("Alert Budget (top-k% per step)", fontsize=9.5)

            if c_idx == 0:
                ax.set_ylabel("Total Assumed Cost (units)", fontsize=9.5)

            ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, fontsize=10, bbox_to_anchor=(0.5, 0.035))
    fig.suptitle(
        "Cost Curves by Alert Budget (Stars Mark Minimum-Cost Budget per Policy)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.008,
        "Disclaimer: Costs (1 unit per analyst alert; 10, 50, 100, or 500 units per missed fraud) are illustrative assumptions, not real operational data.",
        ha="center",
        fontsize=9.5,
        style="italic",
        color="#334155",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
