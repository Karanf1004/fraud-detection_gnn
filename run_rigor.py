import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data import load_elliptic
from src.experiments import (
    BUDGET_PCT,
    configure_cpu,
    evaluate_periods,
    fit_tabular,
    run_cost_curves,
    run_walk_forward,
    select_threshold_f1,
    train_gnn_configurable,
)
from src.splits import get_test_split, get_validation_split
from src.train import predict_proba

TABULAR_SEEDS = (42, 43, 44, 45, 46)
GNN_SEEDS = (42, 43, 44)
MAX_BUDGET_SECONDS = 2.55 * 3600  # stay safely inside the 3-hour CPU budget


def _aggregate_multiseed(runs_df, out_path):
    """Aggregate per-seed runs into mean +/- std summary table and write CSV."""
    if runs_df.empty:
        return pd.DataFrame()
    metric_cols = [
        "pr_auc",
        "precision",
        "recall",
        "f1",
        "alerts",
        "budget_precision",
        "budget_recall",
        "budget_f1",
        "budget_alerts",
        "budget_caught",
    ]
    rows = []
    for (model, period), grp in runs_df.groupby(["model", "period"], sort=False):
        row = {
            "model": model,
            "period": period,
            "n_seeds": int(len(grp)),
            "val_threshold": float(grp["val_threshold"].iloc[0]),
            "chosen_params": str(grp["chosen_params"].iloc[0]),
        }
        for col in metric_cols:
            vals = grp[col].astype(float)
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_path, index=False)
    return summary_df


def _save_progress(tuning_rows, run_rows, out_dir):
    if tuning_rows:
        pd.DataFrame(tuning_rows).to_csv(os.path.join(out_dir, "tuning.csv"), index=False)
    if run_rows:
        runs_df = pd.DataFrame(run_rows)
        runs_df.to_csv(os.path.join(out_dir, "multiseed_runs.csv"), index=False)
        return _aggregate_multiseed(runs_df, os.path.join(out_dir, "multiseed.csv"))
    return pd.DataFrame()


def _load_existing(out_dir, force=False):
    tuning_path = os.path.join(out_dir, "tuning.csv")
    runs_path = os.path.join(out_dir, "multiseed_runs.csv")
    if force:
        return [], []
    tuning_rows = pd.read_csv(tuning_path).to_dict("records") if os.path.exists(tuning_path) else []
    run_rows = pd.read_csv(runs_path).to_dict("records") if os.path.exists(runs_path) else []
    return tuning_rows, run_rows


def _has_seed_done(run_rows, model_name, seed):
    periods = {r["period"] for r in run_rows if r["model"] == model_name and int(r["seed"]) == int(seed)}
    return periods == {"all (35-49)", "early (35-42)", "late (43-49)"}


def run_task1(graph, ts, y, out_dir="results", fixed_epochs=False, patience=40, force=False):
    """Run Task 1: validation split tuning, threshold selection, and multi-seed test eval."""
    os.makedirs(out_dir, exist_ok=True)
    t_total = time.time()
    X = graph.x.numpy()
    val_split = get_validation_split(graph, ts)
    test_split = get_test_split(graph, ts)
    tr_val_mask = val_split["train"]
    va_mask = val_split["val"]
    full_tr_mask = test_split["train"]

    tuning_rows, run_rows = _load_existing(out_dir, force=force)
    prior_seconds = sum(float(r.get("seconds", 0.0) or 0.0) for r in tuning_rows) + sum(
        float(r.get("train_seconds", 0.0) or 0.0) for r in run_rows if r.get("period") == "all (35-49)"
    )
    if tuning_rows or run_rows:
        print(f"[Resume] Loaded {len(tuning_rows)} tuning rows and {len(run_rows)} run rows (~{prior_seconds/60:.1f} min prior compute).", flush=True)

    def record_test_run(model_name, seed, val_thresh, chosen_params, prob_all, train_seconds):
        period_metrics = evaluate_periods(y, ts, graph, prob_all, threshold=val_thresh, budget_pct=BUDGET_PCT)
        for period_name, metrics in period_metrics.items():
            row = {
                "model": model_name,
                "period": period_name,
                "seed": seed,
                "val_threshold": round(val_thresh, 6),
                "chosen_params": chosen_params,
                "train_seconds": round(train_seconds, 2),
            }
            row.update(metrics)
            run_rows.append(row)

    # 1. Logistic Regression (default settings, threshold chosen on validation)
    print("\n[Task 1] 1/5 Logistic Regression ...", flush=True)
    lr_tune = [r for r in tuning_rows if r["model"] == "Logistic Regression"]
    if lr_tune:
        lr_thresh = float(lr_tune[0]["val_threshold"])
        print(f"  [Resume] Using saved val_threshold={lr_thresh:.4f}", flush=True)
    else:
        t0 = time.time()
        lr_val_prob = fit_tabular("Logistic Regression", X[tr_val_mask], y[tr_val_mask], X, seed=42)
        lr_val_ap = float(average_precision_score(y[va_mask], lr_val_prob[va_mask]))
        lr_thresh = select_threshold_f1(y[va_mask], lr_val_prob[va_mask])
        tuning_rows.append({
            "model": "Logistic Regression",
            "params": "class_weight=balanced, max_iter=1000",
            "val_pr_auc": round(lr_val_ap, 6),
            "val_threshold": round(lr_thresh, 6),
            "best_epoch": None,
            "selected": True,
            "seconds": round(time.time() - t0, 2),
        })
        print(f"  val PR-AUC={lr_val_ap:.4f}, val_threshold={lr_thresh:.4f}", flush=True)
        _save_progress(tuning_rows, run_rows, out_dir)

    for seed in TABULAR_SEEDS:
        if _has_seed_done(run_rows, "Logistic Regression", seed):
            continue
        ts_0 = time.time()
        prob = fit_tabular("Logistic Regression", X[full_tr_mask], y[full_tr_mask], X, seed=seed)
        record_test_run("Logistic Regression", seed, lr_thresh, "default", prob, time.time() - ts_0)
        _save_progress(tuning_rows, run_rows, out_dir)

    # 2. Random Forest (tune n_estimators in [100, 300], min_samples_leaf in [1, 3])
    print("\n[Task 1] 2/5 Random Forest (4-config validation grid) ...", flush=True)
    rf_existing = {r["params"]: r for r in tuning_rows if r["model"] == "Random Forest"}
    rf_candidates = []
    for n_est in (100, 300):
        for min_leaf in (1, 3):
            p_str = f"n_estimators={n_est}, min_samples_leaf={min_leaf}"
            if p_str in rf_existing:
                r = rf_existing[p_str]
                rf_candidates.append({
                    "n_estimators": n_est,
                    "min_samples_leaf": min_leaf,
                    "params": p_str,
                    "val_pr_auc": float(r["val_pr_auc"]),
                    "val_threshold": float(r["val_threshold"]),
                    "seconds": float(r["seconds"]),
                })
                continue
            t0 = time.time()
            val_prob = fit_tabular(
                "Random Forest", X[tr_val_mask], y[tr_val_mask], X,
                seed=42, n_estimators=n_est, min_samples_leaf=min_leaf,
            )
            val_ap = float(average_precision_score(y[va_mask], val_prob[va_mask]))
            val_thresh = select_threshold_f1(y[va_mask], val_prob[va_mask])
            dt = time.time() - t0
            rf_candidates.append({
                "n_estimators": n_est,
                "min_samples_leaf": min_leaf,
                "params": p_str,
                "val_pr_auc": val_ap,
                "val_threshold": val_thresh,
                "seconds": dt,
            })
            tuning_rows.append({
                "model": "Random Forest",
                "params": p_str,
                "val_pr_auc": round(val_ap, 6),
                "val_threshold": round(val_thresh, 6),
                "best_epoch": None,
                "selected": False,
                "seconds": round(dt, 2),
            })
            _save_progress(tuning_rows, run_rows, out_dir)
            print(f"  {p_str} -> val PR-AUC={val_ap:.4f}, thresh={val_thresh:.4f} ({dt:.1f}s)", flush=True)

    best_rf = max(rf_candidates, key=lambda c: c["val_pr_auc"])
    for r in tuning_rows:
        if r["model"] == "Random Forest":
            r["selected"] = (r["params"] == best_rf["params"])
    rf_param_str = best_rf["params"]
    print(f"  Selected RF: {rf_param_str}", flush=True)
    for seed in TABULAR_SEEDS:
        if _has_seed_done(run_rows, "Random Forest", seed):
            continue
        ts_0 = time.time()
        prob = fit_tabular(
            "Random Forest", X[full_tr_mask], y[full_tr_mask], X,
            seed=seed, n_estimators=best_rf["n_estimators"], min_samples_leaf=best_rf["min_samples_leaf"],
        )
        record_test_run("Random Forest", seed, best_rf["val_threshold"], rf_param_str, prob, time.time() - ts_0)
        _save_progress(tuning_rows, run_rows, out_dir)

    # 3 & 4. GCN and GraphSAGE (grid: hidden 32/64/128 x lr 0.01/0.005 x dropout 0.3/0.5)
    for gnn_idx, (gnn_key, gnn_label) in enumerate([("gcn", "GCN"), ("sage", "GraphSAGE")], start=3):
        print(f"\n[Task 1] {gnn_idx}/5 {gnn_label} (12-config validation grid) ...", flush=True)
        existing_gnn = {
            r["params"].split(", epochs=")[0]: r
            for r in tuning_rows
            if r["model"] == gnn_label
        }
        candidates = []
        for hidden in (32, 64, 128):
            for lr in (0.01, 0.005):
                for dropout in (0.3, 0.5):
                    cfg_key = f"hidden={hidden}, lr={lr}, dropout={dropout}"
                    if cfg_key in existing_gnn:
                        r = existing_gnn[cfg_key]
                        ep_val = int(r["best_epoch"])
                        candidates.append({
                            "hidden": hidden,
                            "lr": lr,
                            "dropout": dropout,
                            "epochs": ep_val,
                            "params": r["params"],
                            "val_pr_auc": float(r["val_pr_auc"]),
                            "val_threshold": float(r["val_threshold"]),
                            "seconds": float(r["seconds"]),
                        })
                        print(f"  [Resume] {r['params']} -> val PR-AUC={float(r['val_pr_auc']):.4f}", flush=True)
                        continue

                    t0 = time.time()
                    model, edge_index, best_ep, val_ap = train_gnn_configurable(
                        gnn_key,
                        graph,
                        y,
                        tr_val_mask,
                        val_mask=None if fixed_epochs else va_mask,
                        epochs=200,
                        lr=lr,
                        hidden=hidden,
                        dropout=dropout,
                        seed=42,
                        eval_every=10,
                        min_epochs=40,
                        patience=patience,
                        log_every=0,
                    )
                    val_prob = predict_proba(model, graph, edge_index)
                    if val_ap is None:
                        val_ap = float(average_precision_score(y[va_mask], val_prob[va_mask]))
                    val_thresh = select_threshold_f1(y[va_mask], val_prob[va_mask])
                    dt = time.time() - t0
                    p_str = f"{cfg_key}, epochs={best_ep}"
                    candidates.append({
                        "hidden": hidden,
                        "lr": lr,
                        "dropout": dropout,
                        "epochs": best_ep,
                        "params": p_str,
                        "val_pr_auc": val_ap,
                        "val_threshold": val_thresh,
                        "seconds": dt,
                    })
                    tuning_rows.append({
                        "model": gnn_label,
                        "params": p_str,
                        "val_pr_auc": round(val_ap, 6),
                        "val_threshold": round(val_thresh, 6),
                        "best_epoch": best_ep,
                        "selected": False,
                        "seconds": round(dt, 2),
                    })
                    _save_progress(tuning_rows, run_rows, out_dir)
                    print(
                        f"  h={hidden}, lr={lr}, drop={dropout}, ep={best_ep} -> "
                        f"val PR-AUC={val_ap:.4f}, thresh={val_thresh:.4f} ({dt:.1f}s)",
                        flush=True,
                    )

        best_cfg = max(candidates, key=lambda c: c["val_pr_auc"])
        for r in tuning_rows:
            if r["model"] == gnn_label:
                r["selected"] = (r["params"] == best_cfg["params"])
        param_str = best_cfg["params"]
        _save_progress(tuning_rows, run_rows, out_dir)
        print(f"  Selected {gnn_label}: {param_str}", flush=True)

        for s_idx, seed in enumerate(GNN_SEEDS):
            if _has_seed_done(run_rows, gnn_label, seed):
                print(f"  [Resume] Skipping already finished {gnn_label} seed={seed}", flush=True)
                continue
            total_compute = prior_seconds + (time.time() - t_total)
            if gnn_key == "gcn" and s_idx >= 2 and total_compute > MAX_BUDGET_SECONDS:
                print(f"  [Budget guard] Skipping GCN seed {seed} at {total_compute/60:.1f} min.", flush=True)
                break
            ts_0 = time.time()
            model, edge_index, _, _ = train_gnn_configurable(
                gnn_key,
                graph,
                y,
                full_tr_mask,
                val_mask=None,
                epochs=best_cfg["epochs"],
                lr=best_cfg["lr"],
                hidden=best_cfg["hidden"],
                dropout=best_cfg["dropout"],
                seed=seed,
                log_every=0,
            )
            prob = predict_proba(model, graph, edge_index)
            dt = time.time() - ts_0
            print(f"  {gnn_label} final seed={seed} finished in {dt:.1f}s", flush=True)
            record_test_run(gnn_label, seed, best_cfg["val_threshold"], param_str, prob, dt)
            _save_progress(tuning_rows, run_rows, out_dir)

    # 5. GAT (default settings only, threshold chosen on validation)
    print("\n[Task 1] 5/5 GAT (default settings, validation threshold + 3 seeds) ...", flush=True)
    gat_tune = [r for r in tuning_rows if r["model"] == "GAT"]
    if gat_tune:
        gat_thresh = float(gat_tune[0]["val_threshold"])
        print(f"  [Resume] Using saved GAT val_threshold={gat_thresh:.4f}", flush=True)
    else:
        t0 = time.time()
        gat_val_model, gat_val_ei, _, _ = train_gnn_configurable(
            "gat", graph, y, tr_val_mask, val_mask=None, epochs=200, lr=0.01, hidden=64, dropout=0.5, seed=42, log_every=0
        )
        gat_val_prob = predict_proba(gat_val_model, graph, gat_val_ei)
        gat_val_ap = float(average_precision_score(y[va_mask], gat_val_prob[va_mask]))
        gat_thresh = select_threshold_f1(y[va_mask], gat_val_prob[va_mask])
        dt_val = time.time() - t0
        tuning_rows.append({
            "model": "GAT",
            "params": "hidden=64, lr=0.01, dropout=0.5, epochs=200 (default)",
            "val_pr_auc": round(gat_val_ap, 6),
            "val_threshold": round(gat_thresh, 6),
            "best_epoch": 200,
            "selected": True,
            "seconds": round(dt_val, 2),
        })
        _save_progress(tuning_rows, run_rows, out_dir)
        print(f"  GAT val PR-AUC={gat_val_ap:.4f}, val_threshold={gat_thresh:.4f} ({dt_val:.1f}s)", flush=True)

    for s_idx, seed in enumerate(GNN_SEEDS):
        if _has_seed_done(run_rows, "GAT", seed):
            print(f"  [Resume] Skipping already finished GAT seed={seed}", flush=True)
            continue
        total_compute = prior_seconds + (time.time() - t_total)
        if s_idx >= 2 and total_compute > MAX_BUDGET_SECONDS:
            print(f"  [Budget guard] Skipping GAT seed {seed} at {total_compute/60:.1f} min.", flush=True)
            break
        ts_0 = time.time()
        model, edge_index, _, _ = train_gnn_configurable(
            "gat", graph, y, full_tr_mask, val_mask=None, epochs=200, lr=0.01, hidden=64, dropout=0.5, seed=seed, log_every=0
        )
        prob = predict_proba(model, graph, edge_index)
        dt = time.time() - ts_0
        print(f"  GAT final seed={seed} finished in {dt:.1f}s", flush=True)
        record_test_run("GAT", seed, gat_thresh, "default (hidden=64, lr=0.01, dropout=0.5, epochs=200)", prob, dt)
        _save_progress(tuning_rows, run_rows, out_dir)

    summary_df = _save_progress(tuning_rows, run_rows, out_dir)
    print(f"\n[Task 1] Complete in {(time.time() - t_total)/60:.2f} min -> {out_dir}/multiseed.csv", flush=True)
    return summary_df


def main():
    parser = argparse.ArgumentParser(description="Rigorous evaluation suite for Elliptic fraud detection.")
    parser.add_argument("--task", choices=["all", "1", "2", "3", "23"], default="all")
    parser.add_argument("--fixed-epochs", action="store_true", help="Disable validation early stopping for GNN tuning.")
    parser.add_argument("--patience", type=int, default=40, help="Validation early-stopping patience in epochs.")
    parser.add_argument("--force", action="store_true", help="Ignore existing Task 1 checkpoints and run from scratch.")
    args = parser.parse_args()

    configure_cpu(4)
    t0 = time.time()
    print("Loading Elliptic dataset ...", flush=True)
    graph, ts, y = load_elliptic()
    print(f"Dataset loaded in {time.time() - t0:.1f}s", flush=True)

    if args.task in ("all", "1"):
        run_task1(graph, ts, y, fixed_epochs=args.fixed_epochs, patience=args.patience, force=args.force)

    if args.task in ("all", "2", "3", "23"):
        _, _, scores_by_key = run_walk_forward(graph, ts, y, delays=(2, 6), window=10, budget_pct=BUDGET_PCT, seed=42)
        if args.task in ("all", "3", "23"):
            run_cost_curves(graph, ts, y, scores_by_key, delay=2)

    print(f"\nTotal runtime: {(time.time() - t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
