import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data import load_elliptic, period_mask
from src.train import train_gnn, predict_proba
from src.evaluate import summary

graph, ts, y = load_elliptic()
X = graph.x.numpy()
train_mask = period_mask(graph, ts, 1, 34)

scores = {}   # model name -> fraud probability for every node in the graph

# --- Tabular baselines (ignore the edges) ---
scaler = StandardScaler().fit(X[train_mask])
lr = LogisticRegression(class_weight="balanced", max_iter=1000)
lr.fit(scaler.transform(X[train_mask]), y[train_mask])
scores["Logistic Regression"] = lr.predict_proba(scaler.transform(X))[:, 1]

rf = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)
rf.fit(X[train_mask], y[train_mask])
scores["Random Forest"] = rf.predict_proba(X)[:, 1]

# --- Graph models ---
for name, label in [("gcn", "GCN"), ("sage", "GraphSAGE"), ("gat", "GAT")]:
    print("\nTraining", label, "...")
    model, edge_index = train_gnn(name, graph, y, train_mask)
    scores[label] = predict_proba(model, graph, edge_index)

# --- Evaluate: whole test period, before the break, after the break ---
periods = {
    "all (35-49)": (35, 49),
    "early (35-42)": (35, 42),
    "late (43-49)": (43, 49),
}

rows = []
for model_name, prob in scores.items():
    for period_name, (a, b) in periods.items():
        m = period_mask(graph, ts, a, b)
        result = summary(y[m], prob[m])
        result["model"] = model_name
        result["period"] = period_name
        rows.append(result)

results = pd.DataFrame(rows)
results = results[["model", "period", "precision", "recall", "f1", "pr_auc", "alerts"]]
results = results.round(3)

os.makedirs("results", exist_ok=True)
results.to_csv("results/comparison.csv", index=False)
print(results.to_string(index=False))
