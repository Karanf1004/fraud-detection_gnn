import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.data import load_elliptic, period_mask

graph, ts, y = load_elliptic()
X = graph.x.numpy()

train_mask = period_mask(graph, ts, 1, 34)
test_mask = period_mask(graph, ts, 35, 49)

rf = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)
rf.fit(X[train_mask], y[train_mask])

ids = np.where(test_mask)[0]                       # node IDs of the test transactions
all_prob = rf.predict_proba(X)[:, 1]
prob = all_prob[ids]

# How connected is each transaction? (a simple graph fact to show in the app)
src, dst = graph.edge_index.numpy()
n = graph.num_nodes
in_deg = np.bincount(dst, minlength=n)[ids]
out_deg = np.bincount(src, minlength=n)[ids]

os.makedirs("models", exist_ok=True)
joblib.dump(rf, "models/rf.joblib", compress=3)
np.savez_compressed(
    "models/demo_data.npz",
    ids=ids,
    X=X[ids],
    y=y[ids],
    steps=ts[ids],
    prob=prob,
    in_deg=in_deg,
    out_deg=out_deg,
    edge_src=src,
    edge_dst=dst,
    all_prob=all_prob,
)
print("Saved model and", len(ids), "test transactions")
