import joblib
import numpy as np
import shap
from flask import Flask, request, render_template_string

from src.evaluate import per_step

THRESHOLD = 0.5
BREAK_STEP = 43

rf = joblib.load("models/rf.joblib")
d = np.load("models/demo_data.npz")
ids, X, y, steps, prob = d["ids"], d["X"], d["y"], d["steps"], d["prob"]
in_deg, out_deg = d["in_deg"], d["out_deg"]

explainer = shap.TreeExplainer(rf)
position = {int(n): i for i, n in enumerate(ids)}     # node id -> row in the arrays

# Model health table: one row per test time step
health = []
for r in per_step(y, prob, steps, THRESHOLD):
    health.append({
        "step": r["step"],
        "illicit": r["illicit"],
        "alerts": r["alerts"],
        "caught": r["caught"],
        "recall": "-" if np.isnan(r["recall"]) else f"{r['recall']:.2f}",
        "after_break": r["step"] >= BREAK_STEP,
    })

# Suggested transactions to try
top_scored = [int(ids[i]) for i in np.argsort(-prob)[:5]]
late_missed = np.where((y == 1) & (steps >= BREAK_STEP) & (prob < THRESHOLD))[0]
late_missed = [int(ids[i]) for i in late_missed[np.argsort(prob[late_missed])][:5]]


def explain(i, k=5):
    sv = explainer.shap_values(X[i:i + 1])
    if isinstance(sv, list):          # older shap: one array per class
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # newer shap: (samples, features, classes)
        sv = sv[:, :, 1]
    sv = sv[0]
    order = np.argsort(-np.abs(sv))[:k]
    return [{
        "feature": int(f),
        "group": "local" if f < 93 else "neighbor-aggregated",
        "value": float(X[i, f]),
        "shap": float(sv[f]),
        "direction": "toward fraud" if sv[f] > 0 else "away from fraud",
    } for f in order]


PAGE = """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Fraud review demo</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 860px; margin: 2rem auto; padding: 0 1rem; color: #222; }
  h1 { margin-bottom: 0.2rem; }
  .sub { color: #666; margin-top: 0; }
  .card { border: 1px solid #ddd; border-radius: 8px; padding: 1rem 1.2rem; margin: 1rem 0; }
  .flag { color: #b00020; font-weight: 700; }
  .ok { color: #1b6e2d; font-weight: 700; }
  table { border-collapse: collapse; width: 100%; }
  th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid #eee; }
  tr.after td { background: #fdeaea; }
  a.chip { display: inline-block; margin: 2px 6px 2px 0; padding: 2px 8px; border: 1px solid #ccc; border-radius: 12px; text-decoration: none; color: #0b5; font-size: 0.9rem; }
  .note { color: #666; font-size: 0.85rem; }
  input[type=number] { padding: 4px; width: 9rem; }
</style>
</head>
<body>
<h1>Fraud review demo</h1>
<p class="sub">Random Forest trained on time steps 1-34, scoring transactions from steps 35-49 (Elliptic Bitcoin dataset).</p>

<div class="card">
  <form method="get">
    <label>Transaction (node) ID:</label>
    <input type="number" name="node" value="{{ node if node is not none else '' }}">
    <button type="submit">Score it</button>
  </form>
  <p>Highest-scored:
    {% for n in top_scored %}<a class="chip" href="/?node={{ n }}">{{ n }}</a>{% endfor %}
  </p>
  <p>Late-period fraud the model missed:
    {% for n in late_missed %}<a class="chip" href="/?node={{ n }}">{{ n }}</a>{% endfor %}
  </p>
</div>

{% if error %}
<div class="card"><b>{{ error }}</b></div>
{% endif %}

{% if result %}
<div class="card">
  <h2>Transaction {{ result.node }} (time step {{ result.step }})</h2>
  <p>Fraud score: <b>{{ "%.3f"|format(result.score) }}</b> &mdash;
    {% if result.flagged %}<span class="flag">FLAGGED</span>{% else %}<span class="ok">not flagged</span>{% endif %}
    (threshold {{ threshold }})</p>
  <p>Connections: {{ result.in_deg }} incoming, {{ result.out_deg }} outgoing payment flows.</p>
  <p class="note">Ground truth label (known only because this is a benchmark): <b>{{ "illicit" if result.truth else "licit" }}</b></p>
  <h3>Top 5 features behind this score</h3>
  <table>
    <tr><th>Feature</th><th>Type</th><th>Value</th><th>Effect</th></tr>
    {% for e in result.explanation %}
    <tr><td>{{ e.feature }}</td><td>{{ e.group }}</td><td>{{ "%.3f"|format(e.value) }}</td>
        <td>{{ "%+.3f"|format(e.shap) }} ({{ e.direction }})</td></tr>
    {% endfor %}
  </table>
  <p class="note">The dataset's features are anonymized, so they can't be given business names. SHAP shows what the model relies on, not what causes fraud.</p>
</div>
{% endif %}

<div class="card">
  <h2>Model health by time step</h2>
  <p class="note">Shaded rows are after the break at step 43, where the model stops catching fraud. Watching alert volume fall while fraud continues is a warning sign that needs no labels.</p>
  <table>
    <tr><th>Step</th><th>Illicit</th><th>Alerts</th><th>Caught</th><th>Recall</th></tr>
    {% for h in health %}
    <tr class="{{ 'after' if h.after_break else '' }}">
      <td>{{ h.step }}</td><td>{{ h.illicit }}</td><td>{{ h.alerts }}</td><td>{{ h.caught }}</td><td>{{ h.recall }}</td>
    </tr>
    {% endfor %}
  </table>
</div>

<p class="note">Educational demo on a public benchmark. Single model, single run, default settings; not a production system.</p>
</body>
</html>
"""

app = Flask(__name__)


@app.route("/")
def index():
    node_arg = request.args.get("node", "").strip()
    result, error, node = None, None, None
    if node_arg:
        try:
            node = int(node_arg)
        except ValueError:
            error = "Please enter a whole number."
        else:
            if node not in position:
                error = f"Node {node} is not in the test period (steps 35-49). Try one of the suggested IDs."
            else:
                i = position[node]
                result = {
                    "node": node,
                    "step": int(steps[i]),
                    "score": float(prob[i]),
                    "flagged": bool(prob[i] >= THRESHOLD),
                    "in_deg": int(in_deg[i]),
                    "out_deg": int(out_deg[i]),
                    "truth": int(y[i]),
                    "explanation": explain(i),
                }
    return render_template_string(
        PAGE, result=result, error=error, node=node, threshold=THRESHOLD,
        health=health, top_scored=top_scored, late_missed=late_missed,
    )


if __name__ == "__main__":
    app.run(debug=False)
