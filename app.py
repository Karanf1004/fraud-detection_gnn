import math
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
has_graph_data = ("edge_src" in d.files and "edge_dst" in d.files and "all_prob" in d.files)
edge_src = d["edge_src"] if has_graph_data else None
edge_dst = d["edge_dst"] if has_graph_data else None
all_prob = d["all_prob"] if has_graph_data else None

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


def render_gauge_svg(score, threshold=THRESHOLD):
    """Generates an accessible, responsive horizontal gauge SVG from 0 to 1 with threshold."""
    w, h = 600, 80
    pad_x = 45
    track_w = w - 2 * pad_x
    track_y = 28
    track_h = 16
    score_clamped = max(0.0, min(1.0, float(score)))
    is_flagged = score >= threshold
    fill_w = max(4.0, score_clamped * track_w)
    fill_color = "#dc2626" if is_flagged else "#16a34a"
    score_x = pad_x + score_clamped * track_w
    thresh_x = pad_x + threshold * track_w

    svg = [
        f'<svg class="gauge-svg" viewBox="0 0 {w} {h}" style="width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Fraud score gauge: {score:.3f}">'
        f'<rect x="{pad_x}" y="{track_y}" width="{track_w}" height="{track_h}" rx="{track_h/2}" class="svg-track"/>'
        f'<rect x="{pad_x}" y="{track_y}" width="{fill_w}" height="{track_h}" rx="{track_h/2}" fill="{fill_color}"/>'
        f'<line x1="{thresh_x}" y1="{track_y - 6}" x2="{thresh_x}" y2="{track_y + track_h + 6}" stroke="#dc2626" stroke-width="2.5" stroke-dasharray="4,2"/>'
        f'<text x="{thresh_x}" y="{track_y - 10}" text-anchor="middle" font-size="11" font-weight="700" class="svg-danger-text">Alert Threshold ({threshold:.1f})</text>'
        f'<circle cx="{score_x}" cy="{track_y + track_h/2}" r="8" fill="{fill_color}" stroke="#ffffff" stroke-width="2.5"/>'
    ]

    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        tx = pad_x + tick * track_w
        svg.append(f'<line x1="{tx}" y1="{track_y + track_h}" x2="{tx}" y2="{track_y + track_h + 5}" stroke="currentColor" stroke-width="1.2" class="svg-tick"/>')
        fw = "bold" if tick == threshold else "normal"
        svg.append(f'<text x="{tx}" y="{track_y + track_h + 18}" text-anchor="middle" font-size="11" font-weight="{fw}" class="svg-text">{tick:.2f}</text>')

    svg.append('</svg>')
    return "".join(svg)


def render_shap_svg(explanation):
    """Generates an inline horizontal bar chart SVG for top SHAP features."""
    w, h = 720, 250
    left_margin = 205
    right_margin = 175
    plot_w = w - left_margin - right_margin
    cx = left_margin + plot_w / 2
    half_w = plot_w / 2

    max_mag = max([abs(e["shap"]) for e in explanation] + [0.02]) * 1.15

    svg = [
        f'<svg class="shap-svg" viewBox="0 0 {w} {h}" style="width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="SHAP feature contributions">'
        f'<text x="{left_margin - 10}" y="20" text-anchor="end" font-size="11" font-weight="700" class="svg-text-muted">Feature & Value</text>'
        f'<text x="{cx - 65}" y="20" text-anchor="middle" font-size="11" font-weight="600" class="svg-blue-text">← Away from Fraud</text>'
        f'<text x="{cx + 65}" y="20" text-anchor="middle" font-size="11" font-weight="600" class="svg-danger-text">Toward Fraud →</text>'
        f'<text x="{cx + half_w + 12}" y="20" text-anchor="start" font-size="11" font-weight="700" class="svg-text-muted">SHAP Impact</text>'
        f'<line x1="{cx}" y1="30" x2="{cx}" y2="235" stroke="currentColor" stroke-width="1.5" class="svg-zero-line"/>'
    ]

    for idx, e in enumerate(explanation):
        y_center = 52 + idx * 37
        shap_val = e["shap"]
        bar_len = min(half_w, (abs(shap_val) / max_mag) * half_w)
        is_toward = shap_val > 0
        bar_color = "#dc2626" if is_toward else "#2563eb"
        direction_label = "toward fraud" if is_toward else "away from fraud"

        svg.append(f'<line x1="{left_margin}" y1="{y_center}" x2="{left_margin + plot_w}" y2="{y_center}" stroke="currentColor" stroke-width="1" stroke-dasharray="2,3" class="svg-guide-line"/>')

        group_badge = e["group"]
        svg.append(
            f'<text x="{left_margin - 10}" y="{y_center - 2}" text-anchor="end" font-size="12" font-weight="600" class="svg-text">'
            f'Feature {e["feature"]} '
            f'<tspan font-size="10" font-weight="normal" class="svg-tag">[{group_badge}]</tspan>'
            f'</text>'
        )
        svg.append(
            f'<text x="{left_margin - 10}" y="{y_center + 12}" text-anchor="end" font-size="10.5" class="svg-text-muted">'
            f'val: {e["value"]:.3f}'
            f'</text>'
        )

        bx = cx if is_toward else cx - bar_len
        svg.append(f'<rect x="{bx}" y="{y_center - 10}" width="{max(2.5, bar_len)}" height="19" rx="3" fill="{bar_color}"><title>{direction_label}: {shap_val:+.4f}</title></rect>')

        impact_class = "svg-danger-text" if is_toward else "svg-blue-text"
        svg.append(
            f'<text x="{cx + half_w + 12}" y="{y_center + 4}" text-anchor="start" font-size="11.5" font-weight="600" class="{impact_class}">'
            f'{shap_val:+.3f} <tspan font-size="10" font-weight="normal" class="svg-text-muted">({direction_label})</tspan>'
            f'</text>'
        )

    svg.append('</svg>')
    return "".join(svg)


def render_health_svg(health_data, break_step=BREAK_STEP):
    """Generates an inline SVG bar chart comparing illicit vs caught by time step with shaded break zone."""
    w, h = 760, 290
    pad_left = 50
    pad_right = 20
    pad_top = 45
    pad_bottom = 50
    plot_w = w - pad_left - pad_right
    plot_h = h - pad_top - pad_bottom

    max_y = 250
    n_steps = len(health_data)
    step_w = plot_w / n_steps

    svg = [
        f'<svg class="health-svg" viewBox="0 0 {w} {h}" style="width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Model health by time step">'
    ]

    for y_val in [0, 50, 100, 150, 200, 250]:
        y_pos = pad_top + plot_h - (y_val / max_y) * plot_h
        svg.append(f'<line x1="{pad_left}" y1="{y_pos}" x2="{pad_left + plot_w}" y2="{y_pos}" stroke="currentColor" stroke-width="1" class="svg-grid"/>')
        svg.append(f'<text x="{pad_left - 8}" y="{y_pos + 4}" text-anchor="end" font-size="10" class="svg-text-muted">{y_val}</text>')

    break_idx = None
    for i, row in enumerate(health_data):
        if row["step"] >= break_step:
            break_idx = i
            break

    if break_idx is not None:
        break_x = pad_left + break_idx * step_w
        break_w = pad_left + plot_w - break_x
        svg.append(f'<rect x="{break_x}" y="{pad_top}" width="{break_w}" height="{plot_h}" class="svg-break-zone"/>')
        svg.append(f'<line x1="{break_x}" y1="{pad_top}" x2="{break_x}" y2="{pad_top + plot_h}" stroke="#dc2626" stroke-width="2" stroke-dasharray="4,3"/>')
        svg.append(f'<rect x="{break_x + 6}" y="{pad_top + 6}" width="282" height="22" rx="4" class="svg-break-badge-bg"/>')
        svg.append(f'<text x="{break_x + 14}" y="{pad_top + 21}" font-size="11" font-weight="700" class="svg-danger-text">⚠️ Step 43+: Model almost stops catching fraud</text>')

    bar_width = 13
    for i, row in enumerate(health_data):
        cx = pad_left + (i + 0.5) * step_w
        step = row["step"]
        illicit = row["illicit"]
        caught = row["caught"]

        h_illicit = (illicit / max_y) * plot_h
        y_illicit = pad_top + plot_h - h_illicit

        svg.append(f'<rect x="{cx - bar_width - 1}" y="{y_illicit}" width="{bar_width}" height="{h_illicit}" rx="2" fill="#64748b"><title>Step {step}: {illicit} illicit</title></rect>')
        h_caught = (caught / max_y) * plot_h
        caught_fill = "#10b981" if step < break_step else "#dc2626"
        if caught > 0:
            bar_h_caught = max(2.0, h_caught)
            y_caught = pad_top + plot_h - bar_h_caught
            svg.append(f'<rect x="{cx + 1}" y="{y_caught}" width="{bar_width}" height="{bar_h_caught}" rx="2" fill="{caught_fill}"><title>Step {step}: {caught} caught (Recall: {row["recall"]})</title></rect>')
        else:
            svg.append(f'<text x="{cx + 1 + bar_width / 2}" y="{pad_top + plot_h - 4}" text-anchor="middle" font-size="9" font-weight="700" fill="{caught_fill}"><title>Step {step}: 0 caught (Recall: {row["recall"]})</title>0</text>')

        is_break = step >= break_step
        label_class = "svg-break-step" if is_break else "svg-text"
        svg.append(f'<text x="{cx}" y="{pad_top + plot_h + 18}" text-anchor="middle" font-size="11" class="{label_class}">{step}</text>')

    svg.append(f'<text x="{pad_left + plot_w/2}" y="{pad_top + plot_h + 38}" text-anchor="middle" font-size="11" font-weight="600" class="svg-text-muted">Elliptic Time Step (Steps 35–49)</text>')

    # Legend
    svg.append(f'<rect x="{pad_left}" y="14" width="12" height="12" rx="2" fill="#64748b"/>')
    svg.append(f'<text x="{pad_left + 16}" y="24" font-size="11" class="svg-text">Total Illicit</text>')

    svg.append(f'<rect x="{pad_left + 105}" y="14" width="12" height="12" rx="2" fill="#10b981"/>')
    svg.append(f'<text x="{pad_left + 121}" y="24" font-size="11" class="svg-text">Caught Fraud</text>')

    svg.append(f'<rect x="{pad_left + 225}" y="14" width="16" height="12" rx="2" class="svg-legend-break"/>')
    svg.append(f'<text x="{pad_left + 247}" y="24" font-size="11" class="svg-text">Drift Zone (&ge; Step 43)</text>')

    svg.append('</svg>')
    return "".join(svg)


def get_neighbors(node, limit=12):
    """Return up to `limit` direct neighbors sorted by model fraud score, plus total count."""
    if not has_graph_data:
        return None, 0
    in_nodes = edge_src[edge_dst == node]
    out_nodes = edge_dst[edge_src == node]
    nbr_map = {}
    for u in in_nodes:
        uid = int(u)
        if uid == node:
            continue
        entry = nbr_map.setdefault(uid, {"id": uid, "in": False, "out": False, "score": float(all_prob[uid])})
        entry["in"] = True
    for v in out_nodes:
        vid = int(v)
        if vid == node:
            continue
        entry = nbr_map.setdefault(vid, {"id": vid, "in": False, "out": False, "score": float(all_prob[vid])})
        entry["out"] = True
    neighbors = sorted(nbr_map.values(), key=lambda item: (-item["score"], item["id"]))
    return neighbors[:limit], len(neighbors)


def score_color(score, threshold=THRESHOLD):
    """Return high-contrast fill color for a model fraud score in [0, 1]."""
    if score >= threshold:
        return "#dc2626"
    if score >= 0.25:
        return "#b45309"
    return "#15803d"


def render_neighborhood_svg(node, score, neighbors, total_neighbors):
    """Generates an inline SVG showing the transaction, up to 12 neighbors, and flow arrows."""
    if neighbors is None:
        return (
            '<div class="neighbor-empty">'
            'Neighborhood graph data is not in <code>models/demo_data.npz</code> yet. '
            'Re-run <code>build_demo.py</code> to generate the edge list and node scores.'
            '</div>'
        )
    if not neighbors:
        return (
            f'<div class="neighbor-empty">'
            f'Transaction {node} has no incoming or outgoing neighbors in the graph.'
            f'</div>'
        )

    w, h = 680, 345
    cx, cy = 340.0, 185.0
    rx, ry = 175.0, 110.0
    r_center = 32.0
    r_nbr = 20.0
    k = len(neighbors)

    svg = [
        f'<svg class="neighbor-svg" viewBox="0 0 {w} {h}" style="width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Direct payment neighborhood of transaction {node}">',
        '<defs>',
        '<marker id="nbr-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">',
        '<path d="M 0 1 L 9 5 L 0 9 z" class="svg-arrow-head"/>',
        '</marker>',
        '</defs>',
        # Legend row
        '<circle cx="24" cy="18" r="6" fill="#15803d"/>',
        '<text x="35" y="22" font-size="11" class="svg-text">Low (&lt; 0.25)</text>',
        '<circle cx="132" cy="18" r="6" fill="#b45309"/>',
        '<text x="143" y="22" font-size="11" class="svg-text">Moderate (0.25–0.49)</text>',
        '<circle cx="282" cy="18" r="6" fill="#dc2626"/>',
        '<text x="293" y="22" font-size="11" class="svg-text">Flagged (&ge; 0.50)</text>',
        '<line x1="418" y1="18" x2="446" y2="18" stroke-width="1.8" class="svg-arrow-line" marker-end="url(#nbr-arrow)"/>',
        '<text x="454" y="22" font-size="11" class="svg-text">Payment flow</text>',
    ]

    if total_neighbors > k:
        svg.append(
            f'<text x="{w - 14}" y="22" text-anchor="end" font-size="10.5" class="svg-text-muted">'
            f'Showing {k} of {total_neighbors} neighbors</text>'
        )

    positions = []
    for idx, nbr in enumerate(neighbors):
        if k == 1:
            angle = math.pi if (nbr["in"] and not nbr["out"]) else 0.0
        else:
            angle = -math.pi / 2 + (2.0 * math.pi * idx) / k
        nx = cx + rx * math.cos(angle)
        ny = cy + ry * math.sin(angle)
        positions.append((nbr, nx, ny))

    # Draw directional arrows first so circles sit cleanly on top
    for nbr, nx, ny in positions:
        dx = nx - cx
        dy = ny - cy
        dist = math.hypot(dx, dy) or 1.0
        ux, uy = dx / dist, dy / dist
        both = nbr["in"] and nbr["out"]
        px, py = (-uy * 5.0, ux * 5.0) if both else (0.0, 0.0)

        if nbr["in"]:
            x1 = nx - ux * (r_nbr + 3.0) - px
            y1 = ny - uy * (r_nbr + 3.0) - py
            x2 = cx + ux * (r_center + 6.0) - px
            y2 = cy + uy * (r_center + 6.0) - py
            svg.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke-width="1.8" class="svg-arrow-line" marker-end="url(#nbr-arrow)">'
                f'<title>Incoming payment: Tx {nbr["id"]} → Tx {node}</title></line>'
            )

        if nbr["out"]:
            x1 = cx + ux * (r_center + 3.0) + px
            y1 = cy + uy * (r_center + 3.0) + py
            x2 = nx - ux * (r_nbr + 6.0) + px
            y2 = ny - uy * (r_nbr + 6.0) + py
            svg.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke-width="1.8" class="svg-arrow-line" marker-end="url(#nbr-arrow)">'
                f'<title>Outgoing payment: Tx {node} → Tx {nbr["id"]}</title></line>'
            )

    # Center node
    center_fill = score_color(score)
    svg.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_center + 4.5:.1f}" fill="none" stroke="{center_fill}" stroke-width="2" stroke-dasharray="4,2"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_center:.1f}" fill="{center_fill}" class="svg-node-border" stroke-width="2.5">'
        f'<title>Selected Tx {node} — Model score: {score:.3f}</title></circle>'
        f'<text x="{cx:.1f}" y="{cy - 4:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">Tx {node}</text>'
        f'<text x="{cx:.1f}" y="{cy + 12:.1f}" text-anchor="middle" font-size="12" font-weight="800" fill="#ffffff">{score:.2f}</text>'
    )

    # Neighbor nodes + labels
    for nbr, nx, ny in positions:
        dx = nx - cx
        dy = ny - cy
        dist = math.hypot(dx, dy) or 1.0
        ux, uy = dx / dist, dy / dist
        nbr_fill = score_color(nbr["score"])
        flow_txt = "incoming & outgoing" if (nbr["in"] and nbr["out"]) else ("incoming" if nbr["in"] else "outgoing")

        svg.append(
            f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{r_nbr:.1f}" fill="{nbr_fill}" class="svg-node-border" stroke-width="2">'
            f'<title>Neighbor Tx {nbr["id"]} ({flow_txt}) — Model score: {nbr["score"]:.3f}</title></circle>'
            f'<text x="{nx:.1f}" y="{ny + 4:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">{nbr["score"]:.2f}</text>'
        )

        if abs(ux) >= 0.35:
            lx = nx + (r_nbr + 8.0) * (1.0 if ux > 0 else -1.0)
            ly = ny + 4.0
            anchor = "start" if ux > 0 else "end"
        else:
            lx = nx
            ly = (ny - r_nbr - 8.0) if uy < 0 else (ny + r_nbr + 16.0)
            anchor = "middle"

        svg.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="11" font-weight="600" class="svg-text-muted">#{nbr["id"]}</text>'
        )

    svg.append('</svg>')
    return "".join(svg)


PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Fraud Review Demo &mdash; Elliptic Benchmark</title>
<style>
  :root {
    --bg-page: #f8fafc;
    --bg-card: #ffffff;
    --bg-card-subtle: #f8fafc;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --text-main: #0f172a;
    --text-muted: #64748b;
    --text-faint: #94a3b8;
    --primary: #2563eb;
    --primary-hover: #1d4ed8;
    --primary-light: #eff6ff;
    --flag-bg: #fef2f2;
    --flag-text: #b91c1c;
    --flag-border: #fecaca;
    --ok-bg: #f0fdf4;
    --ok-text: #15803d;
    --ok-border: #bbf7d0;
    --chip-flag-bg: #eff6ff;
    --chip-flag-text: #1d4ed8;
    --chip-flag-border: #bfdbfe;
    --chip-missed-bg: #fffbeb;
    --chip-missed-text: #b45309;
    --chip-missed-border: #fde68a;
    --shadow-card: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.03);
    --shadow-sm: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
    --track-bg: #e2e8f0;
    --grid-line: #e2e8f0;
    --guide-line: #f1f5f9;
    --break-zone: rgba(239, 68, 68, 0.08);
    --break-badge: rgba(239, 68, 68, 0.12);
    --table-break-bg: #fef2f2;
    --danger-text: #dc2626;
    --success-text: #16a34a;
    --blue-text: #2563eb;
  }

  @media (prefers-color-scheme: dark) {
    :root {
      --bg-page: #0b0f19;
      --bg-card: #111827;
      --bg-card-subtle: #1a2234;
      --border: #374151;
      --border-strong: #4b5563;
      --text-main: #f9fafb;
      --text-muted: #cbd5e1;
      --text-faint: #b8c4d4;
      --primary: #3b82f6;
      --primary-hover: #60a5fa;
      --primary-light: #1e293b;
      --flag-bg: #450a0a;
      --flag-text: #fca5a5;
      --flag-border: #7f1d1d;
      --ok-bg: #052e16;
      --ok-text: #86efac;
      --ok-border: #14532d;
      --chip-flag-bg: #1e293b;
      --chip-flag-text: #93c5fd;
      --chip-flag-border: #3b82f6;
      --chip-missed-bg: #451a03;
      --chip-missed-text: #fcd34d;
      --chip-missed-border: #b45309;
      --shadow-card: 0 4px 6px -1px rgba(0, 0, 0, 0.4), 0 2px 4px -2px rgba(0, 0, 0, 0.3);
      --shadow-sm: 0 1px 3px 0 rgba(0, 0, 0, 0.4);
      --track-bg: #374151;
      --grid-line: #374151;
      --guide-line: #1f2937;
      --break-zone: rgba(239, 68, 68, 0.18);
      --break-badge: rgba(239, 68, 68, 0.25);
      --table-break-bg: rgba(239, 68, 68, 0.15);
      --danger-text: #f87171;
      --success-text: #4ade80;
      --blue-text: #60a5fa;
    }
  }

  * { box-sizing: border-box; }
  body {
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen, Ubuntu, Cantarell, "Helvetica Neue", sans-serif;
    background-color: var(--bg-page);
    color: var(--text-main);
    max-width: 900px;
    margin: 0 auto;
    padding: 2rem 1.25rem 3rem 1.25rem;
    line-height: 1.5;
  }

  /* Typography */
  h1 { font-size: 1.85rem; font-weight: 800; margin: 0 0 0.4rem 0; letter-spacing: -0.02em; }
  h2 { font-size: 1.35rem; font-weight: 700; margin: 0 0 0.8rem 0; letter-spacing: -0.01em; }
  h3 { font-size: 1.05rem; font-weight: 600; margin: 1.2rem 0 0.5rem 0; }
  p { margin: 0 0 0.8rem 0; }
  .lead { font-size: 1.05rem; color: var(--text-muted); margin-bottom: 1.25rem; }

  /* Cards */
  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    box-shadow: var(--shadow-card);
  }

  /* Info / Explainer Box */
  .info-box {
    background: var(--bg-card-subtle);
    border: 1px solid var(--border);
    border-left: 4px solid var(--primary);
    border-radius: 8px;
    padding: 1rem 1.25rem;
    margin: 1.25rem 0;
  }
  .info-box-title {
    font-weight: 700;
    font-size: 0.95rem;
    margin-bottom: 0.4rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
    color: var(--text-main);
  }
  .info-box p { font-size: 0.9rem; color: var(--text-muted); margin-bottom: 0.4rem; }
  .info-box p:last-child { margin-bottom: 0; }

  /* Form & Lookup */
  .lookup-form {
    display: flex;
    gap: 0.75rem;
    align-items: center;
    flex-wrap: wrap;
    margin-bottom: 1.25rem;
  }
  .lookup-form label {
    font-weight: 600;
    font-size: 0.95rem;
    color: var(--text-main);
  }
  .input-group {
    display: flex;
    gap: 0.5rem;
    flex-grow: 1;
    max-width: 420px;
  }
  input[type="number"] {
    flex-grow: 1;
    padding: 0.55rem 0.85rem;
    font-size: 0.95rem;
    background: var(--bg-card);
    color: var(--text-main);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    outline: none;
    transition: border-color 0.15s ease;
  }
  input[type="number"]:focus {
    border-color: var(--primary);
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15);
  }
  button[type="submit"] {
    background: var(--primary);
    color: #ffffff;
    font-weight: 600;
    font-size: 0.95rem;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1.2rem;
    cursor: pointer;
    transition: background 0.15s ease;
    white-space: nowrap;
  }
  button[type="submit"]:hover { background: var(--primary-hover); }

  /* Chips */
  .chips-section {
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
    border-top: 1px solid var(--border);
    padding-top: 1rem;
  }
  .chip-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.88rem;
  }
  .chip-label {
    font-weight: 600;
    color: var(--text-muted);
    min-width: 170px;
  }
  .chips-container {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
  }
  a.chip {
    display: inline-flex;
    align-items: center;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    text-decoration: none;
    font-size: 0.85rem;
    font-weight: 600;
    transition: transform 0.1s ease, box-shadow 0.1s ease;
  }
  a.chip:hover { transform: translateY(-1px); box-shadow: var(--shadow-sm); }
  a.chip-flag {
    background: var(--chip-flag-bg);
    color: var(--chip-flag-text);
    border: 1px solid var(--chip-flag-border);
  }
  a.chip-missed {
    background: var(--chip-missed-bg);
    color: var(--chip-missed-text);
    border: 1px solid var(--chip-missed-border);
  }
  a.chip.active {
    outline: 2px solid var(--primary);
    outline-offset: 1px;
    font-weight: 800;
  }

  /* Badges & Status */
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.35rem 0.85rem;
    border-radius: 6px;
    font-size: 0.88rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    text-transform: uppercase;
  }
  .badge-flagged {
    background: var(--flag-bg);
    color: var(--flag-text);
    border: 1px solid var(--flag-border);
  }
  .badge-ok {
    background: var(--ok-bg);
    color: var(--ok-text);
    border: 1px solid var(--ok-border);
  }

  /* Result Header Hero */
  .result-hero {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 1rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 1.25rem;
    margin-bottom: 1.25rem;
  }
  .result-title-group h2 { margin-bottom: 0.25rem; }
  .result-score-block {
    text-align: right;
  }
  .score-value {
    font-size: 2.25rem;
    font-weight: 800;
    line-height: 1.1;
    margin-bottom: 0.35rem;
  }
  .score-flagged { color: var(--danger-text); }
  .score-ok { color: var(--success-text); }

  /* Metadata Grid */
  .meta-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 1rem;
    margin: 1.25rem 0;
  }
  .meta-card {
    background: var(--bg-card-subtle);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.75rem 1rem;
  }
  .meta-card-label {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted);
    margin-bottom: 0.25rem;
  }
  .meta-card-val {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-main);
  }
  .truth-illicit { color: var(--danger-text); font-weight: 800; }
  .truth-licit { color: var(--success-text); font-weight: 800; }
  .text-danger { color: var(--danger-text); }
  .text-success { color: var(--success-text); }
  .text-blue { color: var(--blue-text); }

  /* Tables */
  .table-wrapper {
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
    margin: 1rem 0;
  }
  table {
    border-collapse: collapse;
    width: 100%;
    font-size: 0.88rem;
  }
  th, td {
    text-align: left;
    padding: 8px 12px;
    border-bottom: 1px solid var(--border);
  }
  th {
    background: var(--bg-card-subtle);
    color: var(--text-muted);
    font-weight: 600;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  tr:last-child td { border-bottom: none; }
  tr.after td {
    background: var(--table-break-bg);
  }

  /* Collapsible */
  details.health-details {
    margin-top: 1rem;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--bg-card-subtle);
  }
  summary.health-summary {
    padding: 0.75rem 1rem;
    font-weight: 600;
    font-size: 0.9rem;
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    align-items: center;
    user-select: none;
    color: var(--text-main);
  }
  summary.health-summary:hover {
    color: var(--primary);
  }
  .details-content {
    padding: 0.5rem 1rem 1rem 1rem;
    background: var(--bg-card);
    border-top: 1px solid var(--border);
  }

  /* Notes */
  .note {
    color: var(--text-muted);
    font-size: 0.82rem;
    line-height: 1.45;
    margin: 0.75rem 0 0 0;
  }
  .honesty-callout {
    display: flex;
    align-items: flex-start;
    gap: 0.5rem;
    background: var(--bg-card-subtle);
    border-left: 3px solid var(--border-strong);
    padding: 0.6rem 0.85rem;
    border-radius: 4px;
    margin-top: 0.85rem;
  }

  /* Alerts */
  .alert-error {
    background: var(--flag-bg);
    border: 1px solid var(--flag-border);
    color: var(--flag-text);
    padding: 1rem 1.25rem;
    border-radius: 10px;
    margin-bottom: 1.5rem;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }
  .empty-state {
    text-align: center;
    padding: 2.5rem 1rem;
    color: var(--text-muted);
  }
  .empty-state-icon {
    font-size: 2.2rem;
    margin-bottom: 0.5rem;
  }

  /* SVG Styling */
  svg { display: block; overflow: visible; }
  .svg-track { fill: var(--track-bg); }
  .svg-grid { stroke: var(--grid-line); }
  .svg-guide-line { stroke: var(--guide-line); }
  .svg-text { fill: var(--text-main); }
  .svg-text-muted { fill: var(--text-muted); }
  .svg-tag { fill: var(--text-faint); }
  .svg-tick { stroke: var(--border-strong); }
  .svg-zero-line { stroke: var(--border-strong); }
  .svg-break-zone { fill: var(--break-zone); }
  .svg-break-badge-bg { fill: var(--break-badge); }
  .svg-break-step { fill: var(--danger-text); font-weight: 700; }
  .svg-danger-text { fill: var(--danger-text); }
  .svg-blue-text { fill: var(--blue-text); }
  .svg-legend-break { fill: var(--break-zone); stroke: #dc2626; stroke-dasharray: 3,2; }
  .svg-arrow-line { stroke: var(--border-strong); }
  .svg-arrow-head { fill: var(--border-strong); }
  .svg-node-border { stroke: var(--bg-card); }
  .neighbor-empty {
    background: var(--bg-card-subtle);
    border: 1px dashed var(--border-strong);
    border-radius: 8px;
    padding: 1rem 1.25rem;
    color: var(--text-muted);
    font-size: 0.9rem;
    text-align: center;
  }

  /* Footer */
  footer {
    text-align: center;
    padding-top: 1.5rem;
    border-top: 1px solid var(--border);
    margin-top: 2rem;
  }

  @media (max-width: 640px) {
    body { padding: 1.25rem 0.75rem; }
    .card { padding: 1rem; }
    .result-hero { flex-direction: column; align-items: flex-start; }
    .result-score-block { text-align: left; }
    .chip-label { min-width: 100%; }
    .input-group { max-width: 100%; }
  }
</style>
</head>
<body>

<header>
  <h1>Fraud Review Demo</h1>
  <p class="lead">Random Forest trained on time steps 1-34, scoring transactions from steps 35-49 (Elliptic Bitcoin dataset).</p>

  <div class="info-box">
    <div class="info-box-title">
      <span>ℹ️</span> What am I looking at?
    </div>
    <p>This demo simulates an AML fraud analyst's investigation console evaluating Bitcoin transactions on a temporal benchmark.</p>
    <p>The model evaluates 165 anonymized graph features (93 local transaction features + 72 neighbor-aggregated features from connected payment flows). The model was trained strictly on historical steps 1&ndash;34, then evaluated on test steps 35&ndash;49 to observe how static machine learning performs over time.</p>
  </div>
</header>

<main>
  <!-- Lookup Card -->
  <div class="card">
    <h2>Transaction Lookup</h2>
    <form class="lookup-form" method="get">
      <label for="node-input">Transaction (node) ID:</label>
      <div class="input-group">
        <input type="number" id="node-input" name="node" placeholder="e.g. 137542" value="{{ node if node is not none else '' }}">
        <button type="submit">Score Transaction</button>
      </div>
    </form>

    <div class="chips-section">
      <div class="chip-row">
        <span class="chip-label">Highest-scored flags:</span>
        <div class="chips-container">
          {% for n in top_scored %}
          <a class="chip chip-flag {{ 'active' if node == n else '' }}" href="/?node={{ n }}">{{ n }}</a>
          {% endfor %}
        </div>
      </div>
      <div class="chip-row">
        <span class="chip-label">Late-period missed fraud:</span>
        <div class="chips-container">
          {% for n in late_missed %}
          <a class="chip chip-missed {{ 'active' if node == n else '' }}" href="/?node={{ n }}">{{ n }}</a>
          {% endfor %}
        </div>
      </div>
    </div>
  </div>

  <!-- Error Alert -->
  {% if error %}
  <div class="alert-error" role="alert">
    <span>⚠️</span>
    <span>{{ error }}</span>
  </div>
  {% endif %}

  <!-- Result Card -->
  {% if result %}
  <div class="card">
    <div class="result-hero">
      <div class="result-title-group">
        <h2>Transaction {{ result.node }}</h2>
        <p class="note" style="margin: 0;">Evaluation period &bull; Time Step {{ result.step }} (Test window: steps 35&ndash;49)</p>
      </div>
      <div class="result-score-block">
        <div class="score-value {{ 'score-flagged' if result.flagged else 'score-ok' }}">
          {{ "%.3f"|format(result.score) }}
        </div>
        <div>
          {% if result.flagged %}
          <span class="badge badge-flagged">⚠️ FLAGGED (HIGH RISK)</span>
          {% else %}
          <span class="badge badge-ok">✓ NOT FLAGGED (LOW RISK)</span>
          {% endif %}
        </div>
      </div>
    </div>

    <!-- Horizontal Gauge SVG -->
    <div style="margin: 1.5rem 0 1rem 0;">
      <h3 style="margin-top: 0; margin-bottom: 0.25rem;">Fraud Risk Gauge</h3>
      <p class="note" style="margin-top: 0;">Threshold is set at {{ threshold }} (scores &ge; {{ threshold }} trigger an alert):</p>
      {{ result.gauge_svg|safe }}
    </div>

    <!-- Metadata Grid -->
    <div class="meta-grid">
      <div class="meta-card">
        <div class="meta-card-label">Time Step</div>
        <div class="meta-card-val">Step {{ result.step }}</div>
      </div>
      <div class="meta-card">
        <div class="meta-card-label">Payment Connections</div>
        <div class="meta-card-val">{{ result.in_deg }} in &bull; {{ result.out_deg }} out</div>
      </div>
      <div class="meta-card">
        <div class="meta-card-label">Ground Truth Label</div>
        <div class="meta-card-val">
          {% if result.truth == 1 %}
          <span class="truth-illicit">ILLICIT (FRAUD)</span>
          {% else %}
          <span class="truth-licit">LICIT (LEGITIMATE)</span>
          {% endif %}
        </div>
      </div>
    </div>

    <div class="honesty-callout">
      <span>📌</span>
      <p class="note" style="margin: 0;">Ground truth label (known only because this is a benchmark): <b>{{ "illicit" if result.truth else "licit" }}</b>.</p>
    </div>

    <!-- Neighborhood Graph Section -->
    <div style="margin-top: 1.75rem; border-top: 1px solid var(--border); padding-top: 1.25rem;">
      <h3 style="margin-top: 0; margin-bottom: 0.35rem;">Direct Payment Neighborhood</h3>
      {{ result.neighbor_svg|safe }}
      <p class="note">One-hop payment neighbors around transaction {{ result.node }}, showing incoming/outgoing flow direction and model fraud scores (ground truth is omitted because neighbor labels may be unknown).</p>
    </div>

    <!-- SHAP Section -->
    <div style="margin-top: 1.75rem; border-top: 1px solid var(--border); padding-top: 1.25rem;">
      <h3 style="margin-top: 0;">Top 5 features behind this score (SHAP Analysis)</h3>
      <p class="note" style="margin-top: 0;">Red bars represent features pushing the prediction toward fraud; blue bars push away from fraud.</p>

      {{ result.shap_svg|safe }}

      <div class="table-wrapper">
        <table>
          <thead>
            <tr>
              <th>Feature</th>
              <th>Category</th>
              <th>Value</th>
              <th>SHAP Contribution</th>
              <th>Direction</th>
            </tr>
          </thead>
          <tbody>
            {% for e in result.explanation %}
            <tr>
              <td><b>Feature {{ e.feature }}</b></td>
              <td><span class="badge" style="background: var(--bg-card-subtle); color: var(--text-muted); border: 1px solid var(--border); font-size: 0.75rem; padding: 2px 6px;">{{ e.group }}</span></td>
              <td>{{ "%.3f"|format(e.value) }}</td>
              <td class="{{ 'text-danger' if e.shap > 0 else 'text-blue' }}" style="font-weight: 700;">{{ "%+.3f"|format(e.shap) }}</td>
              <td>{{ e.direction }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>

      <div class="honesty-callout">
        <span>ℹ️</span>
        <p class="note" style="margin: 0;">The dataset's features are anonymized, so they can't be given business names. SHAP shows what the model relies on, not what causes fraud.</p>
      </div>
    </div>
  </div>
  {% elif not error %}
  <!-- Empty State when first landing -->
  <div class="card empty-state">
    <div class="empty-state-icon">🔍</div>
    <h3>No Transaction Selected</h3>
    <p>Select a transaction chip above (such as <b>137542</b> or <b>201238</b>) or enter an ID to review fraud scoring and model explanations.</p>
  </div>
  {% endif %}

  <!-- Model Health Card -->
  <div class="card">
    <h2>Model Health by Time Step</h2>
    <p class="note">Shaded rows and region are after the break at step 43, where the model almost stops catching fraud. Watching alert volume fall while fraud continues is a warning sign that needs no labels.</p>

    <!-- Health Chart SVG -->
    <div style="margin: 1.25rem 0;">
      {{ health_svg|safe }}
    </div>

    <!-- Collapsible Table -->
    <details class="health-details">
      <summary class="health-summary">
        <span>View Full Health Metrics Table (Steps 35&ndash;49)</span>
        <span style="font-size: 0.85rem; color: var(--text-muted);">Toggle ▾</span>
      </summary>
      <div class="details-content">
        <div class="table-wrapper" style="margin: 0.5rem 0 0 0;">
          <table>
            <thead>
              <tr>
                <th>Step</th>
                <th>Illicit</th>
                <th>Alerts</th>
                <th>Caught</th>
                <th>Recall</th>
                <th>Period Status</th>
              </tr>
            </thead>
            <tbody>
              {% for h in health %}
              <tr class="{{ 'after' if h.after_break else '' }}">
                <td><b>Step {{ h.step }}</b></td>
                <td>{{ h.illicit }}</td>
                <td>{{ h.alerts }}</td>
                <td>{{ h.caught }}</td>
                <td><b>{{ h.recall }}</b></td>
                <td>
                  {% if h.after_break %}
                  <span class="text-danger" style="font-size: 0.8rem; font-weight: 700;">⚠️ Concept Drift (Recall Collapse)</span>
                  {% else %}
                  <span class="text-success" style="font-size: 0.8rem; font-weight: 600;">Normal Detection</span>
                  {% endif %}
                </td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </div>
    </details>
  </div>
</main>

<footer>
  <p class="note">Educational demo on a public benchmark. Single model, single run, default settings; not a production system.</p>
</footer>

</body>
</html>
"""

app = Flask(__name__)


@app.route("/")
def index():
    node_raw = request.args.get("node")
    result, error, node = None, None, None

    if node_raw is not None:
        node_str = node_raw.strip()
        if not node_str:
            error = "Please enter a transaction ID to look up."
        else:
            try:
                node = int(node_str)
            except ValueError:
                error = "Please enter a valid whole number for the transaction ID."
            else:
                if node not in position:
                    error = f"Node {node} is not in the test period (steps 35-49). Try one of the suggested IDs."
                else:
                    i = position[node]
                    score = float(prob[i])
                    explanation = explain(i)
                    neighbors, total_neighbors = get_neighbors(node)
                    result = {
                        "node": node,
                        "step": int(steps[i]),
                        "score": score,
                        "flagged": bool(score >= THRESHOLD),
                        "in_deg": int(in_deg[i]),
                        "out_deg": int(out_deg[i]),
                        "truth": int(y[i]),
                        "explanation": explanation,
                        "gauge_svg": render_gauge_svg(score, THRESHOLD),
                        "neighbor_svg": render_neighborhood_svg(node, score, neighbors, total_neighbors),
                        "shap_svg": render_shap_svg(explanation),
                    }

    health_svg = render_health_svg(health, BREAK_STEP)

    return render_template_string(
        PAGE, result=result, error=error, node=node, threshold=THRESHOLD,
        health=health, top_scored=top_scored, late_missed=late_missed,
        health_svg=health_svg,
    )


if __name__ == "__main__":
    app.run(debug=False)
