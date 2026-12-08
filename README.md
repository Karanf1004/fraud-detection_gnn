# Financial Fraud Detection on a Bitcoin Transaction Graph (GNN vs. Tree Models)

Do graph neural networks help detect illicit transactions, and do any of these models keep working when fraud patterns change? This project compares five models on the Elliptic Bitcoin dataset with a time-based split and analyzes where and why they fail.

## Dataset and setup
- Elliptic Bitcoin dataset (via PyTorch Geometric): 203,769 transactions (nodes), 234,355 directed payment flows (edges), 165 anonymized features per node, 49 time steps.
- Only 46,564 nodes are labeled (illicit or licit); the rest are unlabeled but still take part in message passing.
- Split by time, not at random: train on steps 1-34, test on steps 35-49 (1,083 illicit out of 16,670 labeled test nodes, about 6.5%).
- Class imbalance handled with class weights; evaluation uses illicit-class precision, recall, F1 and PR-AUC, not accuracy (predicting "licit" for everything scores about 93.5% accuracy while catching zero fraud).

## Models
Logistic Regression and Random Forest (features only, ignore the graph) versus GCN, GraphSAGE and GAT (use the graph through message passing). All use default hyperparameters, one seed, no tuning.

## Results (illicit class, PR-AUC)

| Model | All test (35-49) | Early (35-42) | Late (43-49) |
|---|---|---|---|
| Logistic Regression | 0.291 | 0.425 | 0.051 |
| Random Forest | **0.795** | **0.917** | 0.050 |
| GCN | 0.606 | 0.750 | 0.034 |
| GraphSAGE | 0.713 | 0.825 | 0.056 |
| GAT | 0.392 | 0.496 | 0.042 |

Full precision/recall/F1 table: results/comparison.csv

## Key findings
1. **A strong tabular baseline is hard to beat.** The Random Forest outperformed all three GNNs. GraphSAGE was the best graph model, ahead of GCN and GAT.
2. **Local features carry most of the signal.** A Random Forest on the 93 local features alone reached PR-AUC 0.788 versus 0.795 with all 165, while the 72 neighbor-aggregated features alone reached 0.631.
3. **Every model collapses after time step 43.** Illicit recall falls from about 0.86 (steps 35-42) to about 0.02 (steps 43-49) for the Random Forest, even though 169 illicit transactions exist in the late period. This is concept drift: the pattern of fraud changed. I did not investigate the underlying cause.
4. **Recent labels plus a review queue restore usefulness.** Training on steps 43-46 only and ranking steps 47-49, the Random Forest's top 50 transactions were 60% illicit (random: 6.4%), and its top 200 contained 79% of the illicit nodes. The fixed 0.5 threshold flagged nothing because the scores never reached 0.5, even though the ranking was informative. A top-k review queue works where a fixed threshold fails.
5. **GraphSAGE did not beat the Random Forest even with recent labels** (PR-AUC 0.271 vs 0.517), likely because it overfit 55 illicit training examples. This explanation is a hypothesis, not tested.
6. **Explainability (SHAP):** the early-period Random Forest relied only on local features (all top-10 were local), while the late-period model ranked two neighbor-aggregated features first. Features are anonymized, so they cannot be given business meaning.

## Rigorous evaluation

Hyperparameters and F1-maximizing thresholds were chosen on validation steps 25-34 after training on steps 1-24, then retrained on steps 1-34 and evaluated on steps 35-49 across 5 seeds (`results/multiseed.csv`). Logistic Regression (`solver='lbfgs'`) has no randomness, so its standard deviation across seeds is `0.000`. Settings and thresholds were chosen on validation steps 25-34, which come before the step-43 break, so validation cannot select settings that survive drift. Multi-seed runs for GCN, GraphSAGE, and GAT were not completed, so their rows are omitted below.

| Model (seeds) | Val thresh | Period | PR-AUC | Precision | Recall | F1 | 5% Budget Recall |
|---|---|---|---|---|---|---|---|
| Logistic Regression (5) | 0.869 | all (35-49) | 0.291 ± 0.000 | 0.259 ± 0.000 | 0.662 ± 0.000 | 0.372 ± 0.000 | 0.229 ± 0.000 |
| Logistic Regression (5) | 0.869 | early (35-42) | 0.425 ± 0.000 | 0.379 ± 0.000 | 0.741 ± 0.000 | 0.501 ± 0.000 | 0.249 ± 0.000 |
| Logistic Regression (5) | 0.869 | late (43-49) | 0.051 ± 0.000 | 0.041 ± 0.000 | 0.237 ± 0.000 | 0.070 ± 0.000 | 0.118 ± 0.000 |
| Random Forest (`n_estimators=300, min_samples_leaf=1`, 5) | 0.440 | all (35-49) | 0.798 ± 0.001 | 0.832 ± 0.007 | 0.732 ± 0.001 | 0.779 ± 0.003 | 0.420 ± 0.001 |
| Random Forest (`n_estimators=300, min_samples_leaf=1`, 5) | 0.440 | early (35-42) | 0.919 ± 0.001 | 0.914 ± 0.006 | 0.864 ± 0.001 | 0.888 ± 0.003 | 0.490 ± 0.000 |
| Random Forest (`n_estimators=300, min_samples_leaf=1`, 5) | 0.440 | late (43-49) | 0.052 ± 0.002 | 0.034 ± 0.001 | 0.018 ± 0.000 | 0.023 ± 0.000 | 0.040 ± 0.005 |

Across five seeds, the tuned Random Forest (`n_estimators=300, min_samples_leaf=1`) shows low seed-to-seed variance in the early period (`0.919 ± 0.001` PR-AUC, `0.888 ± 0.003` F1) and outperforms Logistic Regression (`0.425` PR-AUC) by a wide margin. In the late period (steps 43-49), both models fall to PR-AUC close to the random baseline (about 0.025 here) (`0.052 ± 0.002` for Random Forest, `0.051 ± 0.000` for Logistic Regression), showing that validation on steps 25-34 cannot anticipate post-step-43 drift. Because the 5% per-step alert budget caps alerts at 500 in steps 35-42 (out of 914 illicit nodes), budget recall is capped below 0.55 even when precision is `0.896 ± 0.001`.

## Drift and retraining

Walk-forward retraining (`results/walk_forward_blocks.csv`, `results/walk_forward.csv`) tests whether a Random Forest (`n_estimators=100`) recovers after step 43 when retrained at each test step `s` on labeled nodes up to `s - D`, assuming true fraud labels arrive after a delay of `D = 2` or `D = 6` time steps.

| Label Delay | Policy | Late Period (43-49) Caught / Illicit | Alerts (5% budget) | Recall at 5% Budget | PR-AUC |
|---|---|---|---|---|---|
| D = 2 | Static (1-34) | 8 / 169 | 335 | 0.047 | 0.050 |
| D = 2 | Walk-forward Expanding | 83 / 169 | 335 | 0.491 | 0.258 |
| D = 2 | Walk-forward Sliding (last 10 steps) | 78 / 169 | 335 | 0.462 | 0.194 |
| D = 6 | Static (1-34) | 8 / 169 | 335 | 0.047 | 0.050 |
| D = 6 | Walk-forward Expanding | 42 / 169 | 335 | 0.249 | 0.129 |
| D = 6 | Walk-forward Sliding (last 10 steps) | 35 / 169 | 335 | 0.207 | 0.079 |

![Walk-forward recall](docs/walk_forward.png)

Under the assumption that labels arrive after `D = 2` steps, walk-forward retraining lifts late-period recall at the 5% alert budget from `0.047` (static, `8/169`) to `0.491` (expanding, `83/169`) and `0.462` (sliding, `78/169`). When label delay increases to `D = 6` steps, late-period recall drops to `0.249` (expanding, `42/169`) and `0.207` (sliding, `35/169`), showing that retraining speed is bounded by how quickly investigation labels return. Steps 45 (`5` illicit) and 46 (`2` illicit) have fewer than 10 positives, so single-step recall in those two steps is noisy.

## Cost view

![Cost curves](docs/cost_curve.png)

**Note:** These costs (`1` unit per analyst alert; `10`, `50`, `100`, or `500` units per missed fraud) are **ASSUMPTIONS**, not real operational data (`results/cost_curves.csv`). Under those assumptions in the late period (steps 43-49, `169` illicit out of `6,687` labeled), walk-forward expanding (`D=2`) reaches a lower minimum total assumed cost than static at every missed-fraud ratio (`1,069` at `10%` budget vs. `1,727` at `1%` for cost `10`; `1,836` at `20%` vs. `3,673` at `40%` for cost `50`; `2,336` at `20%` vs. `4,144` at `50%` for cost `100`; `3,673` at `40%` vs. `7,344` at `50%` for cost `500`).

## Model card

- **Intended use:** Educational and interview benchmark comparing tabular models and GNNs on temporal transaction fraud detection.
- **Data:** Elliptic Bitcoin dataset (`203,769` nodes, `234,355` directed edges, `165` anonymized features, `49` time steps; `46,564` labeled nodes).
- **Split:** Temporal split — train `1-24`, validation `25-34` (retrained on `1-34` for final evaluation), test `35-49` (`early 35-42`, `late 43-49`). Walk-forward retraining enforces `train_step <= s - D`.
- **Metrics:** Illicit-class PR-AUC, precision, recall, F1 at validation-chosen thresholds, plus precision/recall at a fixed 5% per-step alert budget.
- **Known failure modes:** Severe performance collapse after step 43 (`results/comparison.csv`, `results/multiseed.csv`), anonymized features without domain interpretability, single public dataset, and very small positive counts in late steps (`5` illicit in step 45, `2` in step 46).
- **What it is NOT:** Not a production fraud system, not validated on real bank or card-payment data, and not calibrated to real operational investigation costs.

## Limitations
- Multi-seed validation and tuning were completed for Logistic Regression and Random Forest (`results/multiseed.csv`), while GCN, GraphSAGE, and GAT multi-seed runs were not completed (their `results/comparison.csv` numbers remain single-run defaults).
- Late-period walk-forward experiments assume true labels arrive after `D = 2` or `D = 6` steps, which is optimistic for fraud investigations that take weeks or months.
- The late test period has small positive counts (`169` total in steps 43-49; `5` in step 45, `2` in step 46, and `114` in steps 47-49).
- Results are for one public benchmark dataset with anonymized features and may not transfer to other transaction data.

## Future work
Complete multi-seed GNN tuning runs, test GraphSAGE on local features only, combine GNN embeddings with a tree model, and add drift monitoring based on alert rate.

## Project structure
- src/data.py: loading, time steps, masks
- src/models.py: GCN, GraphSAGE, GAT
- src/train.py: training and prediction
- src/evaluate.py: summary, top-k and per-time-step metrics
- src/splits.py: validation, test, and delay-aware walk-forward splits
- src/experiments.py: configurable training, walk-forward retraining, and cost curves
- run_all.py: trains all five models with defaults and writes results/comparison.csv
- run_rigor.py: runs validation tuning, multi-seed evaluation, walk-forward, and cost curves
- tests/test_evaluate.py: unit tests for evaluation metrics and walk-forward no-leakage

## Reproduce
Run these commands in order from the repository root:

```powershell
pip install -r requirements.txt
python run_all.py
python run_rigor.py
python build_demo.py
python app.py
pytest
```

## Demo

A small Flask app lets you review a transaction: its fraud score, whether it would be flagged, and the five features that contributed most (SHAP). A model-health table shows recall and alert volume by time step, so the collapse after step 43 is visible.

A flagged transaction:

![Flagged transaction](docs/demo.png)

A fraud the model missed (score 0.000, in the period after the break):

![Missed fraud](docs/demo_missed.png)

To run it:

```
python build_demo.py   # trains the Random Forest and saves models/ (not stored in the repo)
python app.py          # then open http://127.0.0.1:5000
```

The demo uses the Random Forest trained on steps 1-34. It is an educational demo on a public benchmark, not a production system.
