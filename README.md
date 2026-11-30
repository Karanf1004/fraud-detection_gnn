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

## Limitations
- Single run, one random seed, no hyperparameter tuning, no validation set; thresholds and top-k analyses were examined on the test set for illustration. Differences of a few points are not meaningful.
- Late-period experiments assume labels arrive quickly, which is optimistic for real fraud operations.
- The late test period has only 114 labeled illicit nodes in steps 47-49.
- Results are for one benchmark dataset and may not transfer to other transaction data.

## Future work
Tune the GNNs with a validation split, repeat over several seeds, test GraphSAGE on local features only, combine GNN embeddings with a tree model, and add drift monitoring based on alert rate.

## Project structure
- src/data.py: loading, time steps, masks
- src/models.py: GCN, GraphSAGE, GAT
- src/train.py: training and prediction
- src/evaluate.py: summary, top-k and per-time-step metrics
- run_all.py: trains all five models and writes results/comparison.csv

## How to run
Install: torch, torch_geometric, pandas, scikit-learn, shap, matplotlib. Then run: python run_all.py (the dataset downloads automatically on first use; expect 10 to 20 minutes on CPU).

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
