# Fintech Interview Guide: Elliptic Fraud Detection Benchmark

## 30-Second Pitch

I benchmarked five models—Logistic Regression, Random Forest, GCN, GraphSAGE, and GAT—on the Elliptic Bitcoin transaction graph (`203,769` nodes, `234,355` directed edges, `49` time steps) using a strict temporal split (train steps `1–34`, test steps `35–49`). On the early test period (`35–42`), Random Forest reached `0.919 ± 0.001` PR-AUC (`results/multiseed.csv`), outperforming the single-run GNN baselines (`0.825` for GraphSAGE, `0.750` for GCN, `0.496` for GAT in `results/comparison.csv`). After time step `43`, every model collapsed (`0.052 ± 0.002` PR-AUC for Random Forest in `43–49`), and walk-forward retraining with a 2-step label delay restored 5%-budget recall from `0.047` (`8/169`) to `0.491` (`83/169`, `results/walk_forward_blocks.csv`).

---

## 2-Minute Explanation

1. **Problem and split:** Fraud detection on transaction graphs is highly imbalanced (`1,083` illicit out of `16,670` labeled test nodes, about `6.5%`). I split strictly by time rather than randomly: steps `1–24` for training, `25–34` for validation tuning and threshold selection, retraining on `1–34` for test evaluation on `35–49`.
2. **Tabular vs. graph baselines:** In `results/comparison.csv`, Random Forest achieved `0.795` PR-AUC across `35–49` (`0.917` early, `0.050` late), ahead of GraphSAGE (`0.713`), GCN (`0.606`), GAT (`0.392`), and Logistic Regression (`0.291`). Across 5 seeds in `results/multiseed.csv`, tuned Random Forest (`n_estimators=300, min_samples_leaf=1`) scored `0.798 ± 0.001` PR-AUC (`0.919 ± 0.001` early, `0.052 ± 0.002` late). Multi-seed GNN runs were not completed.
3. **Drift after step 43:** Starting at step `43`, illicit recall collapses for all models (`0.018 ± 0.000` at the validation threshold for Random Forest in `results/multiseed.csv`). Validation on steps `25–34` precedes step `43`, so it cannot select hyperparameters or thresholds that survive the break.
4. **Operational response (walk-forward + alert budget):** Using Random Forest (`n_estimators=100`) and a fixed `5%` per-step review budget (`335` alerts in steps `43–49`), static training catches `8 / 169` frauds (`0.047` recall). Retraining at every step with `D = 2` label delay catches `83 / 169` (`0.491` recall, expanding) or `78 / 169` (`0.462` recall, 10-step sliding). With `D = 6` delay, recall drops to `0.249` (`42/169`, expanding) and `0.207` (`35/169`, sliding).
5. **Cost framing:** Under illustrative assumed costs (`1` unit per alert; `10, 50, 100, 500` units per missed fraud), walk-forward expanding (`D=2`) achieves lower minimum total assumed cost than static across all four ratios in `43–49` (`results/cost_curves.csv`).

---

## 12 Interview Questions & Answers

### 1. Why did the GNN lose to Random Forest?
- **What the data shows:** In `results/comparison.csv`, Random Forest (`0.795` PR-AUC on `35–49`) beat GraphSAGE (`0.713`), GCN (`0.606`), and GAT (`0.392`). As noted in `README.md`, `93` of the `165` Elliptic features are local transaction features and `72` are already 1-hop neighbor-aggregated statistics, so tree models already receive local neighborhood summaries without message passing.
- **Hypothesis:** Tree ensembles handle heterogeneous tabular scales and non-linear feature thresholds better than 2-layer MLPs/GNNs on `165` pre-engineered tabular features, and GNN message passing over undirected edges may smooth out sharp local fraud signals when illicit transactions sit next to licit ones. In addition, `comparison.csv` uses default un-tuned GNN hyperparameters and multi-seed GNN tuning was not completed.

### 2. Why PR-AUC and not accuracy?
- Only `1,083` of `16,670` labeled test transactions (`6.5%`) are illicit. Predicting "licit" for every transaction achieves `93.5%` accuracy while catching `0` frauds.
- PR-AUC (Precision-Recall Area Under the Curve) focuses on the minority illicit class across all thresholds, without rewarding true negatives (correctly ignoring licit transactions).

### 3. Why a time-based split?
- A random split leaks future graph structure and future fraud patterns into training, hiding temporal concept drift.
- Evaluating on future steps `35–49` after training on `1–34` (with validation on `25–34`) mirrors production deployment and exposed the collapse at step `43`.

### 4. What is message passing (one layer and two layers, in plain language)?
- **One layer:** Each transaction updates its representation by combining its own features with an aggregate (such as mean or weighted sum) of its direct 1-hop neighbors' features.
- **Two layers:** Repeating this step lets each transaction incorporate information from 2-hop neighbors (neighbors of neighbors), capturing slightly wider local flow context.

### 5. GCN vs. GraphSAGE vs. GAT
- **GCN:** Averages neighbor features normalized by node degree; treats all neighbors with fixed structural weights.
- **GraphSAGE:** Keeps the node's own representation separate from the aggregated neighbor vector before combining/transforming them, which helps preserve local signals (`0.713` PR-AUC vs. `0.606` for GCN in `results/comparison.csv`).
- **GAT:** Learns attention weights over neighbors so some neighbors contribute more than others (`4` attention heads in `src/models.py`), adding parameters that can overfit when labeled illicit examples are sparse (`0.392` PR-AUC in `results/comparison.csv`).

### 6. What does SHAP show and what does it NOT show?
- **Shows:** Which input features the trained Random Forest relied on to push a specific transaction's score up or down relative to the dataset baseline.
- **Does NOT show:** Causal drivers of fraud, real-world business meaning (all `165` Elliptic features are anonymized), or whether a feature would remain predictive after drift.

### 7. What is drift, and what does the walk-forward result show?
- **What the data shows:** Static Random Forest recall at the `5%` budget falls from `0.490` (`448/914`) in steps `35–42` to `0.047` (`8/169`) in steps `43–49` (`results/walk_forward_blocks.csv`). We do not know why the break at step `43` occurred from the anonymized data.
- **Walk-forward result:** Assuming true labels arrive after `D = 2` steps, retraining at each step lifts late-period (`43–49`) 5%-budget recall to `0.491` (`83/169`, expanding) and `0.462` (`78/169`, sliding-10). With `D = 6` delay, recall drops to `0.249` (`42/169`, expanding) and `0.207` (`35/169`, sliding-10). Expanding slightly outperformed the 10-step sliding window in both `D = 2` and `D = 6`.

### 8. How do you choose an alert budget?
- Fixed probability thresholds break under score calibration shifts: in `results/multiseed.csv`, the validation-chosen threshold (`0.440`) flags `89.2` transactions in `43–49` and achieves only `0.018` recall, while `0.5` in `results/walk_forward.csv` flags `0` in step `48` for expanding `D=2`.
- Instead, tie alerts to **analyst review capacity** (`top-k%` per step) and evaluate precision/recall at that capacity, or choose `k%` that minimizes expected total cost under explicit false-positive vs. false-negative cost ratios.

### 9. What does the cost curve assume?
- It assumes every analyst alert costs `1` unit and every missed fraud costs `10`, `50`, `100`, or `500` units (`results/cost_curves.csv`).
- These numbers are **illustrative assumptions**, not real bank investigation costs, dollar losses, or SLA penalties.
- **Hypothesis:** In a real compliance team, alert cost also depends on investigation complexity and regulator risk, which are not modeled here.

### 10. What is NOT proven by this project?
- It does **not** prove that tree models always beat GNNs on transaction graphs (multi-seed GNN tuning was not completed, and Elliptic already provides `72` pre-aggregated neighbor features).
- It does **not** explain why step `43` broke.
- It does **not** prove walk-forward retraining works in real banking operations without knowing true label arrival delays.

### 11. What would you do next?
- Complete the multi-seed GNN tuning runs (`run_rigor.py`) to quantify GNN variance and tuned performance fairly.
- Add label-free drift monitoring (e.g., tracking alert-rate collapse and feature distribution shift per step).
- **Hypothesis:** Combining GNN embeddings with gradient-boosted trees on local + graph-structural features could improve over either model family alone.

### 12. How would this change on real bank data?
- **Label delay and selection bias:** Real fraud labels come from SARs, chargebacks, or customer disputes weeks/months later (`D >> 2`), and unreviewed transactions rarely have verified labels.
- **Richer entity graphs:** Real bank systems link accounts, devices, IPs, merchants, and cards—not just single-transaction UTXO payment flows—and require strict point-in-time feature pipelines to avoid leakage.
- **Operational constraints:** Latency budgets, explainability requirements for compliance audits, and dynamic adversary adaptation matter as much as offline PR-AUC.

---

## Weak Spots and Honest Answers

1. **Incomplete multi-seed GNN results:**
   - *Honest answer:* `results/multiseed.csv` contains 5-seed results for Logistic Regression and Random Forest only. GCN, GraphSAGE, and GAT multi-seed tuning runs were not completed within the compute window, so GNN numbers in `results/comparison.csv` remain single-run defaults.
2. **Validation precedes the drift point:**
   - *Honest answer:* Validation steps `25–34` occur before the step-`43` break. Tuning hyperparameters or F1 thresholds on `25–34` cannot prepare a static model for post-step-`43` drift.
3. **Small positive counts in late steps:**
   - *Honest answer:* Steps `45` and `46` have only `5` and `2` labeled illicit transactions (`results/walk_forward.csv`), making single-step metrics noisy; block summaries (`43–46`, `47–49`, `43–49`) are more reliable than individual steps.
4. **Optimistic label-delay assumption in walk-forward:**
   - *Honest answer:* `D = 2` assumes investigation labels arrive within two time steps. When delay increases to `D = 6`, late-period 5%-budget recall drops roughly in half (`0.491` to `0.249` for expanding).
5. **Anonymized features and single dataset:**
   - *Honest answer:* Because all `165` features are anonymized, SHAP explanations cannot be validated against domain fraud typologies, and findings on Elliptic Bitcoin may not transfer to fiat or card-payment graphs.
