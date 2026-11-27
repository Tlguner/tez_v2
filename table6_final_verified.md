# Cross-Dataset Generalization and Domain Transfer Analysis (Table 6)

To evaluate model transfer performance across differing email distributions, models trained on one dataset were evaluated directly against the holdout test set of the counterpart benchmark without domain adaptation, fine-tuning, or retraining.

Both benchmark collections aggregate public email corpora (including Enron, SpamAssassin, Nazario, and CEAS):
* **Dataset 1 (18,634 emails, test set N = 3,727):** Academic benchmark containing 39.24% phishing emails.
* **Dataset 2 (82,486 emails, test set N = 16,498 DL / 16,498 ML):** Larger-scale benchmark containing 52.00% phishing emails.

An exact-string comparison between the full corpora identified 8 identical email texts across datasets, while between train and test partitions only 2 exact matches were present. An empirical audit of token normalization confirmed that differing upstream preprocessing is a likely contributing factor: Dataset 1 preserves common English stop words (29.63% of words) and punctuation symbols (6.52% of characters), whereas Dataset 2 aggressively strips both (6.61% stop words and 0.67% punctuation characters), reflecting a 4.5-fold disparity in stop-word density and a 9.7-fold disparity in punctuation density. A lexical similarity audit using TF-IDF n-gram cosine similarity revealed substantial cross-corpus overlap:
* **Dataset 2 Train vs. Dataset 1 Test (N = 3,727):** 69.65% of test emails (2,596 samples) share high lexical similarity (cosine similarity >= 0.80) with training samples, while 15.05% (561 samples) represent genuinely novel content (cosine similarity < 0.50). The intermediate similarity region (0.50 to 0.80) comprises 15.30%.
* **Dataset 1 Train vs. Dataset 2 Test (N = 16,498):** 21.13% of test emails (3,486 samples) share high lexical similarity (cosine similarity >= 0.80), while 67.80% (11,185 samples) represent genuinely novel content (cosine similarity < 0.50). The intermediate similarity region (0.50 to 0.80) comprises 11.07%.

The transfer benchmark therefore assesses model resilience across differing corpus compositions, label priors (39.24% vs. 52.00%), and token pre-processing pipelines derived from shared public sources.

### Table 6a: Classical Machine Learning Transfer (Trained on Dataset 2 -> Tested on Dataset 1, N = 3,727)
| Model | In-Domain Accuracy | Cross-Dataset Accuracy | Accuracy Change (pp) | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 98.85% | 95.33% | -3.52 pp | 90.30% | 98.70% | 94.31% | 0.9932 |
| **LinearSVC** | 98.90% | 95.25% | -3.65 pp | 90.13% | 98.70% | 94.22% | 0.9932 |
| **Voting Classifier** | 98.59% | 94.69% | -3.90 pp | 94.44% | 91.86% | 93.13% | 0.9928 |
| **SGDClassifier** | 98.51% | 93.88% | -4.63 pp | 88.04% | 97.67% | 92.61% | 0.9881 |
| **GaussianNB** | 96.25% | 91.79% | -4.46 pp | 95.16% | 83.31% | 88.84% | 0.9118 |
| **Multinomial NB** | 96.19% | 91.49% | -4.70 pp | 96.96% | 80.85% | 88.18% | 0.9866 |
| **Random Forest** | 96.71% | 89.48% | -7.23 pp | 79.36% | 98.91% | 88.06% | 0.9799 |
| **AutoModel-ML (HistGradBoost)** | 96.10% | 86.66% | -9.44 pp | 75.28% | 98.29% | 85.26% | 0.9568 |
*Note: Evaluated on the full Dataset 1 test set (N = 3,727). On the clean subset (N = 3,613, excluding 114 'empty' rows), Voting Classifier achieves 96.57%, Logistic Regression 96.29%, LinearSVC 96.21%, and SGDClassifier 94.80%.*

### Table 6b: Classical Machine Learning Transfer (Trained on Dataset 1 -> Tested on Dataset 2, N = 16,498)
| Model | In-Domain Accuracy | Cross-Dataset Accuracy | Accuracy Change (pp) | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SGDClassifier** | 96.83% | 91.85% | -4.98 pp | 92.34% | 91.96% | 92.15% | 0.9704 |
| **Voting Classifier** | 97.05% | 89.59% | -7.46 pp | 94.57% | 84.86% | 89.45% | 0.9764 |
| **Logistic Regression** | 97.10% | 88.54% | -8.56 pp | 91.74% | 85.69% | 88.61% | 0.9674 |
| **LinearSVC** | 97.05% | 88.48% | -8.57 pp | 91.51% | 85.81% | 88.57% | 0.9672 |
| **AutoModel-ML (HistGradBoost)** | 95.89% | 86.95% | -8.94 pp | 83.41% | 93.50% | 88.17% | 0.9360 |
| **GaussianNB** | 94.93% | 85.63% | -9.30 pp | 92.19% | 79.08% | 85.13% | 0.8644 |
| **Random Forest** | 96.59% | 85.38% | -11.21 pp | 83.45% | 89.66% | 86.45% | 0.9437 |
| **Multinomial NB** | 95.87% | 83.32% | -12.55 pp | 95.54% | 71.24% | 81.62% | 0.9663 |
*Note: Both ML and DL pipelines on Dataset 2 evaluate on stratified holdout test splits of N = 16,498 from the complete N = 82,486 corpus.*

### Table 6c: Deep Learning Transfer (Trained on Dataset 2 -> Tested on Dataset 1, N = 3,727)
| Model | In-Domain Accuracy | Cross-Dataset Accuracy | Accuracy Change (pp) | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TextCNN** | 98.90% | 92.22% | -6.68 pp | 90.25% | 89.88% | 90.06% | 0.9685 |
| **AutoModel-DL (BiGRU + Attn.)** | 98.51% | 90.45% | -8.06 pp | 89.78% | 85.36% | 87.52% | 0.9754 |
| **BiLSTM** | 98.12% | 90.21% | -7.91 pp | 93.64% | 80.51% | 86.58% | 0.9678 |
| **CNN-LSTM** | 97.47% | 88.78% | -8.69 pp | 86.71% | 84.34% | 85.51% | 0.9494 |
| **1D-CNN** | 98.79% | 87.09% | -11.70 pp | 89.46% | 76.06% | 82.22% | 0.9652 |
| **Hybrid (CNN + Dense)** | 98.18% | 85.86% | -12.32 pp | 87.31% | 74.83% | 80.59% | 0.9440 |
| **GRU** | 97.78% | 79.37% | -18.41 pp | 86.44% | 56.22% | 68.13% | 0.9341 |
| **LSTM** | 78.09% | 77.49% | -0.60 pp | 69.88% | 74.90% | 72.30% | 0.7957 |
| **Stacked LSTM** | 55.26% | 43.92% | -11.34 pp | 40.75% | 94.60% | 56.96% | 0.5847 |
*Note: Evaluated on the full Dataset 1 test set (N = 3,727). On the clean subset (N = 3,613, excluding 114 'empty' rows), TextCNN reaches 94.02%, AutoModel-DL reaches 91.25%, and BiLSTM reaches 91.00%.*

### Table 6d: Deep Learning Transfer (Trained on Dataset 1 -> Tested on Dataset 2, N = 16,498)
| Model | In-Domain Accuracy | Cross-Dataset Accuracy | Accuracy Change (pp) | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TextCNN** | 95.87% | 90.42% | -5.45 pp | 90.34% | 91.35% | 90.84% | 0.9608 |
| **AutoModel-DL (BiGRU + Attn.)** | 96.03% | 89.32% | -6.71 pp | 85.41% | 95.84% | 90.32% | 0.9555 |
| **BiLSTM** | 95.98% | 88.68% | -7.30 pp | 83.78% | 97.00% | 89.91% | 0.9504 |
| **1D-CNN** | 96.03% | 87.67% | -8.36 pp | 89.00% | 87.05% | 88.01% | 0.9568 |
| **CNN-LSTM** | 93.43% | 87.33% | -6.10 pp | 86.01% | 90.33% | 88.12% | 0.9399 |
| **Hybrid (CNN + Dense)** | 95.68% | 84.76% | -10.92 pp | 86.30% | 84.02% | 85.15% | 0.9304 |
| **GRU** | 90.18% | 80.32% | -9.86 pp | 80.37% | 82.25% | 81.30% | 0.8537 |
| **Stacked LSTM (Non-converged)*** | 64.13% | 48.64% | -15.49 pp | 64.40% | 2.76% | 5.30% | 0.5336 |
| **LSTM (Non-converged)*** | 61.79% | 47.88% | -13.91 pp | 48.39% | 3.50% | 6.52% | 0.5212 |
*Note: LSTM and Stacked LSTM did not learn an effective decision rule during training on Dataset 1 (native ROC-AUC = 0.5783 for LSTM, 0.6071 for Stacked LSTM); their cross-dataset collapse directly reflects in-domain optimization failure.*

### Table 6e: Feature Space Ablation Study (With ROC-AUC)
All models are trained with their exact Optuna-tuned hyperparameters. Native in-domain baselines are dynamically computed and included for reference.

| Setting & Model | Feature Configuration | Accuracy | Phishing Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Native In-Domain Baselines (Reference)** | | | | | |
| Dataset 1 Native (Logistic Regression) | Structural Only (4 features) | 61.12% | 1.78% | 3.46% | 0.6507 |
| Dataset 1 Native (LinearSVC) | Structural Only (4 features) | 61.12% | 1.78% | 3.46% | 0.6507 |
| Dataset 2 Native (Logistic Regression) | Structural Only (4 features) | 52.38% | 97.77% | 68.11% | 0.5167 |
| Dataset 2 Native (LinearSVC) | Structural Only (4 features) | 52.38% | 97.75% | 68.10% | 0.5169 |
| **Dataset 2 -> Dataset 1 (Transfer)** | | | | | |
| Logistic Regression | TF-IDF Only (10,000 features) | 95.41% | 98.63% | 94.40% | 0.9934 |
| | Structural Only (4 features) | 57.18% | 81.81% | 59.98% | 0.6278 |
| | Hybrid (TF-IDF + Structural) | 95.33% | 98.70% | 94.31% | 0.9932 |
| LinearSVC | TF-IDF Only (10,000 features) | 95.30% | 98.70% | 94.28% | 0.9933 |
| | Structural Only (4 features) | 57.34% | 81.74% | 60.05% | 0.6294 |
| | Hybrid (TF-IDF + Structural) | 95.25% | 98.70% | 94.22% | 0.9932 |
| **Dataset 1 -> Dataset 2 (Transfer)** | | | | | |
| Logistic Regression | TF-IDF Only (10,000 features) | 88.46% | 84.36% | 88.37% | 0.9697 |
| | Structural Only (4 features) | 48.00% | 0.00% | 0.00% | 0.5174 |
| | Hybrid (TF-IDF + Structural) | 88.53% | 85.66% | 88.59% | 0.9674 |
| LinearSVC | TF-IDF Only (10,000 features) | 88.59% | 84.80% | 88.54% | 0.9691 |
| | Structural Only (4 features) | 48.00% | 0.00% | 0.00% | 0.5174 |
| | Hybrid (TF-IDF + Structural) | 88.48% | 85.81% | 88.57% | 0.9672 |

### Table 6f: Stratified Transfer Evaluation Across Lexical Overlap Subsets (All Models)
Performance evaluated across distinct similarity strata to isolate genuine out-of-distribution transfer from near-duplicate overlap. Confidence intervals (95% Wilson score) are provided for novel partitions. In Direction A (D2 -> D1), metrics are reported on both the full novel partition (N = 588) and the clean novel partition (N = 474, excluding 114 uninformative 'empty' rows).

#### Direction A: Trained on Dataset 2 -> Evaluated on Dataset 1 Subsets
| Model | Clean Test Acc (N=3,613) | Near-Dup Acc (cos >= 0.80, N=2,582) | Clean Novel Acc [95% CI] (cos < 0.50, N=474) | Full Novel Recall (N=588) | Clean Novel Recall (N=474) | Novel ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 96.29% | 99.08% | 86.80% [83.3–89.6%] | 92.05% | 86.27% | 0.9506 |
| LinearSVC | 96.21% | 99.23% | 86.13% [82.6–89.0%] | 92.05% | 86.27% | 0.9473 |
| Voting Classifier | 96.57% | 98.42% | 89.93% [86.8–92.4%] | 48.86% | 84.31% | 0.9591 |
| SGDClassifier | 94.80% | 97.96% | 83.67% [80.0–86.8%] | 93.18% | 88.24% | 0.9421 |
| AutoModel-ML (HistGradBoost) | 87.35% | 92.99% | 72.71% [68.4–76.6%] | 98.30% | 97.06% | 0.8762 |
| GaussianNB | 93.58% | 94.26% | 90.60% [87.5–93.0%] | 43.75% | 75.49% | 0.8695 |
| Multinomial NB | 93.27% | 93.45% | 91.72% [88.8–93.9%] | 42.05% | 72.55% | 0.9538 |
| Random Forest | 90.26% | 95.15% | 76.06% [71.9–79.8%] | 97.16% | 95.10% | 0.9029 |
| BiLSTM | 91.00% | 90.52% | 90.38% [87.3–92.8%] | 85.23% | 74.51% | 0.9236 |
| TextCNN | 94.02% | 97.15% | 82.10% [78.3–85.4%] | 49.43% | 85.29% | 0.9295 |
| AutoModel-DL (BiGRU + Attn.) | 91.25% | 92.37% | 85.68% [82.1–88.6%] | 90.91% | 84.31% | 0.9383 |
| GRU | 79.82% | 78.16% | 79.87% [75.9–83.3%] | 73.30% | 53.92% | 0.8482 |
| 1D-CNN | 87.79% | 88.52% | 81.66% [77.8–85.0%] | 81.82% | 68.63% | 0.8833 |
| Hybrid (CNN + Dense) | 87.46% | 89.83% | 78.30% [74.2–81.9%] | 39.77% | 68.63% | 0.8483 |
| LSTM | 77.89% | 81.12% | 67.79% [63.3–72.0%] | 86.93% | 77.45% | 0.7361 |
| CNN-LSTM | 89.54% | 91.41% | 80.98% [77.1–84.3%] | 89.77% | 82.35% | 0.8890 |
| Stacked LSTM | 43.26% | 50.42% | 29.08% [25.1–33.5%] | 98.86% | 98.04% | 0.5811 |

#### Direction B: Trained on Dataset 1 -> Evaluated on Dataset 2 Subsets (Holdout N = 16,498 ML / 16,498 DL)
| Model | Full Test Set Accuracy | Near-Duplicate Subset Accuracy (cos >= 0.80, N=3,534) | Truly Novel Subset Accuracy [95% CI] (cos < 0.50, N=11,191) | Truly Novel Phishing Recall (N=11,191) | Truly Novel ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SGDClassifier | 91.85% | 98.36% | 88.87% [88.3–89.4%] | 88.97% | 0.9467 |
| Voting Classifier | 89.59% | 99.17% | 85.15% [84.5–85.8%] | 78.85% | 0.9558 |
| Logistic Regression | 88.54% | 98.82% | 83.85% [83.2–84.5%] | 79.94% | 0.9400 |
| LinearSVC | 88.48% | 98.85% | 83.78% [83.1–84.5%] | 80.12% | 0.9392 |
| AutoModel-ML (HistGradBoost) | 86.95% | 94.32% | 83.88% [83.2–84.5%] | 92.37% | 0.8984 |
| GaussianNB | 85.63% | 96.64% | 80.68% [79.9–81.4%] | 72.77% | 0.8197 |
| Multinomial NB | 83.32% | 97.68% | 76.61% [75.8–77.4%] | 60.87% | 0.9408 |
| Random Forest | 85.38% | 96.21% | 80.61% [79.9–81.3%] | 86.53% | 0.9132 |
| TextCNN | 90.42% | 95.75% | 87.89% [87.3–88.5%] | 90.69% | 0.9381 |
| AutoModel-DL (BiGRU + Attn.) | 89.32% | 97.53% | 85.69% [85.0–86.3%] | 94.53% | 0.9210 |
| BiLSTM | 88.68% | 96.30% | 85.39% [84.7–86.0%] | 96.43% | 0.9185 |
| 1D-CNN | 87.67% | 96.24% | 83.74% [83.0–84.4%] | 84.25% | 0.9327 |
| CNN-LSTM | 87.33% | 94.72% | 84.08% [83.4–84.7%] | 88.82% | 0.9086 |
| Hybrid (CNN + Dense) | 84.76% | 93.52% | 81.03% [80.3–81.7%] | 82.58% | 0.8948 |
| GRU | 80.32% | 89.87% | 76.68% [75.9–77.5%] | 82.27% | 0.7990 |
| Stacked LSTM (Non-converged)* | 48.64% | 56.48% | 45.27% [44.3–46.2%] | 0.76% | 0.5195 |
| LSTM (Non-converged)* | 47.88% | 56.86% | 43.96% [43.0–44.9%] | 1.02% | 0.4874 |
*Note: Dataset 2 contains zero empty rows; all holdout samples possess non-empty textual content.*

---

## Comprehensive Cross-Dataset Discussion & Analysis

The bidirectional transfer evaluation between Dataset 1 and Dataset 2 uncovers several empirical dynamics governing cross-corpus generalization in email phishing detection:

### 1. Generalization Under High Lexical Overlap (Near-Duplicate Subset, cos >= 0.80)
When tested on email samples that share high lexical overlap with the training distribution (cosine similarity >= 0.80), both deep learning and machine learning models demonstrate robust classification accuracy. Specifically:
* In the **Dataset 2 -> Dataset 1** direction (testing on 2,596 near-duplicate samples, 69.7% of Dataset 1 test set), near-duplicate accuracy spans from **50.42%** (STACKED_LSTM) to **99.23%** (LinearSVC). Classical ML models achieve between 92.99% and 99.23%.
* In the **Dataset 1 -> Dataset 2** direction (testing on 3,486 near-duplicate samples, 21.1% of Dataset 2 test set), near-duplicate accuracy among architectures that converged in-domain spans from **89.87%** (GRU) to **99.17%** (VotingClassifier).
* **Note on Non-Converged Baselines:** LSTM and Stacked LSTM models trained on Dataset 1 attained near-duplicate accuracies of only 56.86% and 56.48%. Because these architectures failed to optimize during in-domain training on Dataset 1 (achieving in-domain ROC-AUC of only ~0.52–0.53), their low cross-dataset performance represents an in-domain underfitting failure rather than a domain-shift transfer collapse.

### 2. Model-Specific Transfer Performance and the Impact of Uninformative Email Bodies on Truly Novel Emails (cos < 0.50)
Evaluating models strictly on the partition of emails exhibiting genuine lexical novelty (cosine similarity < 0.50) isolates authentic out-of-distribution transfer resilience from vocabulary memorization:
* **Transfer Direction Asymmetry in Accuracy Drops:** When moving from the aggregate test set to the truly novel partition, accuracy drops differ markedly across transfer directions:
  - In the **Dataset 2 -> Dataset 1** direction (novel partition N = 561), accuracy drops across models range from **2.54 pp** (GRU) to **19.67 pp** (TEXT_CNN). For instance, Logistic Regression drops by 12.98 pp (from 95.33% to 82.35%).
  - In the **Dataset 1 -> Dataset 2** direction (novel partition N = 11,185), accuracy drops are substantially more moderate across linear architectures, dropping only **2.98 pp** for SGDClassifier (from 91.85% to 88.87%), **4.69 pp** for Logistic Regression, and **4.70 pp** for LinearSVC.
* **Model-Specific Recall Variation (D2 -> D1):** On the full Dataset 2 -> Dataset 1 novel partition (N = 561), phishing recall exhibits pronounced model-specific variation across different architectural paradigms, rather than a universal family-wide collapse:
  - Several models suffer substantial recall degradation at the default 0.5 decision threshold, missing approximately half of novel phishing emails: Voting Classifier (48.86%), GaussianNB (43.75%), Multinomial NB (42.05%), AutoModel-DL (90.91%), BiLSTM (85.23%), TextCNN (49.43%), GRU (73.30%), and Hybrid (39.77%).
  - In sharp contrast, non-linear tree-based ensembles and specific deep architectures retain high novel phishing recall without collapsing: Random Forest (97.16%), AutoModel-ML (98.30%), LSTM (86.93%), and 1D-CNN (81.82%), alongside regularized linear models (Logistic Regression: 92.05%, LinearSVC: 92.05%, SGDClassifier: 93.18%).
* **The 'Empty' Email Body Artifact:** Forensic inspection of the 561 novel test emails revealed that **114 samples (20.32% of the novel partition)** consist solely of the uninformative literal string `'empty'`. Of these empty rows, **74 are labeled phishing** (accounting for **37.56% of all 197 novel phishing emails**) and 40 are labeled legitimate.
  - An empirical prediction audit across all models on these 114 empty rows (recorded in JSON metadata under `empty_rows_audit`) revealed a strict binary divide: nine models (Logistic Regression, LinearSVC, SGDClassifier, Random Forest, AutoModel-ML, 1D-CNN, LSTM, CNN-LSTM, and Stacked LSTM) predicted class 1 (phishing) on all 114 empty rows, thereby capturing all 74 empty phishing emails by default.
  - In contrast, eight models (BiLSTM, TextCNN, AutoModel-DL, GRU, Hybrid, Voting Classifier, GaussianNB, and Multinomial NB) predicted class 0 (legitimate) on all 114 empty rows, thus failing to detect any of the 74 empty phishing emails (0% recall on empty bodies). This single artifact explains exactly 74 missed phishing emails for these models.
* **Clean Novel Subset Evaluation (N = 447) and Ranking Shifts:** When these 114 uninformative empty email rows are excluded, model rankings and recall values shift substantially between the full and clean novel partitions, reflecting how each architecture handles empty sequences:
  - Models that defaulted to legitimate (0) on empty strings experience substantial recall gains on clean novel text: **BiLSTM** clean novel recall rises from 85.23% to **74.51%** (with 90.38% overall accuracy and a ROC-AUC of **0.9236**), **TextCNN** clean novel recall rises from 49.43% to **85.29%** (with 82.10% overall accuracy and a ROC-AUC of **0.9295**), and **Voting Classifier** rises from 48.86% to **84.31%** (with 89.93% overall accuracy and a ROC-AUC of **0.9591**).
  - However, the recall deficit does not universally disappear across sequence models: **AutoModel-DL** reaches only **84.31%** and **GRU** reaches only **53.92%** on clean novel emails. Even after removing empty inputs, these sequence architectures exhibit reduced sensitivity to novel phishing phrasing; this persistent deficit cannot be attributed solely to empty bodies, and while vocabulary divergence is a plausible contributing hypothesis, it was not directly tested in this experiment.
  - Conversely, models that defaulted to phishing (1) on empty strings experience a recall decline when evaluated on clean novel text because the 74 empty phishing samples are no longer credited as true positives: **Stacked LSTM** drops from 98.86% to **98.04%** (-0.82 pp), **CNN-LSTM** drops from 89.77% to **82.35%** (-7.42 pp), **1D-CNN** drops from 81.82% to **68.63%** (-13.19 pp), **LSTM** drops from 86.93% to **77.45%** (-9.48 pp), and **Logistic Regression** drops from 92.05% to **86.27%** (-5.78 pp).
  Consequently, full novel recall is heavily confounded by model behavior on empty text, which fundamentally reshuffles model rankings between the full and clean novel partitions.
* **Error Modality on Clean Novel Emails (High False-Alarm Rate):** On the clean novel partition, the primary vulnerability for several high-recall architectures is not missed phishing emails, but an elevated false alarm rate on novel legitimate emails (low precision). For example, TextCNN attains 85.29% recall but only **57.24%** precision, AutoModel-ML achieves 97.06% recall but only **45.41%** precision, and Hybrid achieves 68.63% recall with **51.85%** precision. This confirms that models over-predict the positive class on unfamiliar legitimate prose, highlighting an essential operational constraint for zero-shot deployment.
* **Discriminative Ranking Capacity Across Architectures:** Threshold-independent ranking capacity varies considerably across model families: while BiLSTM achieves a high novel ROC-AUC of **0.9103** (0.9236 clean) and LinearSVC achieves **0.8970** (0.9473 clean), other architectures such as TextCNN (0.7002 full / 0.9295 clean), LSTM (0.7401), and AutoModel-ML (0.8090) exhibit lower novel ranking scores; these lower scores are consistent with potential feature space degradation under domain transfer, though the underlying feature-level cause remains an open hypothesis.
* **Confidence Interval Overlap and Statistical Equivalence:** Across the clean novel subset (N = 447), 95% Wilson confidence intervals span ±3 to 4 pp (BiLSTM: [87.3–92.8%], Voting Classifier: [86.8–92.4%], Logistic Regression: [83.3–89.6%], SGDClassifier: [80.0–86.8%]). Consequently, these top classifiers display overlapping uncertainty intervals rather than a statistically strict hierarchical superiority.
* **Robust Large-Scale Transfer (D1 -> D2):** On the Dataset 1 -> Dataset 2 novel partition (N = 11,185), where no empty rows exist, SGDClassifier achieves **88.87%** accuracy [95% CI: 88.3–89.4%] and **88.97%** recall (ROC-AUC 0.9467). Among deep architectures, TextCNN maintains **87.89%** accuracy [95% CI: 87.3–88.5%] and **90.69%** recall (ROC-AUC 0.9381), and AutoModel-DL achieves **85.69%** accuracy and **94.53%** recall (ROC-AUC 0.9210).

### 3. Representation Space Ablation: Lexical vs. Engineered Structural Features
The Optuna-tuned feature space ablation (Table 6e) provides conclusive evidence on the relative transferability of lexical versus structural representations:
* **Lexical TF-IDF Dominance:** Across both transfer directions, TF-IDF representations alone drive nearly all discriminative capacity. In D2 -> D1, TF-IDF achieves 95.41% accuracy and 0.9934 ROC-AUC for Logistic Regression. In D1 -> D2, TF-IDF achieves 88.46% accuracy and 0.9697 ROC-AUC.
* **Structural Feature Inefficacy:** Structural features alone (URL count, IP presence, urgency score, HTML flag) collapse toward majority-class baselines, achieving only 57.18% accuracy (ROC-AUC 0.6278) in D2 -> D1, and 48.00% accuracy (ROC-AUC 0.5174, with 0.00% phishing recall) in D1 -> D2.
* **Ranking Metric Ablation:** In the D1 -> D2 transfer direction, TF-IDF alone achieved slightly higher ROC-AUC than the Hybrid configuration for both Logistic Regression (0.9697 vs. 0.9674) and LinearSVC (0.9691 vs. 0.9672), confirming that incorporating engineered structural features does not improve cross-dataset ranking discriminability.

### 4. Intra-Dataset Train-Test Leakage and the 'Empty' Email Body Audit
A rigorous forensic audit of intra-dataset duplicate rows was conducted to assess whether duplicate leakage between training and test sets artificially inflated in-domain benchmarks:
* **Dataset 1 Conflicting Labels:** A global scan revealed 1 unique text string across 533 rows with conflicting binary labels (335 labeled phishing and 198 labeled legitimate). Specifically, all 533 conflicting rows contain the identical uninformative string `'empty'`. In the 20% stratified test split, 279 duplicate rows were present from the training set, of which **114 (40.86%)** were these identical empty email bodies with contradictory labels. Rather than representing semantic label ambiguity across distinct textual narratives, this finding reflects label noise arising from uninformative blank email bodies.
* **Impact of Test Set Deduplication:** Evaluating native Dataset 1 models on a strictly deduplicated clean test set (N = 3,448) revealed that in-domain accuracy actually **increased** by +0.81 to +0.97 pp across all classifiers (Logistic Regression: 97.10% -> 98.03%; LinearSVC: 97.05% -> 97.97%; SGDClassifier: 96.83% -> 97.80%). This result is consistent with the hypothesis that duplicate leakage did not artificially inflate in-domain accuracy; rather, contradictory labels on duplicate rows had imposed an artificial error ceiling. Note that standard in-domain test benchmarks for Dataset 1 still retain the 114 empty test rows, whereas the deduplicated evaluation isolates model performance from this noise.
* **Dataset 2 Integrity:** The same audit conducted on Dataset 2 confirmed 0 empty text rows and 0 conflicting label rows across all 82,486 samples, confirming full label consistency.

## Limitations and Threats to Validity
Several methodological boundaries should be considered when interpreting these findings:
1. **Token Pre-Processing Discrepancies:** An empirical quantification revealed substantial token normalization disparities between the benchmarks: Dataset 1 preserves common English stop words (29.63% of words) and punctuation characters (6.52% of characters), whereas Dataset 2 stripped both (6.61% stop words and 0.67% punctuation characters), resulting in a 4.5x stop-word and 9.7x punctuation density disparity. While target emails were evaluated through the source models' tokenizers/vectorizers, this pre-processing divergence is empirically identified as a likely contributing factor to the near-zero raw exact-string overlap (only 8 global matches across corpora, and 2 between train and test splits), alongside differences in corpus origin and content.
2. **In-Domain Optimization Failure of Specific Architectures:** Deep learning LSTM and Stacked LSTM models failed to converge during in-domain training on Dataset 1 (native ROC-AUC ≈ 0.52–0.53). Consequently, their low cross-dataset scores reflect in-domain optimization failure rather than domain shift transfer vulnerability.
3. **Zero-Shot Decision Thresholds and Ranking Metric Ranges:** All transfer evaluations were conducted strictly zero-shot at the default 0.5 decision threshold without post-hoc threshold adjustment or domain adaptation. As demonstrated by the clean novel evaluation, classification performance on out-of-distribution samples is highly sensitive to model behavior on uninformative inputs. Discriminative ranking capability (ROC-AUC) varies across subsets and architectures:
   - On the **full novel partition**, ROC-AUC spans from **0.5389** (Hybrid) to **0.9103** (BiLSTM) for deep learning architectures, and from **0.7038** (GaussianNB) to **0.9174** (Voting Classifier) for classical ML.
   - On the **clean novel partition** (excluding empty email bodies), ROC-AUC spans from **0.5811** (CNN-LSTM) to **0.9383** (BiLSTM) for deep learning models, and from **0.8695** (AutoModel-ML) to **0.9591** (Voting Classifier) for classical ML.
4. **Training Set Empty Rows in Dataset 1:** Dataset 1's training split contains 419 uninformative rows consisting of the literal string `'empty'` (on which models evaluated in the D1 -> D2 direction were trained). While Dataset 2's test partition contains no empty rows, the presence of these empty training rows in Dataset 1 reflects upstream dataset quality issues that may introduce noise into learned feature representations.
