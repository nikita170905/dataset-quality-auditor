# Phase 1 label-noise benchmark

## Setup

- Embeddings: real `SentenceTransformer` model `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), generated once per clean dataset sample and reused for all noise configurations.
- OOF classifier and folds: same logistic-regression implementation and `C=1.0` as the auditor; 5-fold stratified OOF predictions with `random_state=42`.
- The auditor and Cleanlab are compared using the same five-fold OOF probabilities generated from the same embeddings; Cleanlab receives the same labels and probabilities. Cleanlab's `prune_by_noise_rate` filter ranks the proposed issues by self-confidence.
- Sample size: up to 500 rows per dataset using stratified sampling (`random_state=2025`).
- Noise rates: 0%, 5%, 10%, and 20%. At nonzero rates, the exact rounded percentage of rows is flipped. Random noise chooses a different class uniformly; class-specific noise deterministically maps each sorted class to the next class. Seeds: 13, 37, 42, 73, 101.
- Threshold tuning: maximize mean F1 over all nonzero noise rates, modes, and seeds on the two tuning datasets. Ties prefer a lower clean-data flag share and then the lower threshold. Mean precision excludes runs with no flagged rows, where precision is undefined.
- The production confidence threshold remains `0.25`. The tuned threshold is an offline result only and has **not** been applied.

## Datasets

| Dataset | Role | Rows sampled | Source |
|---|---|---|---|
| airline_tweets | tune | 500 | https://www.kaggle.com/datasets/drnimishadavis/twitter-us-airline-sentiment |
| imdb | tune | 500 | https://ai.stanford.edu/~amaas/data/sentiment/ |
| sms_spam | held out | 500 | https://archive.ics.uci.edu/dataset/228/sms+spam+collection |
| twenty_newsgroups | held out | 500 | https://archive.ics.uci.edu/dataset/113/twenty+newsgroups |

## Threshold tuning data

| confidence_threshold | mean_precision | mean_recall | mean_f1 | mean_clean_flagged_share |
|---|---|---|---|---|
| 0.05 | 1.000 | 0.010 | 0.019 | 0.000 |
| 0.10 | 0.857 | 0.048 | 0.085 | 0.001 |
| 0.15 | 0.695 | 0.110 | 0.160 | 0.010 |
| 0.20 | 0.665 | 0.197 | 0.235 | 0.026 |
| 0.25 | 0.566 | 0.289 | 0.288 | 0.045 |
| 0.30 | 0.467 | 0.387 | 0.335 | 0.071 |
| 0.35 | 0.386 | 0.508 | 0.375 | 0.113 |
| 0.40 | 0.334 | 0.616 | 0.394 | 0.154 |

Best F1 threshold on tuning datasets: **0.40**. This is a benchmark finding, not a production threshold change.

## Held-out evaluation

Rows aggregate all 5 seeds. Aggregate precision excludes runs with no flagged rows, where it is undefined. `clean flagged share` is the share flagged on the same held-out dataset before any labels were flipped. The metrics CSV also includes the 0%-noise scenarios: recall is undefined when there are no injected flips; precision is zero if any rows were flagged, otherwise undefined. F1 is zero when there are false positives but no true positives, and undefined when no rows are flagged.

| dataset | noise_mode | noise_percent | method | confidence_threshold | precision | recall | f1 | flagged_share | clean_flagged_share |
|---|---|---|---|---|---|---|---|---|---|
| sms_spam | class_specific | 5 | auditor | 0.25 | 0.876 | 0.512 | 0.643 | 0.029 | 0.004 |
| sms_spam | class_specific | 5 | auditor | 0.40 | 0.630 | 0.832 | 0.716 | 0.066 | 0.008 |
| sms_spam | class_specific | 5 | cleanlab |  | 0.617 | 0.784 | 0.687 | 0.064 | 0.004 |
| sms_spam | class_specific | 10 | auditor | 0.25 | 0.914 | 0.348 | 0.503 | 0.038 | 0.004 |
| sms_spam | class_specific | 10 | auditor | 0.40 | 0.666 | 0.704 | 0.682 | 0.106 | 0.008 |
| sms_spam | class_specific | 10 | cleanlab |  | 0.489 | 0.752 | 0.590 | 0.156 | 0.004 |
| sms_spam | class_specific | 20 | auditor | 0.25 | 0.894 | 0.100 | 0.179 | 0.023 | 0.004 |
| sms_spam | class_specific | 20 | auditor | 0.40 | 0.669 | 0.544 | 0.600 | 0.163 | 0.008 |
| sms_spam | class_specific | 20 | cleanlab |  | 0.461 | 0.704 | 0.557 | 0.306 | 0.004 |
| sms_spam | random | 5 | auditor | 0.25 | 0.876 | 0.512 | 0.643 | 0.029 | 0.004 |
| sms_spam | random | 5 | auditor | 0.40 | 0.630 | 0.832 | 0.716 | 0.066 | 0.008 |
| sms_spam | random | 5 | cleanlab |  | 0.617 | 0.784 | 0.687 | 0.064 | 0.004 |
| sms_spam | random | 10 | auditor | 0.25 | 0.914 | 0.348 | 0.503 | 0.038 | 0.004 |
| sms_spam | random | 10 | auditor | 0.40 | 0.666 | 0.704 | 0.682 | 0.106 | 0.008 |
| sms_spam | random | 10 | cleanlab |  | 0.489 | 0.752 | 0.590 | 0.156 | 0.004 |
| sms_spam | random | 20 | auditor | 0.25 | 0.894 | 0.100 | 0.179 | 0.023 | 0.004 |
| sms_spam | random | 20 | auditor | 0.40 | 0.669 | 0.544 | 0.600 | 0.163 | 0.008 |
| sms_spam | random | 20 | cleanlab |  | 0.461 | 0.704 | 0.557 | 0.306 | 0.004 |
| twenty_newsgroups | class_specific | 5 | auditor | 0.25 | 0.134 | 0.920 | 0.234 | 0.344 | 0.318 |
| twenty_newsgroups | class_specific | 5 | auditor | 0.40 | 0.134 | 0.920 | 0.233 | 0.344 | 0.318 |
| twenty_newsgroups | class_specific | 5 | cleanlab |  | 0.191 | 0.760 | 0.305 | 0.199 | 0.162 |
| twenty_newsgroups | class_specific | 10 | auditor | 0.25 | 0.240 | 0.916 | 0.380 | 0.382 | 0.318 |
| twenty_newsgroups | class_specific | 10 | auditor | 0.40 | 0.239 | 0.916 | 0.379 | 0.382 | 0.318 |
| twenty_newsgroups | class_specific | 10 | cleanlab |  | 0.326 | 0.804 | 0.464 | 0.246 | 0.162 |
| twenty_newsgroups | class_specific | 20 | auditor | 0.25 | 0.392 | 0.902 | 0.547 | 0.460 | 0.318 |
| twenty_newsgroups | class_specific | 20 | auditor | 0.40 | 0.392 | 0.902 | 0.547 | 0.460 | 0.318 |
| twenty_newsgroups | class_specific | 20 | cleanlab |  | 0.473 | 0.772 | 0.586 | 0.327 | 0.162 |
| twenty_newsgroups | random | 5 | auditor | 0.25 | 0.140 | 0.984 | 0.245 | 0.351 | 0.318 |
| twenty_newsgroups | random | 5 | auditor | 0.40 | 0.140 | 0.984 | 0.245 | 0.352 | 0.318 |
| twenty_newsgroups | random | 5 | cleanlab |  | 0.190 | 0.768 | 0.305 | 0.202 | 0.162 |
| twenty_newsgroups | random | 10 | auditor | 0.25 | 0.259 | 0.996 | 0.411 | 0.386 | 0.318 |
| twenty_newsgroups | random | 10 | auditor | 0.40 | 0.259 | 0.996 | 0.411 | 0.386 | 0.318 |
| twenty_newsgroups | random | 10 | cleanlab |  | 0.356 | 0.852 | 0.501 | 0.241 | 0.162 |
| twenty_newsgroups | random | 20 | auditor | 0.25 | 0.425 | 0.986 | 0.594 | 0.464 | 0.318 |
| twenty_newsgroups | random | 20 | auditor | 0.40 | 0.425 | 0.986 | 0.594 | 0.464 | 0.318 |
| twenty_newsgroups | random | 20 | cleanlab |  | 0.534 | 0.812 | 0.644 | 0.305 | 0.162 |

## Reproducibility artifacts

- `benchmark_metrics.csv`: per-seed precision, recall, F1, flagged share, and clean-data flagged share for every method, threshold, dataset, mode, and rate.
- `flipped_rows.csv`: every flipped sample index, stable source row ID, original label, and injected label. Text content is not copied into the truth file.
- `threshold_tuning.csv`: aggregate threshold selection results.

Default auditor settings were not changed.
