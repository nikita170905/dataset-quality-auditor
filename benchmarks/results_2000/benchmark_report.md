# Phase 1 label-noise benchmark

## Setup

- Embeddings: real `SentenceTransformer` model `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), generated once per clean dataset sample and reused for all noise configurations.
- OOF classifier and folds: same logistic-regression implementation and `C=1.0` as the auditor; 5-fold stratified OOF predictions with `random_state=42`.
- The auditor and Cleanlab are compared using the same five-fold OOF probabilities generated from the same embeddings; Cleanlab receives the same labels and probabilities. Cleanlab's `prune_by_noise_rate` filter ranks the proposed issues by self-confidence.
- Sample size: up to 2,000 rows per dataset using stratified sampling (`random_state=2025`).
- Noise rates: 0%, 5%, 10%, and 20%. At nonzero rates, the exact rounded percentage of rows is flipped. Random noise chooses a different class uniformly; class-specific noise deterministically maps each sorted class to the next class. Seeds: 13, 37, 42, 73, 101.
- Threshold candidates: 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90. Threshold tuning maximizes mean F1 over all nonzero noise rates, modes, and seeds on the two tuning datasets. Ties prefer a lower clean-data flag share and then the lower threshold. Mean precision excludes runs with no flagged rows, where precision is undefined.
- The production confidence threshold remains `0.25`. The tuned threshold is an offline result only and has **not** been applied.

## Datasets

| Dataset | Role | Rows sampled | Source |
|---|---|---|---|
| airline_tweets | tune | 2000 | https://www.kaggle.com/datasets/drnimishadavis/twitter-us-airline-sentiment |
| imdb | tune | 2000 | https://ai.stanford.edu/~amaas/data/sentiment/ |
| sms_spam | held out | 2000 | https://archive.ics.uci.edu/dataset/228/sms+spam+collection |
| twenty_newsgroups | held out | 2000 | https://archive.ics.uci.edu/dataset/113/twenty+newsgroups |

## Threshold tuning data

| confidence_threshold | mean_precision | mean_recall | mean_f1 | mean_clean_flagged_share |
|---|---|---|---|---|
| 0.05 | 0.841 | 0.035 | 0.064 | 0.002 |
| 0.10 | 0.809 | 0.105 | 0.161 | 0.011 |
| 0.15 | 0.716 | 0.208 | 0.272 | 0.024 |
| 0.20 | 0.618 | 0.310 | 0.351 | 0.040 |
| 0.25 | 0.538 | 0.420 | 0.412 | 0.061 |
| 0.30 | 0.464 | 0.524 | 0.441 | 0.093 |
| 0.35 | 0.403 | 0.624 | 0.449 | 0.122 |
| 0.40 | 0.355 | 0.702 | 0.442 | 0.159 |
| 0.45 | 0.315 | 0.762 | 0.426 | 0.191 |
| 0.50 | 0.285 | 0.807 | 0.408 | 0.220 |
| 0.55 | 0.285 | 0.807 | 0.408 | 0.220 |
| 0.60 | 0.285 | 0.807 | 0.408 | 0.220 |
| 0.65 | 0.285 | 0.807 | 0.408 | 0.220 |
| 0.70 | 0.285 | 0.807 | 0.408 | 0.220 |
| 0.75 | 0.285 | 0.807 | 0.408 | 0.220 |
| 0.80 | 0.285 | 0.807 | 0.408 | 0.220 |
| 0.85 | 0.285 | 0.807 | 0.408 | 0.220 |
| 0.90 | 0.285 | 0.807 | 0.408 | 0.220 |

Best F1 threshold on tuning datasets: **0.35**. This is a benchmark finding, not a production threshold change.

## Per-dataset metrics and class-count check

Precision, recall, and F1 aggregate all nonzero rates, noise modes, and seeds for each dataset. Clean-data flag rate is measured on its unflipped scenarios. `per_dataset_best` is diagnostic, including for held-out datasets; it is not an unbiased held-out threshold selection.

| dataset | split | class_count | selection | confidence_threshold | precision | recall | f1 | flagged_share | clean_flagged_share |
|---|---|---|---|---|---|---|---|---|---|
| airline_tweets | tune | 3 | production | 0.25 | 0.420 | 0.565 | 0.461 | 0.140 | 0.087 |
| airline_tweets | tune | 3 | global_tuned | 0.35 | 0.313 | 0.740 | 0.427 | 0.254 | 0.166 |
| airline_tweets | tune | 3 | per_dataset_best | 0.25 | 0.420 | 0.565 | 0.461 | 0.140 | 0.087 |
| airline_tweets | tune | 3 | cleanlab |  | 0.296 | 0.733 | 0.410 | 0.268 | 0.154 |
| imdb | tune | 2 | production | 0.25 | 0.656 | 0.275 | 0.362 | 0.041 | 0.034 |
| imdb | tune | 2 | global_tuned | 0.35 | 0.493 | 0.509 | 0.472 | 0.108 | 0.079 |
| imdb | tune | 2 | per_dataset_best | 0.40 | 0.425 | 0.611 | 0.478 | 0.153 | 0.113 |
| imdb | tune | 2 | cleanlab |  | 0.350 | 0.717 | 0.461 | 0.222 | 0.103 |
| sms_spam | held out | 2 | production | 0.25 | 0.859 | 0.421 | 0.536 | 0.044 | 0.007 |
| sms_spam | held out | 2 | global_tuned | 0.35 | 0.716 | 0.629 | 0.655 | 0.088 | 0.014 |
| sms_spam | held out | 2 | per_dataset_best | 0.40 | 0.629 | 0.724 | 0.664 | 0.120 | 0.018 |
| sms_spam | held out | 2 | cleanlab |  | 0.563 | 0.742 | 0.638 | 0.165 | 0.002 |
| twenty_newsgroups | held out | 20 | production | 0.25 | 0.303 | 0.952 | 0.446 | 0.344 | 0.245 |
| twenty_newsgroups | held out | 20 | global_tuned | 0.35 | 0.293 | 0.960 | 0.435 | 0.360 | 0.266 |
| twenty_newsgroups | held out | 20 | per_dataset_best | 0.05 | 0.695 | 0.626 | 0.637 | 0.093 | 0.025 |
| twenty_newsgroups | held out | 20 | cleanlab |  | 0.368 | 0.815 | 0.493 | 0.242 | 0.146 |

## Held-out evaluation

Rows aggregate all 5 seeds. Aggregate precision excludes runs with no flagged rows, where it is undefined. `clean flagged share` is the share flagged on the same held-out dataset before any labels were flipped. The metrics CSV also includes the 0%-noise scenarios: recall is undefined when there are no injected flips; precision is zero if any rows were flagged, otherwise undefined. F1 is zero when there are false positives but no true positives, and undefined when no rows are flagged.

| dataset | noise_mode | noise_percent | method | confidence_threshold | precision | recall | f1 | flagged_share | clean_flagged_share |
|---|---|---|---|---|---|---|---|---|---|
| sms_spam | class_specific | 5 | auditor | 0.25 | 0.836 | 0.654 | 0.732 | 0.039 | 0.007 |
| sms_spam | class_specific | 5 | auditor | 0.35 | 0.679 | 0.812 | 0.739 | 0.060 | 0.014 |
| sms_spam | class_specific | 5 | cleanlab |  | 0.663 | 0.764 | 0.709 | 0.058 | 0.002 |
| sms_spam | class_specific | 10 | auditor | 0.25 | 0.848 | 0.415 | 0.557 | 0.049 | 0.007 |
| sms_spam | class_specific | 10 | auditor | 0.35 | 0.702 | 0.635 | 0.667 | 0.090 | 0.014 |
| sms_spam | class_specific | 10 | cleanlab |  | 0.539 | 0.719 | 0.616 | 0.133 | 0.002 |
| sms_spam | class_specific | 20 | auditor | 0.25 | 0.892 | 0.195 | 0.319 | 0.044 | 0.007 |
| sms_spam | class_specific | 20 | auditor | 0.35 | 0.765 | 0.441 | 0.559 | 0.115 | 0.014 |
| sms_spam | class_specific | 20 | cleanlab |  | 0.487 | 0.742 | 0.588 | 0.305 | 0.002 |
| sms_spam | random | 5 | auditor | 0.25 | 0.836 | 0.654 | 0.732 | 0.039 | 0.007 |
| sms_spam | random | 5 | auditor | 0.35 | 0.679 | 0.812 | 0.739 | 0.060 | 0.014 |
| sms_spam | random | 5 | cleanlab |  | 0.663 | 0.764 | 0.709 | 0.058 | 0.002 |
| sms_spam | random | 10 | auditor | 0.25 | 0.848 | 0.415 | 0.557 | 0.049 | 0.007 |
| sms_spam | random | 10 | auditor | 0.35 | 0.702 | 0.635 | 0.667 | 0.090 | 0.014 |
| sms_spam | random | 10 | cleanlab |  | 0.539 | 0.719 | 0.616 | 0.133 | 0.002 |
| sms_spam | random | 20 | auditor | 0.25 | 0.892 | 0.195 | 0.319 | 0.044 | 0.007 |
| sms_spam | random | 20 | auditor | 0.35 | 0.765 | 0.441 | 0.559 | 0.115 | 0.014 |
| sms_spam | random | 20 | cleanlab |  | 0.487 | 0.742 | 0.588 | 0.305 | 0.002 |
| twenty_newsgroups | class_specific | 5 | auditor | 0.25 | 0.167 | 0.954 | 0.284 | 0.286 | 0.245 |
| twenty_newsgroups | class_specific | 5 | auditor | 0.35 | 0.157 | 0.964 | 0.271 | 0.306 | 0.267 |
| twenty_newsgroups | class_specific | 5 | cleanlab |  | 0.217 | 0.814 | 0.342 | 0.188 | 0.145 |
| twenty_newsgroups | class_specific | 10 | auditor | 0.25 | 0.279 | 0.919 | 0.429 | 0.329 | 0.245 |
| twenty_newsgroups | class_specific | 10 | auditor | 0.35 | 0.268 | 0.933 | 0.416 | 0.348 | 0.267 |
| twenty_newsgroups | class_specific | 10 | cleanlab |  | 0.351 | 0.830 | 0.493 | 0.237 | 0.145 |
| twenty_newsgroups | class_specific | 20 | auditor | 0.25 | 0.437 | 0.893 | 0.587 | 0.409 | 0.245 |
| twenty_newsgroups | class_specific | 20 | auditor | 0.35 | 0.427 | 0.912 | 0.582 | 0.427 | 0.267 |
| twenty_newsgroups | class_specific | 20 | cleanlab |  | 0.510 | 0.795 | 0.621 | 0.312 | 0.145 |
| twenty_newsgroups | random | 5 | auditor | 0.25 | 0.171 | 0.990 | 0.291 | 0.290 | 0.245 |
| twenty_newsgroups | random | 5 | auditor | 0.35 | 0.160 | 0.992 | 0.276 | 0.309 | 0.267 |
| twenty_newsgroups | random | 5 | cleanlab |  | 0.210 | 0.800 | 0.333 | 0.190 | 0.145 |
| twenty_newsgroups | random | 10 | auditor | 0.25 | 0.292 | 0.978 | 0.450 | 0.335 | 0.245 |
| twenty_newsgroups | random | 10 | auditor | 0.35 | 0.281 | 0.980 | 0.437 | 0.349 | 0.267 |
| twenty_newsgroups | random | 10 | cleanlab |  | 0.354 | 0.813 | 0.493 | 0.230 | 0.145 |
| twenty_newsgroups | random | 20 | auditor | 0.25 | 0.473 | 0.979 | 0.638 | 0.414 | 0.245 |
| twenty_newsgroups | random | 20 | auditor | 0.35 | 0.465 | 0.980 | 0.631 | 0.421 | 0.267 |
| twenty_newsgroups | random | 20 | cleanlab |  | 0.563 | 0.839 | 0.674 | 0.298 | 0.145 |

## Reproducibility artifacts

- `benchmark_metrics.csv`: per-seed precision, recall, F1, flagged share, and clean-data flagged share for every method, threshold, dataset, mode, and rate.
- `flipped_rows.csv`: every flipped sample index, stable source row ID, original label, and injected label. Text content is not copied into the truth file.
- `threshold_tuning.csv`: aggregate threshold selection results.

Default auditor settings were not changed.
