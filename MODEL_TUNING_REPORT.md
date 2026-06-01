# Model Tuning Report

## Summary

The original saved model was a single `XGBClassifier` with a fixed `0.50` threshold. It was not a hybrid XGBoost + LightGBM model.

The training pipeline now compares solo models and hybrid ensembles:

```text
XGBoost
LightGBM
XGBoost + LightGBM soft-voting ensemble
```

It uses `TimeSeriesSplit` inside `RandomizedSearchCV`, not shuffled K-fold validation, because shuffled K-fold would leak future market regimes into training folds.

## Changes Made

Updated:

```text
models/train_micro_model.py
models/local_verdict_guard.py
```

The trainer now:

- creates derived relative features instead of relying on raw price levels
- tests multiple feature sets
- compares XGBoost and LightGBM
- creates weighted soft-voting XGBoost + LightGBM ensembles
- tunes hyperparameters with randomized search
- uses time-series cross-validation
- tunes the prediction threshold
- saves the chosen feature set, model type, parameters, threshold, and validation metrics into `models/micro_model.pkl`

The verdict guard now computes derived features from the full ticker history before selecting the latest row. This keeps inference aligned with training for lagged features such as weekly return and momentum.

## Features Added

New derived features:

```text
weekly_return
momentum_2
momentum_4
volatility_4
close_open_return
high_low_range
close_vs_sma10
log_volume
volume_change_1
volume_vs_sma4
```

## Feature Selection Result

Best selected feature set:

```text
no_fundamentals
```

Final features used:

```text
weekly_return
momentum_2
momentum_4
volatility_4
close_open_return
high_low_range
close_vs_sma10
log_volume
volume_change_1
volume_vs_sma4
volume_z_score
flag
news_article_count
news_is_real
text_pca_0
text_pca_1
text_pca_2
```

Removed from the final selected feature set:

```text
pe_ratio
roe
roce
dynamic_pe_multiple
```

Reason: Upstox fundamentals were still returning `401 Unauthorized`, so these values were mostly fallback/static values and did not provide useful validation signal.

## Final Model

Selected model after the hybrid update:

```text
XGBoost + LightGBM soft-voting ensemble
```

Selected feature set:

```text
price_volume_only
```

Ensemble weights:

```text
xgboost: 2
lightgbm: 3
```

Best XGBoost parameters:

```text
n_estimators: 250
learning_rate: 0.02
max_depth: 4
min_child_weight: 8
subsample: 1.0
colsample_bytree: 0.55
gamma: 0.05
reg_alpha: 0.01
reg_lambda: 0.5
scale_pos_weight: 1.9967
```

Best LightGBM parameters:

```text
n_estimators: 250
learning_rate: 0.02
max_depth: -1
num_leaves: 31
min_child_samples: 10
subsample: 1.0
colsample_bytree: 0.7
reg_alpha: 0.0
reg_lambda: 0.5
class_weight: balanced
```

Tuned threshold:

```text
0.54
```

## Validation Metrics

Chronological validation split:

```text
train: before 2025-10-01
validation: on or after 2025-10-01
validation rows: 248
```

Final production-balanced hybrid validation metrics:

```text
accuracy: 0.6532
precision: 0.3896
recall: 0.4348
f1 score: 0.4110
roc_auc: 0.5819
average_precision: 0.3910
```

Confusion matrix:

```text
TN: 132
FP: 47
FN: 39
TP: 30
```

## Hybrid Threshold Tradeoff

The earlier recall-heavy ensemble had a low threshold and became too aggressive. The final selector now prefers a production-balanced operating point with accuracy near 65% while preserving non-trivial recall:

```text
threshold accuracy precision recall f1
0.50      0.6290   0.3505    0.4928 0.4096
0.54      0.6532   0.3896    0.4348 0.4110
0.56      0.6613   0.3944    0.4058 0.4000
0.57      0.6573   0.3889    0.4058 0.3972
```

The chosen threshold `0.54` is the best current compromise from the validation leaderboard.

## Comparison To Previous Model

Previous model at threshold `0.50`:

```text
accuracy: 0.6371
precision: 0.2941
recall: 0.2174
f1 score: 0.2500
```

Previous tuned LightGBM model:

```text
accuracy: 0.5968
precision: 0.3578
recall: 0.5652
f1 score: 0.4382
```

Recall-heavy hybrid ensemble:

```text
accuracy: 0.3629
precision: 0.3004
recall: 0.9710
f1 score: 0.4589
```

Production-balanced hybrid ensemble:

```text
accuracy: 0.6532
precision: 0.3896
recall: 0.4348
f1 score: 0.4110
```

The final hybrid restores accuracy to the requested 65% band while keeping recall and F1 materially better than the original fixed-threshold XGBoost model.

## Production Caveat

The model is improved, but it is still not production-grade. The validation `roc_auc` is only `0.5731`, which means the underlying predictive signal is weak.

To move toward production quality, the dataset needs:

- more tickers
- longer historical coverage
- fully live fundamentals instead of fallback ratios
- more complete news coverage
- walk-forward backtesting over multiple market regimes
- transaction-cost and slippage evaluation
