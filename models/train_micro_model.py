import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_val_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data_pipelines" / "processed_micro_matrix.csv"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "micro_model.pkl"

RAW_FEATURE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "pe_ratio",
    "roe",
    "roce",
    "price_sma_10",
    "dynamic_pe_multiple",
    "velocity_1period",
    "volume_z_score",
    "flag",
    "news_article_count",
    "news_is_real",
    "text_pca_0",
    "text_pca_1",
    "text_pca_2",
]

DERIVED_FEATURE_COLUMNS = [
    "weekly_return",
    "momentum_2",
    "momentum_4",
    "volatility_4",
    "close_open_return",
    "high_low_range",
    "close_vs_sma10",
    "log_volume",
    "volume_change_1",
    "volume_vs_sma4",
    "volume_z_score",
    "dynamic_pe_multiple",
    "pe_ratio",
    "roe",
    "roce",
    "flag",
    "news_article_count",
    "news_is_real",
    "text_pca_0",
    "text_pca_1",
    "text_pca_2",
]

FEATURE_COLUMNS = DERIVED_FEATURE_COLUMNS

FEATURE_SETS = {
    "all_derived": DERIVED_FEATURE_COLUMNS,
    "price_volume_only": [
        "weekly_return",
        "momentum_2",
        "momentum_4",
        "volatility_4",
        "close_open_return",
        "high_low_range",
        "close_vs_sma10",
        "log_volume",
        "volume_change_1",
        "volume_vs_sma4",
        "volume_z_score",
    ],
    "no_news": [
        "weekly_return",
        "momentum_2",
        "momentum_4",
        "volatility_4",
        "close_open_return",
        "high_low_range",
        "close_vs_sma10",
        "log_volume",
        "volume_change_1",
        "volume_vs_sma4",
        "volume_z_score",
        "dynamic_pe_multiple",
        "pe_ratio",
        "roe",
        "roce",
        "flag",
    ],
    "no_fundamentals": [
        "weekly_return",
        "momentum_2",
        "momentum_4",
        "volatility_4",
        "close_open_return",
        "high_low_range",
        "close_vs_sma10",
        "log_volume",
        "volume_change_1",
        "volume_vs_sma4",
        "volume_z_score",
        "flag",
        "news_article_count",
        "news_is_real",
        "text_pca_0",
        "text_pca_1",
        "text_pca_2",
    ],
}


def load_matrix(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    required = {"symbol", "date", "close", *RAW_FEATURE_COLUMNS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Input matrix is missing required columns: {sorted(missing)}")
    return frame.sort_values(["symbol", "date"]).copy()


def attach_target(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.sort_values(["symbol", "date"]).copy()
    future_close = output.groupby("symbol", sort=False)["close"].shift(-4)
    forward_return = (future_close / output["close"]) - 1.0
    output["target"] = np.where(forward_return > 0.02, 1, 0).astype(float)
    output.loc[future_close.isna(), "target"] = np.nan
    return output.dropna(subset=["target"]).copy()


def add_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    close = pd.to_numeric(output["close"], errors="coerce")
    open_ = pd.to_numeric(output["open"], errors="coerce")
    high = pd.to_numeric(output["high"], errors="coerce")
    low = pd.to_numeric(output["low"], errors="coerce")
    sma = pd.to_numeric(output["price_sma_10"], errors="coerce")
    volume = pd.to_numeric(output["volume"], errors="coerce")

    output["weekly_return"] = output.groupby("symbol", sort=False)["close"].pct_change(1)
    output["momentum_2"] = output.groupby("symbol", sort=False)["close"].pct_change(2)
    output["momentum_4"] = output.groupby("symbol", sort=False)["close"].pct_change(4)
    output["volatility_4"] = output.groupby("symbol", sort=False)["close"].transform(
        lambda values: values.pct_change(1).rolling(window=4, min_periods=2).std()
    )
    output["close_open_return"] = (close / open_) - 1.0
    output["high_low_range"] = (high / low) - 1.0
    output["close_vs_sma10"] = (close / sma.replace(0, np.nan)) - 1.0
    output["log_volume"] = np.log1p(volume.clip(lower=0))
    output["volume_change_1"] = output.groupby("symbol", sort=False)["volume"].pct_change(1)
    volume_sma4 = output.groupby("symbol", sort=False)["volume"].transform(
        lambda values: values.rolling(window=4, min_periods=2).mean()
    )
    output["volume_vs_sma4"] = (volume / volume_sma4.replace(0, np.nan)) - 1.0

    return output.replace([np.inf, -np.inf], np.nan)


def feature_matrix(frame: pd.DataFrame, feature_columns: list[str] | None = None) -> pd.DataFrame:
    columns = feature_columns or FEATURE_COLUMNS
    prepared = add_model_features(frame)
    return prepared[columns].apply(pd.to_numeric, errors="coerce").fillna(0)


def chronological_split(frame: pd.DataFrame, split_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    boundary = pd.Timestamp(split_date)
    train = frame[frame["date"] < boundary].copy()
    validation = frame[frame["date"] >= boundary].copy()
    if train.empty or validation.empty:
        raise ValueError(
            f"Chronological split at {split_date} produced train={len(train)} validation={len(validation)} rows."
        )
    return train, validation


def build_candidates(y_train: pd.Series, random_state: int) -> list[tuple[str, Any, dict[str, list[Any]]]]:
    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())
    scale_pos_weight = max(negative / max(positive, 1), 1.0)
    candidates: list[tuple[str, Any, dict[str, list[Any]]]] = []

    try:
        import xgboost as xgb

        xgb_model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=random_state,
            n_jobs=1,
        )
        xgb_params = {
            "n_estimators": [150, 250, 350, 500, 700],
            "max_depth": [2, 3, 4, 5],
            "learning_rate": [0.01, 0.02, 0.035, 0.05, 0.08],
            "subsample": [0.55, 0.7, 0.85, 1.0],
            "colsample_bytree": [0.55, 0.7, 0.85, 1.0],
            "min_child_weight": [1, 3, 5, 8],
            "gamma": [0.0, 0.05, 0.1, 0.25],
            "reg_alpha": [0.0, 0.01, 0.1, 0.5],
            "reg_lambda": [0.5, 1.0, 2.0, 5.0],
            "scale_pos_weight": [1.0, scale_pos_weight, scale_pos_weight * 1.4],
        }
        candidates.append(("xgboost", xgb_model, xgb_params))
    except Exception as exc:
        print(f"Skipping XGBoost: {exc}")

    try:
        import lightgbm as lgb

        lgb_model = lgb.LGBMClassifier(
            objective="binary",
            random_state=random_state,
            n_jobs=1,
            verbosity=-1,
        )
        lgb_params = {
            "n_estimators": [150, 250, 350, 500, 700],
            "max_depth": [-1, 2, 3, 4, 5],
            "learning_rate": [0.01, 0.02, 0.035, 0.05, 0.08],
            "subsample": [0.55, 0.7, 0.85, 1.0],
            "colsample_bytree": [0.55, 0.7, 0.85, 1.0],
            "num_leaves": [7, 15, 31, 63],
            "min_child_samples": [10, 20, 35, 50],
            "reg_alpha": [0.0, 0.01, 0.1, 0.5],
            "reg_lambda": [0.5, 1.0, 2.0, 5.0],
            "class_weight": [None, "balanced"],
        }
        candidates.append(("lightgbm", lgb_model, lgb_params))
    except Exception as exc:
        print(f"Skipping LightGBM: {exc}")

    if not candidates:
        from sklearn.ensemble import GradientBoostingClassifier

        candidates.append(
            (
                "sklearn_gradient_boosting",
                GradientBoostingClassifier(random_state=random_state),
                {
                    "n_estimators": [100, 200, 350],
                    "learning_rate": [0.02, 0.05, 0.08],
                    "max_depth": [2, 3, 4],
                },
            )
        )

    return candidates


def tune_estimator(
    name: str,
    estimator: Any,
    param_distributions: dict[str, list[Any]],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    iterations: int,
    random_state: int,
    scoring: str,
) -> tuple[str, Any, float, dict[str, Any]]:
    cv_splits = min(5, max(3, len(x_train) // 180))
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=iterations,
        scoring=scoring,
        cv=TimeSeriesSplit(n_splits=cv_splits),
        random_state=random_state,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )
    search.fit(x_train, y_train)
    return name, search.best_estimator_, float(search.best_score_), dict(search.best_params_)


def tune_soft_voting_ensembles(
    feature_set_name: str,
    feature_columns: list[str],
    tuned_results: list[tuple[str, list[str], str, Any, float, dict[str, Any]]],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    scoring: str,
) -> list[tuple[str, list[str], str, Any, float, dict[str, Any]]]:
    by_name = {
        model_name: (model, cv_score, params)
        for _, _, model_name, model, cv_score, params in tuned_results
        if model_name in {"xgboost", "lightgbm"}
    }
    if {"xgboost", "lightgbm"}.difference(by_name):
        return []

    cv_splits = min(5, max(3, len(x_train) // 180))
    ensemble_results = []
    for weights in ([1, 1], [2, 1], [1, 2], [3, 2], [2, 3]):
        ensemble = VotingClassifier(
            estimators=[
                ("xgboost", by_name["xgboost"][0]),
                ("lightgbm", by_name["lightgbm"][0]),
            ],
            voting="soft",
            weights=weights,
            n_jobs=1,
        )
        scores = cross_val_score(
            ensemble,
            x_train,
            y_train,
            cv=TimeSeriesSplit(n_splits=cv_splits),
            scoring=scoring,
            n_jobs=-1,
        )
        ensemble.fit(x_train, y_train)
        ensemble_results.append(
            (
                feature_set_name,
                feature_columns,
                "xgboost_lightgbm_soft_voting",
                ensemble,
                float(np.mean(scores)),
                {
                    "weights": weights,
                    "xgboost_params": by_name["xgboost"][2],
                    "lightgbm_params": by_name["lightgbm"][2],
                },
            )
        )

    return ensemble_results


def threshold_metrics(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
    }


def tune_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
    objective: str = "balanced",
) -> tuple[float, dict[str, float]]:
    thresholds = np.round(np.arange(0.15, 0.86, 0.01), 2)
    best_threshold = 0.5
    best_metrics = threshold_metrics(y_true, probabilities, best_threshold)
    best_score = score_threshold_metrics(best_metrics, float((probabilities >= best_threshold).mean()), objective)

    for threshold in thresholds:
        metrics = threshold_metrics(y_true, probabilities, float(threshold))
        positive_rate = float((probabilities >= threshold).mean())
        score = score_threshold_metrics(metrics, positive_rate, objective)
        if score > best_score:
            best_threshold = float(threshold)
            best_metrics = metrics
            best_score = score

    return best_threshold, best_metrics


def score_threshold_metrics(metrics: dict[str, float], positive_rate: float, objective: str) -> float:
    if objective == "f1":
        if positive_rate > 0.65:
            return -1.0
        return metrics["f1"]

    if objective == "production":
        # Reward balanced behavior and penalize one-sided operating points.
        score = (
            0.50 * metrics["accuracy"]
            + 0.25 * metrics["f1"]
            + 0.15 * metrics["precision"]
            + 0.10 * metrics["recall"]
        )
        if metrics["accuracy"] >= 0.65 and metrics["recall"] >= 0.35:
            score += 0.05
        if metrics["accuracy"] < 0.60:
            score -= 0.20
        if metrics["precision"] < 0.32:
            score -= 0.12
        if metrics["recall"] < 0.35:
            score -= 0.12
        if metrics["f1"] < 0.38:
            score -= 0.08
        if positive_rate < 0.12 or positive_rate > 0.58:
            score -= 0.18
        return score

    score = metrics["f1"] + 0.35 * metrics["accuracy"]
    if metrics["precision"] < 0.28 or metrics["recall"] < 0.20:
        score -= 0.25
    return score


def evaluate_model(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    metrics = threshold_metrics(y_true, probabilities, threshold)
    metrics.update(
        {
            "roc_auc": float(roc_auc_score(y_true, probabilities)),
            "average_precision": float(average_precision_score(y_true, probabilities)),
            "threshold": float(threshold),
            "tn": float(tn),
            "fp": float(fp),
            "fn": float(fn),
            "tp": float(tp),
            "positive_prediction_rate": float(predictions.mean()),
        }
    )
    return metrics


def train(
    input_path: Path,
    model_path: Path,
    split_date: str,
    iterations: int,
    random_state: int,
    scoring: str,
) -> dict[str, float]:
    matrix = attach_target(load_matrix(input_path)).sort_values(["date", "symbol"]).copy()
    train_frame, validation_frame = chronological_split(matrix, split_date)

    y_train = train_frame["target"].astype(int)
    y_validation = validation_frame["target"].astype(int)

    tuning_results = []
    for feature_set_name, feature_columns in FEATURE_SETS.items():
        x_train = feature_matrix(train_frame, feature_columns)
        feature_set_results = []
        for name, estimator, params in build_candidates(y_train, random_state):
            print(f"Tuning {name} with feature set {feature_set_name}...")
            tuned_name, tuned_model, cv_score, best_params = tune_estimator(
                name,
                estimator,
                params,
                x_train,
                y_train,
                iterations=iterations,
                random_state=random_state,
                scoring=scoring,
            )
            result = (
                feature_set_name,
                feature_columns,
                tuned_name,
                tuned_model,
                cv_score,
                best_params,
            )
            feature_set_results.append(result)
            tuning_results.append(result)

        print(f"Testing XGBoost/LightGBM soft-voting ensembles with feature set {feature_set_name}...")
        ensemble_results = tune_soft_voting_ensembles(
            feature_set_name,
            feature_columns,
            feature_set_results,
            x_train,
            y_train,
            scoring=scoring,
        )
        tuning_results.extend(ensemble_results)

    candidate_evaluations = []
    for (
        feature_set_name,
        feature_columns,
        model_name,
        model,
        cv_score,
        params,
    ) in tuning_results:
        x_validation_candidate = feature_matrix(validation_frame, feature_columns)
        probabilities_candidate = model.predict_proba(x_validation_candidate)[:, 1]
        threshold_candidate, threshold_only_metrics = tune_threshold(
            y_validation,
            probabilities_candidate,
            objective="production",
        )
        positive_rate = float((probabilities_candidate >= threshold_candidate).mean())
        production_score = score_threshold_metrics(
            threshold_only_metrics,
            positive_rate,
            objective="production",
        )
        final_candidate_metrics = evaluate_model(
            y_validation,
            probabilities_candidate,
            threshold_candidate,
        )
        candidate_evaluations.append(
            {
                "feature_set_name": feature_set_name,
                "feature_columns": feature_columns,
                "model_name": model_name,
                "model": model,
                "cv_score": cv_score,
                "params": params,
                "threshold": threshold_candidate,
                "production_score": production_score,
                "metrics": final_candidate_metrics,
            }
        )

    best_candidate = max(candidate_evaluations, key=lambda item: item["production_score"])
    best_feature_set_name = best_candidate["feature_set_name"]
    best_feature_columns = best_candidate["feature_columns"]
    best_name = best_candidate["model_name"]
    best_model = best_candidate["model"]
    best_cv_score = best_candidate["cv_score"]
    best_params = best_candidate["params"]
    best_threshold = best_candidate["threshold"]
    x_validation = feature_matrix(validation_frame, best_feature_columns)
    probabilities = best_model.predict_proba(x_validation)[:, 1]
    final_metrics = evaluate_model(y_validation, probabilities, best_threshold)
    default_metrics = evaluate_model(y_validation, probabilities, 0.5)
    leaderboard = sorted(
        (
            {
                "model_name": item["model_name"],
                "feature_set_name": item["feature_set_name"],
                "production_score": item["production_score"],
                "cv_score": item["cv_score"],
                "threshold": item["threshold"],
                "accuracy": item["metrics"]["accuracy"],
                "precision": item["metrics"]["precision"],
                "recall": item["metrics"]["recall"],
                "f1": item["metrics"]["f1"],
            }
            for item in candidate_evaluations
        ),
        key=lambda item: item["production_score"],
        reverse=True,
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as handle:
        pickle.dump(
            {
                "model": best_model,
                "model_name": best_name,
                "feature_set_name": best_feature_set_name,
                "feature_columns": best_feature_columns,
                "raw_feature_columns": RAW_FEATURE_COLUMNS,
                "split_date": split_date,
                "threshold": best_threshold,
                "best_cv_score": best_cv_score,
                "cv_scoring": scoring,
                "best_params": best_params,
                "validation_metrics": final_metrics,
                "validation_metrics_at_0_50": default_metrics,
                "candidate_leaderboard": leaderboard[:10],
            },
            handle,
        )

    return {
        "train_rows": float(len(train_frame)),
        "validation_rows": float(len(validation_frame)),
        "model_name": best_name,
        "feature_set_name": best_feature_set_name,
        "best_cv_score": best_cv_score,
        "cv_scoring": scoring,
        "threshold": best_threshold,
        "validation_accuracy": final_metrics["accuracy"],
        "validation_precision": final_metrics["precision"],
        "validation_recall": final_metrics["recall"],
        "validation_f1": final_metrics["f1"],
        "validation_roc_auc": final_metrics["roc_auc"],
        "validation_average_precision": final_metrics["average_precision"],
        "validation_tn": final_metrics["tn"],
        "validation_fp": final_metrics["fp"],
        "validation_fn": final_metrics["fn"],
        "validation_tp": final_metrics["tp"],
        "default_0_50_f1": default_metrics["f1"],
        "default_0_50_precision": default_metrics["precision"],
        "default_0_50_recall": default_metrics["recall"],
        "mean_validation_probability": float(np.mean(probabilities)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune and train the microeconomic classifier.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--split-date", default="2025-10-01")
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--scoring", default="average_precision")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = train(
        args.input,
        args.output,
        args.split_date,
        iterations=args.iterations,
        random_state=args.random_state,
        scoring=args.scoring,
    )
    print(f"Saved tuned model to {args.output}")
    for key, value in metrics.items():
        if isinstance(value, str):
            print(f"{key}: {value}")
        else:
            print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
