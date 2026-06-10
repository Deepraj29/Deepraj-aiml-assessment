"""
Train lead conversion models: full features, then top-K retrain with comparison.
"""

import json
import logging

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    FEATURE_IMPORTANCE_PATH,
    LOGISTIC_MAX_ITER,
    METRICS_PATH,
    MODEL_PATH,
    OUTPUT_DIR,
    PLOT_DPI,
    RANDOM_STATE,
    RF_MAX_DEPTH,
    RF_N_ESTIMATORS,
    TEST_SIZE,
    TOP_FEATURES_PATH,
    TOP_IMPORTANCE_PLOT_COUNT,
    TOP_K_FEATURES,
    XGB_LEARNING_RATE,
    XGB_MAX_DEPTH,
    XGB_N_ESTIMATORS,
)
from utils import (
    apply_label_encoders,
    build_lead_features,
    fit_label_encoders,
    get_model_frame,
    load_data,
    preprocess_data,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """Compute classification metrics."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "auc_roc": round(float(roc_auc_score(y_true, y_proba)), 4),
    }


def build_models(scale_pos_weight: float) -> dict:
    """Return configured model instances for comparison."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=LOGISTIC_MAX_ITER,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "xgboost": xgb.XGBClassifier(
            n_estimators=XGB_N_ESTIMATORS,
            max_depth=XGB_MAX_DEPTH,
            learning_rate=XGB_LEARNING_RATE,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
    }


def train_all_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scaler: StandardScaler,
    scale_pos_weight: float,
) -> tuple[dict, dict]:
    """Train LR, RF, XGBoost and return metrics plus fitted models."""
    results = {}
    fitted = {}
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    for name, model in build_models(scale_pos_weight).items():
        if name == "logistic_regression":
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]

        metrics = evaluate_model(y_test.values, y_pred, y_proba)
        results[name] = metrics
        fitted[name] = model

        logger.info(
            "%s — Accuracy: %.4f, F1: %.4f, AUC: %.4f",
            name, metrics["accuracy"], metrics["f1"], metrics["auc_roc"],
        )

    return results, fitted


def select_top_features(
    model: RandomForestClassifier,
    feature_names: list[str],
    top_k: int,
) -> tuple[list[str], list[float]]:
    """Select top-K features by Random Forest importance."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_k]
    selected = [feature_names[i] for i in indices]
    scores = [float(importances[i]) for i in indices]
    return selected, scores


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    title: str,
    path,
) -> None:
    """Save horizontal bar chart of feature importances."""
    indices = np.argsort(importances)[-TOP_IMPORTANCE_PLOT_COUNT:]
    plt.figure(figsize=(10, 6))
    plt.barh(
        [feature_names[i] for i in indices],
        importances[indices],
        color="steelblue",
    )
    plt.xlabel("Importance")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=PLOT_DPI)
    plt.close()


def train_models() -> dict:
    """Run two-phase training: all features, then top-K subset."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    leads, interactions = load_data()
    leads, interactions = preprocess_data(leads, interactions)

    features = build_lead_features(leads, interactions)
    X, y, feature_cols = get_model_frame(features)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    encoders = fit_label_encoders(X_train)
    X_train_enc = apply_label_encoders(X_train, encoders)
    X_test_enc = apply_label_encoders(X_test, encoders)

    scaler = StandardScaler()
    scaler.fit(X_train_enc)

    scale_pos = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)

    logger.info("=== Phase 1: All %d features ===", len(feature_cols))
    full_results, full_models = train_all_models(
        X_train_enc, X_test_enc, y_train, y_test, scaler, scale_pos
    )

    # Use RF feature importances to rank and select top-K inputs for phase 2.
    selector = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    selector.fit(X_train_enc, y_train)

    plot_feature_importance(
        feature_cols,
        selector.feature_importances_,
        "Feature Importances — Full Model (Random Forest)",
        FEATURE_IMPORTANCE_PATH,
    )

    top_features, top_scores = select_top_features(selector, feature_cols, TOP_K_FEATURES)
    logger.info("Top %d features: %s", TOP_K_FEATURES, top_features)

    with open(TOP_FEATURES_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"top_features": top_features, "importance_scores": top_scores},
            f,
            indent=2,
        )

    X_train_top = X_train_enc[top_features]
    X_test_top = X_test_enc[top_features]
    scaler_top = StandardScaler()
    scaler_top.fit(X_train_top)

    logger.info("=== Phase 2: Top %d features ===", TOP_K_FEATURES)
    top_results, top_models = train_all_models(
        X_train_top, X_test_top, y_train, y_test, scaler_top, scale_pos
    )

    comparison = {}
    for name in full_results:
        comparison[name] = {
            "full_features": full_results[name],
            "top_8_features": top_results[name],
            "accuracy_delta": round(
                top_results[name]["accuracy"] - full_results[name]["accuracy"], 4
            ),
            "f1_delta": round(
                top_results[name]["f1"] - full_results[name]["f1"], 4
            ),
        }

    best_top = max(top_results, key=lambda k: top_results[k]["f1"])

    # Always deploy the top-K feature model per requirements.
    final_name = best_top
    final_model = top_models[best_top]
    final_scaler = scaler_top
    final_columns = top_features
    final_metrics = top_results[best_top]
    training_phase = "top_8_features"

    plot_feature_importance(
        top_features,
        top_models["random_forest"].feature_importances_,
        f"Feature Importances — Top {TOP_K_FEATURES} (Random Forest)",
        FEATURE_IMPORTANCE_PATH,
    )

    output_metrics = {
        "best_model": final_name,
        "training_phase": training_phase,
        "feature_count": len(final_columns),
        "selected_features": final_columns,
        **final_metrics,
        "phase_1_full_features": {
            "feature_count": len(feature_cols),
            "models": full_results,
        },
        "phase_2_top_8_features": {
            "selected_features": top_features,
            "importance_scores": dict(zip(top_features, top_scores)),
            "models": top_results,
        },
        "comparison": comparison,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(output_metrics, f, indent=2)

    artifact = {
        "model": final_model,
        "model_name": final_name,
        "scaler": final_scaler,
        "feature_columns": final_columns,
        "uses_scaling": final_name == "logistic_regression",
        "training_phase": training_phase,
    }
    joblib.dump(artifact, MODEL_PATH)

    logger.info("Best model: %s (%s)", final_name, training_phase)
    logger.info(
        "Final — Accuracy: %.4f, F1: %.4f",
        final_metrics["accuracy"], final_metrics["f1"],
    )
    logger.info("Saved model to %s", MODEL_PATH)
    logger.info("Saved metrics to %s", METRICS_PATH)

    return output_metrics


if __name__ == "__main__":
    train_models()
