"""
fvi_model.py — Forest Vitality Index (FVI), health labels, and ML helpers.

Implements the prototype composite index, deterministic health classes,
RandomForestClassifier training on synthetic data, and a simple temporal extrapolation
for a 6-month outlook chart.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from utils import augment_ml_dataset, generate_monthly_indicators, normalize_minmax


# ---------------------------------------------------------------------------
# FVI weights (must match specification)
# FVI = 0.4*NDVI + 0.3*(1 - LST_norm) + 0.2*Entropy + 0.1*Phenology
# ---------------------------------------------------------------------------
W_NDVI = 0.4
W_LST = 0.3
W_ENTROPY = 0.2
W_PHENOLOGY = 0.1

# Ordinal mapping for ordered degradation (used for future trend simulation)
CLASS_ORDER = ["Healthy", "Mildly Degraded", "Moderately Degraded", "Severely Degraded"]


def lst_normalized_series(lst_celsius: np.ndarray | pd.Series) -> np.ndarray:
    """
    Normalize LST over the 12-month window to [0,1]. Higher = hotter = more thermal stress
    in this prototype, so (1 - LST_norm) rewards cooler conditions in the FVI.
    """
    v = np.asarray(lst_celsius, dtype=float)
    return normalize_minmax(v)


def compute_fvi_row(ndvi: float, lst_norm: float, entropy: float, phenology: float) -> float:
    """Apply the weighted FVI formula for one timestep."""
    return float(
        W_NDVI * ndvi
        + W_LST * (1.0 - lst_norm)
        + W_ENTROPY * entropy
        + W_PHENOLOGY * phenology
    )


def compute_fvi_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lst_normalized and fvi columns to a monthly indicator dataframe.
    Vectorized for clarity and speed (same formula as compute_fvi_row).
    """
    out = df.copy()
    lst_n = lst_normalized_series(out["lst_c"])
    out["lst_normalized"] = lst_n
    ndvi = out["ndvi"].to_numpy(dtype=float, copy=False)
    ent = out["spectral_entropy"].to_numpy(dtype=float, copy=False)
    pheno = out["phenology_score"].to_numpy(dtype=float, copy=False)
    out["fvi"] = (
        W_NDVI * ndvi + W_LST * (1.0 - lst_n) + W_ENTROPY * ent + W_PHENOLOGY * pheno
    ).astype(float)
    return out


def classify_fvi(fvi: float) -> str:
    """
    Map continuous FVI to discrete forest health labels (research-style thresholds on 0–1 scale).
    """
    if fvi >= 0.72:
        return "Healthy"
    if fvi >= 0.58:
        return "Mildly Degraded"
    if fvi >= 0.42:
        return "Moderately Degraded"
    return "Severely Degraded"


def classify_series(fvi_values: np.ndarray | pd.Series) -> list[str]:
    return [classify_fvi(float(x)) for x in np.asarray(fvi_values)]


def build_training_frame(region: str, year: int) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Build X (features) and y (class labels) for sklearn from simulated environmental rows.
    Labels are derived from FVI thresholds for self-consistent supervision.
    """
    base = compute_fvi_dataframe(generate_monthly_indicators(region, year))
    aug = augment_ml_dataset(base, n_extra=480, seed=7)
    aug["lst_normalized"] = lst_normalized_series(aug["lst_c"])
    ln = aug["lst_normalized"].to_numpy(dtype=float, copy=False)
    aug["fvi"] = (
        W_NDVI * aug["ndvi"].to_numpy(dtype=float, copy=False)
        + W_LST * (1.0 - ln)
        + W_ENTROPY * aug["spectral_entropy"].to_numpy(dtype=float, copy=False)
        + W_PHENOLOGY * aug["phenology_score"].to_numpy(dtype=float, copy=False)
    ).astype(float)
    aug["health_class"] = classify_series(aug["fvi"])
    feature_cols = ["ndvi", "lst_c", "spectral_entropy", "phenology_score"]
    # Plain NumPy arrays — avoids PyArrow-backed columns in newer pandas breaking sklearn indexing.
    X = aug[feature_cols].to_numpy(dtype=np.float64, copy=False)
    y = np.asarray(aug["health_class"].tolist(), dtype=object)
    return aug, X, y


def train_random_forest_classifier(
    X: np.ndarray, y: np.ndarray, random_state: int = 42
) -> Tuple[RandomForestClassifier, dict]:
    """
    Train RandomForestClassifier on synthetic X/y; return model and quick metrics dict.
    """
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=random_state, stratify=y
        )
    except ValueError:
        # Fallback if a class is too rare for stratified split on tiny panels
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=random_state
        )
    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {"accuracy": float(accuracy_score(y_test, y_pred))}
    return model, metrics


def predict_current_health(
    model: RandomForestClassifier, latest_row: pd.Series
) -> Tuple[str, np.ndarray, list[str]]:
    """
    Predict degradation category for the latest month using trained RF.
    Returns predicted label, class probability vector, and class name order from the model.
    """
    feature_cols = ["ndvi", "lst_c", "spectral_entropy", "phenology_score"]
    # Shape (1, n_features) for sklearn — build in two steps to keep brackets unambiguous.
    feature_vector = [float(latest_row[c]) for c in feature_cols]
    row = np.array([feature_vector], dtype=float)
    probs = model.predict_proba(row)[0]
    classes = list(model.classes_)
    label = str(model.predict(row)[0])
    return label, probs, classes


def simulate_future_fvi(monthly_df: pd.DataFrame, horizon_months: int = 6) -> pd.DataFrame:
    """
    Simple temporal projection: linear extrapolation on monthly FVI, blended toward the
    annual mean so values stay plausible. This is a *prototype* outlook, not a physical forecast.
    """
    m = monthly_df["month"].values.astype(float)
    fvi = monthly_df["fvi"].values.astype(float)
    coeffs = np.polyfit(m, fvi, deg=1)
    last_m = float(m[-1])
    future_m = last_m + np.arange(1, horizon_months + 1, dtype=float)
    raw = np.polyval(coeffs, future_m)
    mean_fvi = float(np.mean(fvi))
    blend = 0.62 * raw + 0.38 * mean_fvi
    forecast = np.clip(blend, 0.05, 0.98)
    return pd.DataFrame(
        {
            "month_ahead": np.arange(1, horizon_months + 1),
            "step_label": [f"M+{i}" for i in range(1, horizon_months + 1)],
            "fvi_forecast": forecast.astype(float),
        }
    )


def class_to_score(label: str) -> float:
    """Map label to ordinal 0..3 for compact trend visualization."""
    return float(CLASS_ORDER.index(label)) if label in CLASS_ORDER else 1.5
