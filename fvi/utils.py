"""
utils.py — Data generation and helpers for FVI Nexus.

This module produces realistic *simulated* monthly environmental indicators
(no live satellite pipeline) so the dashboard can demonstrate workflows end-to-end.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Region metadata: display names and map center [lat, lon] for Folium views.
# ---------------------------------------------------------------------------
FOREST_REGIONS: dict[str, dict[str, Any]] = {
    "Amazon Basin (sample)": {"center": [-5.5, -62.0], "zoom": 5},
    "Congo Rainforest (sample)": {"center": [-1.5, 21.5], "zoom": 5},
    "Southeast Asia (sample)": {"center": [2.5, 112.0], "zoom": 5},
    "Pacific Northwest (sample)": {"center": [47.5, -121.5], "zoom": 6},
    "Scandinavian Boreal (sample)": {"center": [64.0, 16.0], "zoom": 5},
}


def _stable_seed(region: str, year: int) -> int:
    """
    Build a deterministic integer seed from region + year so repeated runs
    with the same sidebar choices yield the same synthetic series (reproducible demo).
    """
    h = hashlib.sha256(f"{region}|{year}".encode()).hexdigest()
    return int(h[:8], 16) % (2**31 - 1)


def normalize_minmax(values: np.ndarray, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    """
    Min–max normalize array to [0, 1]. Used for LST stress layer in the FVI formula.
    """
    v = np.asarray(values, dtype=float)
    lo = float(v.min() if vmin is None else vmin)
    hi = float(v.max() if vmax is None else vmax)
    if hi - lo < 1e-9:
        return np.zeros_like(v)
    return np.clip((v - lo) / (hi - lo), 0.0, 1.0)


def generate_monthly_indicators(region: str, year: int) -> pd.DataFrame:
    """
    Simulate 12 months of satellite-inspired indicators for the selected region/year.

    Columns (all scaled for the composite FVI where appropriate):
      - month: 1..12
      - ndvi: greenness proxy [~0.2 .. ~0.9]
      - lst_c: land surface temperature (°C), typical seasonal swing
      - spectral_entropy: texture/complexity proxy [0, 1]; higher = richer spectral mixing
      - phenology_score: 1 - normalized phenological deviation (higher = closer to expected seasonality)
    """
    rng = np.random.default_rng(_stable_seed(region, year))
    months = np.arange(1, 13)

    # Regional baseline shifts (subtle personality per forest type for the demo)
    region_hash = int(hashlib.md5(region.encode()).hexdigest()[:6], 16)
    base_ndvi = 0.55 + (region_hash % 100) / 500.0  # ~0.55–0.75
    stress = (region_hash % 50) / 500.0  # slight vitality offset

    # Seasonal NDVI curve (Northern/Southern hemisphere simplified by region keyword)
    southern = "amazon" in region.lower() or "congo" in region.lower()
    phase = np.pi * (months - 3) / 6.0
    seasonal_ndvi = 0.12 * np.sin(phase + (np.pi if southern else 0))
    ndvi = np.clip(base_ndvi + seasonal_ndvi - stress + rng.normal(0, 0.02, 12), 0.15, 0.95)

    # LST follows inverse-ish seasonality with noise (°C)
    lst_base = 22.0 + 8.0 * np.sin(phase + np.pi / 3) + rng.normal(0, 0.6, 12)
    lst_c = lst_base + (region_hash % 30) / 10.0

    # Spectral entropy: weak seasonal modulation + noise
    entropy = np.clip(0.35 + 0.25 * np.sin(phase / 2) + rng.normal(0, 0.04, 12), 0.05, 0.95)

    # Phenology score: high when simulated "observed vs expected" phase is small
    pheno_dev = np.abs(0.15 * np.sin(phase * 1.2) + rng.normal(0, 0.03, 12))
    phenology_score = np.clip(1.0 - normalize_minmax(pheno_dev), 0.0, 1.0)

    df = pd.DataFrame(
        {
            "month": months,
            "ndvi": ndvi,
            "lst_c": lst_c,
            "spectral_entropy": entropy,
            "phenology_score": phenology_score,
        }
    )
    df["region"] = region
    df["year"] = year
    return df


def augment_ml_dataset(base: pd.DataFrame, n_extra: int = 400, seed: int = 42) -> pd.DataFrame:
    """
    Expand a single 12-month slice into a larger synthetic panel for sklearn training.
    Adds label noise and feature jitter so RandomForest has enough variety.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _, r in base.iterrows():
        for _k in range(max(1, n_extra // 12)):
            rows.append(
                {
                    "ndvi": float(np.clip(r["ndvi"] + rng.normal(0, 0.04), 0.05, 0.99)),
                    "lst_c": float(r["lst_c"] + rng.normal(0, 1.2)),
                    "spectral_entropy": float(np.clip(r["spectral_entropy"] + rng.normal(0, 0.03), 0.01, 0.99)),
                    "phenology_score": float(np.clip(r["phenology_score"] + rng.normal(0, 0.04), 0.01, 0.99)),
                }
            )
    return pd.DataFrame(rows)


def grid_points_for_heatmap(region: str, year: int, n_points: int = 180) -> pd.DataFrame:
    """
    Create scattered lat/lon points around the region center with a vitality weight
    for Folium HeatMap (simulated spatial heterogeneity).
    """
    meta = FOREST_REGIONS.get(region, FOREST_REGIONS["Amazon Basin (sample)"])
    lat0, lon0 = meta["center"]
    rng = np.random.default_rng(_stable_seed(region + "|grid", year))
    dlat = rng.normal(0, 2.8, n_points)
    dlon = rng.normal(0, 2.8, n_points)
    lats = np.clip(lat0 + dlat, -85, 85)
    lons = np.clip(lon0 + dlon, -180, 180)
    # Weight combines distance from center (edge stress) and noise
    dist = np.sqrt((dlat / 3) ** 2 + (dlon / 3) ** 2)
    weight = np.clip(0.35 + 0.65 * np.exp(-dist) + rng.normal(0, 0.08, n_points), 0.05, 1.0)
    return pd.DataFrame({"lat": lats, "lon": lons, "weight": weight})
