"""
app.py — FVI Nexus Streamlit dashboard (prototype).

Run locally:
    streamlit run app.py

Uses simulated environmental indicators (see utils.py) and the composite FVI
defined in fvi_model.py. Folium renders a vitality-style heatmap layer for spatial context.
"""

from __future__ import annotations

import io
import textwrap

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from folium.plugins import HeatMap
import fvi_model
import utils
from fvi_model import (
    build_training_frame,
    classify_fvi,
    compute_fvi_dataframe,
    predict_current_health,
    simulate_future_fvi,
    train_random_forest_classifier,
)


# -----------------------------------------------------------------------------
# Page configuration: wide layout fits KPI + charts side-by-side on desktops.
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FVI Nexus",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_theme_css() -> None:
    """
    Streamlit allows raw CSS via st.markdown(unsafe_allow_html=True).
    This block applies a dark glassmorphism / research-dashboard aesthetic with a green accent.
    """
    st.markdown(
        """
        <style>
          /* Root dark canvas */
          .stApp {
            background: radial-gradient(1200px 800px at 10% -10%, rgba(34,197,94,0.18), transparent 55%),
                        radial-gradient(900px 600px at 90% 0%, rgba(16,185,129,0.12), transparent 50%),
                        linear-gradient(180deg, #0b1220 0%, #070b12 100%);
            color: #e5e7eb;
          }
          /* Glass cards for metric containers */
          div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 16px;
            padding: 14px 16px;
            backdrop-filter: blur(10px);
            box-shadow: 0 10px 30px rgba(0,0,0,0.35);
          }
          div[data-testid="stMetric"] label {
            color: #a7f3d0 !important;
          }
          /* Sidebar glass panel */
          section[data-testid="stSidebar"] > div {
            background: linear-gradient(180deg, rgba(17,24,39,0.92), rgba(2,6,23,0.92));
            border-right: 1px solid rgba(148,163,184,0.12);
          }
          /* Primary button — emerald accent */
          .stButton > button {
            background: linear-gradient(90deg, #059669, #10b981);
            color: white;
            border: 0;
            border-radius: 12px;
            padding: 0.55rem 0.9rem;
            font-weight: 600;
            box-shadow: 0 10px 25px rgba(16,185,129,0.25);
          }
          .stButton > button:hover {
            filter: brightness(1.05);
          }
          /* Headings */
          h1, h2, h3 {
            letter-spacing: -0.02em;
          }
          /* Tabs */
          .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 14px;
            padding: 6px;
          }
          .stTabs [data-baseweb="tab"] {
            border-radius: 12px;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero_header() -> None:
    """Top hero band with title + subtitle."""
    st.markdown(
        """
        <div style="padding: 18px 4px 6px 4px;">
          <div style="font-size: 42px; font-weight: 800; line-height: 1.05;
                      background: linear-gradient(90deg, #bbf7d0, #34d399, #6ee7b7);
                      -webkit-background-clip: text; background-clip: text; color: transparent;">
            FVI Nexus
          </div>
          <div style="margin-top: 8px; font-size: 18px; color: #cbd5e1;">
            AI-Powered Forest Ecosystem Vitality Monitoring
          </div>
          <div style="margin-top: 10px; height: 1px; background: linear-gradient(90deg, transparent, rgba(52,211,153,0.55), transparent);"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_cards(ndvi: float, lst: float, fvi: float, status: str) -> None:
    """Four KPI metrics in a responsive row."""
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("NDVI score", f"{ndvi:.3f}", help="Simulated mean greenness proxy for the selected year.")
    with c2:
        st.metric("LST (latest month)", f"{lst:.1f} °C", help="Simulated land surface temperature (last month in series).")
    with c3:
        st.metric("FVI score", f"{fvi:.3f}", help="Composite Forest Vitality Index (weighted formula).")
    with c4:
        st.metric("Forest health status", status, help="Rule-based class from FVI thresholds + ML panel below.")


def plot_ndvi_trend(df: pd.DataFrame) -> plt.Figure:
    """Line chart: monthly NDVI for the simulated year."""
    fig, ax = plt.subplots(figsize=(10, 4), facecolor="#0b1220")
    ax.set_facecolor("#0b1220")
    ax.plot(df["month"], df["ndvi"], color="#34d399", linewidth=2.4, marker="o", markersize=6)
    ax.fill_between(df["month"], df["ndvi"], color="#34d399", alpha=0.12)
    ax.set_title("NDVI trend (simulated monthly)", color="#e5e7eb", fontsize=13, pad=12)
    ax.set_xlabel("Month", color="#94a3b8")
    ax.set_ylabel("NDVI", color="#94a3b8")
    ax.grid(True, alpha=0.18, color="#94a3b8")
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#1f2937")
    fig.tight_layout()
    return fig


def plot_fvi_history_and_forecast(monthly: pd.DataFrame, future: pd.DataFrame) -> plt.Figure:
    """
    Combined chart: observed monthly FVI + 6-month prototype forecast.
    Historical months use actual month index; forecast uses M+1..M+6 labels on x as 13..18 for continuity.
    """
    fig, ax = plt.subplots(figsize=(10, 4), facecolor="#0b1220")
    ax.set_facecolor("#0b1220")
    ax.plot(monthly["month"], monthly["fvi"], color="#60a5fa", linewidth=2.4, marker="o", label="FVI (observed)")
    # Map forecast to x positions after December for a single continuous visual
    x_future = 12 + future["month_ahead"].values
    ax.plot(x_future, future["fvi_forecast"], color="#fbbf24", linewidth=2.2, marker="s", label="FVI (6-mo outlook)")
    ax.axvline(12.5, color="#64748b", linestyle="--", linewidth=1, alpha=0.7)
    ax.text(12.65, float(np.max(monthly["fvi"])), "Forecast →", color="#94a3b8", fontsize=9)
    ax.set_title("FVI trajectory & temporal prediction", color="#e5e7eb", fontsize=13, pad=12)
    ax.set_xlabel("Month index (1–12 historical, 13–18 = +1..+6 months)", color="#94a3b8")
    ax.set_ylabel("FVI", color="#94a3b8")
    ax.legend(frameon=False, loc="lower right", labelcolor="#e5e7eb")
    ax.grid(True, alpha=0.18, color="#94a3b8")
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#1f2937")
    fig.tight_layout()
    return fig


def plot_degradation_forecast_scores(future: pd.DataFrame) -> plt.Figure:
    """
    Secondary temporal view: forecast FVI mapped to an ordinal degradation score for quick trend reading.
    Lower ordinal = healthier in this helper chart.
    """
    labels = [fvi_model.classify_fvi(float(v)) for v in future["fvi_forecast"].values]
    y_ord = np.array([fvi_model.class_to_score(lbl) for lbl in labels], dtype=float)
    fig, ax = plt.subplots(figsize=(10, 3.2), facecolor="#0b1220")
    ax.set_facecolor("#0b1220")
    ax.plot(future["step_label"], y_ord, color="#fb7185", linewidth=2.2, marker="D")
    ax.set_title("Forecasted degradation class (ordinal view)", color="#e5e7eb", fontsize=13, pad=12)
    ax.set_xlabel("Horizon", color="#94a3b8")
    ax.set_ylabel("Ordinal (0 Healthy → 3 Severe)", color="#94a3b8")
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(fvi_model.CLASS_ORDER)
    ax.grid(True, alpha=0.18, color="#94a3b8")
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#1f2937")
    fig.tight_layout()
    return fig


def plot_rf_importances(model) -> plt.Figure:
    """Bar chart of RandomForest feature importances for the ML demo section."""
    names = ["NDVI", "LST (°C)", "Spectral entropy", "Phenology score"]
    imp = model.feature_importances_
    fig, ax = plt.subplots(figsize=(10, 3.4), facecolor="#0b1220")
    ax.set_facecolor("#0b1220")
    idx = np.argsort(imp)
    ax.barh(np.array(names)[idx], imp[idx], color="#22c55e", alpha=0.85)
    ax.set_title("RandomForest feature importances (trained on simulated panel)", color="#e5e7eb", fontsize=13, pad=12)
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#1f2937")
    fig.tight_layout()
    return fig


def build_folium_vitality_map(region: str, year: int) -> folium.Map:
    """
    Folium base map + HeatMap layer using simulated point weights (proxy for spatial vitality).
    Geemap can replace this block later for real Earth Engine tiles and indices.
    """
    meta = utils.FOREST_REGIONS[region]
    m = folium.Map(location=meta["center"], zoom_start=int(meta["zoom"]), tiles="CartoDB dark_matter")
    grid = utils.grid_points_for_heatmap(region, year, n_points=220)
    heat_data = [[row.lat, row.lon, row.weight] for row in grid.itertuples(index=False)]
    HeatMap(heat_data, radius=14, blur=22, min_opacity=0.25, max_zoom=13, gradient={0.2: "#0b1220", 0.45: "#14532d", 0.65: "#22c55e", 0.9: "#a7f3d0"}).add_to(m)
    folium.Marker(
        location=meta["center"],
        popup=f"<b>{region}</b><br>Simulated vitality heatmap ({year})",
        icon=folium.Icon(color="green"),
    ).add_to(m)
    return m


def render_map_html(m: folium.Map, height: int = 460) -> None:
    """Embed Folium HTML inside Streamlit via components API (no extra pip package required)."""
    data = io.BytesIO()
    m.save(data, close_file=False)
    html = data.getvalue().decode()
    st.components.v1.html(html, height=height, scrolling=False)


def sidebar_controls() -> tuple[str, int, bool]:
    """
    Sidebar: forest region, year, run button.
    Returns (region, year, run_clicked_this_render) — Streamlit reruns the script on each interaction.
    """
    st.sidebar.markdown("### Controls")
    region = st.sidebar.selectbox("Forest region", list(utils.FOREST_REGIONS.keys()), index=0)
    year = st.sidebar.slider("Year", min_value=2018, max_value=2026, value=2024, step=1)
    st.sidebar.caption("Data is simulated for this prototype (no live satellite ingest).")
    run = st.sidebar.button("Run Analysis", type="primary", use_container_width=True)
    return region, year, run


def main() -> None:
    inject_theme_css()
    hero_header()

    region, year, run = sidebar_controls()

    # Session flag: after first run, keep showing results until user clicks Run again
    if "last_run" not in st.session_state:
        st.session_state["last_run"] = {"region": region, "year": year, "ready": False}

    if run:
        st.session_state["last_run"] = {"region": region, "year": year, "ready": True}

    ready = bool(st.session_state["last_run"].get("ready"))
    if not ready:
        st.info("Configure the sidebar and click **Run Analysis** to generate charts, maps, and ML outputs.")
        return

    # Pull region/year from session so UI stays stable between reruns until Run is pressed again
    region = str(st.session_state["last_run"]["region"])
    year = int(st.session_state["last_run"]["year"])

    # --- Core tables ---
    raw = utils.generate_monthly_indicators(region, year)
    monthly = compute_fvi_dataframe(raw)
    latest = monthly.iloc[-1]
    mean_ndvi = float(monthly["ndvi"].mean())
    fvi_now = float(latest["fvi"])
    rule_status = classify_fvi(fvi_now)

    # --- ML: train RF on expanded synthetic panel, aligned labels from FVI thresholds ---
    _aug, X, y = build_training_frame(region, year)
    rf_model, metrics = train_random_forest_classifier(X, y, random_state=42)
    ml_label, probs, classes = predict_current_health(rf_model, latest)

    # --- Temporal outlook ---
    future = simulate_future_fvi(monthly, horizon_months=6)

    # --- KPI row ---
    kpi_cards(mean_ndvi, float(latest["lst_c"]), fvi_now, rule_status)

    st.markdown("#### At-a-glance")
    c_left, c_right = st.columns((1.05, 1.0), gap="large")

    with c_left:
        st.markdown("##### Indicator trends")
        t1, t2 = st.tabs(["NDVI", "FVI + forecast"])
        with t1:
            fig_ndvi = plot_ndvi_trend(monthly)
            st.pyplot(fig_ndvi)
            plt.close(fig_ndvi)
        with t2:
            fig_fvi = plot_fvi_history_and_forecast(monthly, future)
            st.pyplot(fig_fvi)
            plt.close(fig_fvi)
            fig_deg = plot_degradation_forecast_scores(future)
            st.pyplot(fig_deg)
            plt.close(fig_deg)

    with c_right:
        st.markdown("##### Simulated forest vitality map (Folium heatmap)")
        st.caption(
            textwrap.dedent(
                """
                Folium renders a dark basemap with a synthetic heat layer around the region center.
                **Geemap** can later replace this section for Earth Engine-backed tiles and zonal statistics.
                """
            ).strip()
        )
        fmap = build_folium_vitality_map(region, year)
        render_map_html(fmap, height=480)

    st.divider()
    st.markdown("#### Machine learning demo (RandomForestClassifier)")
    m1, m2, m3 = st.columns((1.0, 1.0, 1.0))
    with m1:
        st.metric("Hold-out accuracy (simulated)", f"{metrics['accuracy']*100:.1f}%")
    with m2:
        st.metric("RF prediction (latest month)", ml_label)
    with m3:
        st.metric("Rule-based FVI class", rule_status)

    st.caption("The forest is supervised using labels derived from the same FVI thresholds used in the dashboard (self-consistent demo).")

    # Probability bars
    prob_df = pd.DataFrame({"class": classes, "probability": probs}).sort_values("probability", ascending=False)
    st.dataframe(prob_df, use_container_width=True, hide_index=True)

    fig_imp = plot_rf_importances(rf_model)
    st.pyplot(fig_imp)
    plt.close(fig_imp)

    # --- Appendix table for transparency / research style ---
    with st.expander("Monthly indicator table (simulated)"):
        show = monthly[
            [
                "month",
                "ndvi",
                "lst_c",
                "lst_normalized",
                "spectral_entropy",
                "phenology_score",
                "fvi",
            ]
        ].copy()
        show["health_class"] = [classify_fvi(float(v)) for v in show["fvi"].values]
        st.dataframe(show, use_container_width=True, hide_index=True)

        st.latex(
            r"\mathrm{FVI}="
            r"0.4\,\mathrm{NDVI}"
            r"+0.3\,(1-\mathrm{LST_{norm}})"
            r"+0.2\,\mathrm{Entropy}"
            r"+0.1\,\mathrm{Phenology}"
        )


if __name__ == "__main__":
    main()
