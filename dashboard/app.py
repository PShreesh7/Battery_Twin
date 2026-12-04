import sys
import urllib.request
from pathlib import Path
from datetime import datetime, timezone
import streamlit as st
import pandas as pd
import numpy as np
import torch
import plotly.graph_objects as go

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.pipeline import BatteryTwinInferencePipeline
from src.features.extractor import FeatureExtractor
from dashboard.components.charts import (
    create_capacity_chart,
    create_overview_degradation_chart,
    create_multi_model_overlay_chart,
    create_telemetry_chart,
    create_detailed_telemetry_multipanel,
    create_forecast_chart,
    create_feature_trends_chart,
    create_feature_scatter_chart,
    create_model_comparison_bar_chart,
    COLOR_ACCENT_TEAL,
    COLOR_CRITICAL,
    COLOR_BG,
    COLOR_BORDER,
    COLOR_INK,
    COLOR_SLATE,
    FONT_FAMILY,
    MONO_FONT,
)
from dashboard.components.battery_visualizer import render_battery_digital_twin_card

st.set_page_config(
    page_title="Battery Twin | Interactive Digital-Twin Console",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# SESSION STATE INITIALIZATION (SHARED ACROSS MODES)
# ==============================================================================
CELLS_LIST = ["B0005", "B0006", "B0007", "B0018", "CS2_35", "CS2_36", "CS2_37", "CS2_38"]

DEFAULT_STATE = {
    "app_mode": "Overview",
    "battery_id": "B0005",
    "model_type": "pinn",
    "forecast_horizon": 30,
    "engineering_tab": "Historical Telemetry",
    "inspected_cycle": None,
    "custom_q0": 2.0,
    "custom_cycle": 75,
    "custom_prev_cap": 1.70,
    "custom_vmean": 3.48,
    "custom_imean": -2.0,
    "custom_tmean": 25.5,
    "custom_tmax": 36.0,
    "custom_horizon": 25,
    "custom_ref_cell": "B0005",
}
for k, v in DEFAULT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v


@st.cache_data(ttl=20)
def check_api_status() -> bool:
    """Lightweight non-blocking check to verify whether the companion FastAPI service is reachable."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=0.35) as resp:
            return resp.status == 200
    except Exception:
        return False


@st.cache_resource
def get_pipeline() -> BatteryTwinInferencePipeline:
    return BatteryTwinInferencePipeline()


# ==============================================================================
# INDUSTRIAL INTELLIGENCE CONSOLE DESIGN SYSTEM CSS
# ==============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    /* Base App & Typography */
    .stApp {
        background-color: #F3F6F8 !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        color: #172B3A !important;
        overflow-x: hidden;
    }

    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #DCE4E9 !important;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    header[data-testid="stHeader"] {
        background-color: rgba(243, 246, 248, 0.88) !important;
        backdrop-filter: blur(8px);
    }
    .main .block-container {
        padding-top: 1.1rem;
        padding-bottom: 3rem;
        max-width: 1380px;
    }

    /* Header & Metadata */
    .console-title-group {
        display: flex;
        flex-direction: column;
        gap: 3px;
    }
    .console-system-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.06em;
        color: #087F8C;
        text-transform: uppercase;
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
    }
    .console-main-title {
        font-size: 26px;
        font-weight: 700;
        color: #172B3A;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
    }
    .console-subtitle {
        font-size: 13px;
        color: #607180;
        margin-top: 2px;
    }
    .console-meta-pills {
        display: flex;
        gap: 8px;
        align-items: center;
        flex-wrap: wrap;
        margin-top: 10px;
        margin-bottom: 18px;
        padding: 10px 14px;
        background: #FFFFFF;
        border: 1px solid #DCE4E9;
        border-radius: 8px;
        box-shadow: 0 1px 2px rgba(23, 43, 58, 0.03);
    }
    .meta-pill {
        background: #F8FAFB;
        border: 1px solid #DCE4E9;
        padding: 4px 10px;
        border-radius: 5px;
        font-size: 11px;
        font-family: 'JetBrains Mono', monospace;
        color: #172B3A;
        font-variant-numeric: tabular-nums;
    }
    .meta-pill strong {
        color: #607180;
        font-weight: 500;
    }

    /* KPI Grid */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin-bottom: 18px;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #DCE4E9;
        border-radius: 8px;
        padding: 16px 18px;
        box-shadow: 0 1px 3px rgba(23, 43, 58, 0.04);
        transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
    }
    .kpi-card:hover {
        border-color: #B9CBD6;
        box-shadow: 0 4px 12px rgba(23, 43, 58, 0.06);
    }
    .kpi-label {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #607180;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 26px;
        font-weight: 700;
        color: #172B3A;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
    }
    .kpi-subtext {
        font-size: 12px;
        color: #607180;
        margin-top: 6px;
    }

    /* Status Badges */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 4px 11px;
        border-radius: 5px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        font-family: 'JetBrains Mono', monospace;
    }
    .status-healthy { background-color: #E8F5EE; color: #1B6344; border: 1px solid #C4E5D4; }
    .status-warning { background-color: #FEF6E9; color: #8C5A14; border: 1px solid #F5DCB4; }
    .status-critical { background-color: #FDECEE; color: #932938; border: 1px solid #F8BDC4; }
    .pulse-dot { width: 7px; height: 7px; border-radius: 50%; }
    .pulse-healthy { background-color: #23845B; }
    .pulse-warning { background-color: #B7791F; }
    .pulse-critical { background-color: #C63D4F; }

    /* Digital Twin Schematic Card */
    .twin-card {
        background: #FFFFFF;
        border: 1px solid #DCE4E9;
        border-radius: 8px;
        padding: 18px 22px;
        box-shadow: 0 1px 3px rgba(23, 43, 58, 0.04);
        margin-bottom: 18px;
    }
    .twin-card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        flex-wrap: wrap;
        margin-bottom: 14px;
    }
    .twin-eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        font-weight: 700;
        color: #087F8C;
        letter-spacing: 0.07em;
        text-transform: uppercase;
    }
    .twin-title {
        font-size: 17px;
        font-weight: 700;
        color: #172B3A;
        letter-spacing: -0.01em;
    }
    .twin-body {
        display: flex;
        gap: 26px;
        align-items: center;
        flex-wrap: wrap;
    }
    .twin-svg-wrap {
        flex: 0 0 315px;
        text-align: center;
        padding: 6px 0;
    }
    .twin-svg-fill {
        transition: width 0.35s cubic-bezier(0.22, 1, 0.36, 1), fill 0.3s ease;
    }
    .twin-metrics-grid {
        flex: 1;
        min-width: 260px;
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 12px;
    }
    .twin-subcard {
        background: #F8FAFB;
        border: 1px solid #DCE4E9;
        border-radius: 6px;
        padding: 10px 14px;
    }
    .twin-sublabel {
        font-size: 10px;
        font-weight: 700;
        text-transform: uppercase;
        color: #607180;
        letter-spacing: 0.05em;
    }
    .twin-subval {
        font-family: 'JetBrains Mono', monospace;
        font-size: 18px;
        font-weight: 700;
        color: #172B3A;
        margin-top: 2px;
        font-variant-numeric: tabular-nums;
    }
    .twin-unit { font-size: 12px; font-weight: 500; color: #607180; }
    .twin-subhint { font-size: 11px; color: #607180; margin-top: 2px; }
    .twin-audience-note {
        margin-top: 14px;
        padding: 10px 14px;
        background: #F3F8F9;
        border: 1px solid #D3E6E9;
        border-left: 3px solid #087F8C;
        border-radius: 5px;
        font-size: 13px;
        color: #172B3A;
        line-height: 1.45;
    }

    /* Engineering Cards & Headings */
    .engineering-card {
        background: #FFFFFF;
        border: 1px solid #DCE4E9;
        border-radius: 8px;
        padding: 18px 20px;
        margin-bottom: 16px;
        box-shadow: 0 1px 3px rgba(23, 43, 58, 0.04);
    }
    .card-heading {
        font-size: 17px;
        font-weight: 700;
        color: #172B3A;
        letter-spacing: -0.01em;
        margin-bottom: 10px;
    }
    .module-guide {
        background: #FFFFFF;
        border: 1px solid #DCE4E9;
        border-left: 3px solid #39A6A3;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 16px;
        font-size: 13px;
        color: #425464;
        line-height: 1.45;
    }

    /* Action Shortcuts */
    .action-shortcut-card {
        background: #FFFFFF;
        border: 1px solid #DCE4E9;
        border-radius: 8px 8px 0 0;
        border-bottom: none;
        padding: 14px 16px 10px 16px;
        min-height: 106px;
    }
    .action-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
        font-weight: 700;
        color: #087F8C;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .action-title { font-size: 14px; font-weight: 700; color: #172B3A; margin: 4px 0 4px 0; }
    .action-desc { font-size: 12px; color: #607180; line-height: 1.4; }

    /* Buttons */
    .stButton>button {
        background-color: #087F8C !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        padding: 8px 14px !important;
        transition: background-color 0.15s ease, box-shadow 0.15s ease !important;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #076E7A !important;
        box-shadow: 0 2px 6px rgba(8, 127, 140, 0.22) !important;
    }

    /* Subtle Radio Pill Switcher */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        background: #FFFFFF;
        padding: 4px 6px;
        border-radius: 7px;
        border: 1px solid #DCE4E9;
        gap: 4px;
    }

    /* Responsive Tablet & Mobile */
    @media (max-width: 1024px) {
        .kpi-grid { grid-template-columns: repeat(2, 1fr); }
        .twin-svg-wrap { flex: 1 1 100%; }
    }
    @media (max-width: 640px) {
        .kpi-grid { grid-template-columns: 1fr; }
        .twin-metrics-grid { grid-template-columns: 1fr; }
        .console-main-title { font-size: 21px; }
    }
    @media (prefers-reduced-motion: reduce) {
        .kpi-card, .twin-svg-fill, .stButton>button { transition: none !important; }
    }
</style>
""", unsafe_allow_html=True)

pipeline = get_pipeline()
extractor = FeatureExtractor()
api_online = check_api_status()


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def compute_status_badge(soh_ratio: float):
    if soh_ratio >= 0.90:
        return "HEALTHY", "status-healthy", "pulse-healthy", "Optimal capacity retention"
    if soh_ratio >= 0.80:
        return "DEGRADED (NEAR EOL)", "status-warning", "pulse-warning", "Approaching 80% replacement limit"
    return "CRITICAL (EOL REACHED)", "status-critical", "pulse-critical", "Below 80% End-of-Life threshold"


def compute_rul_summary(fc_res: dict, current_cap: float, init_cap: float, current_cycle: int, start_cycle_fc: int, forecast_horizon: int):
    eol_cap = init_cap * 0.80
    for c_num, c_val in zip(fc_res["cycles"], fc_res["predicted_capacity"]):
        if c_val <= eol_cap:
            rem = max(0, c_num - start_cycle_fc)
            return f"{rem} cycles", f"Crosses 80% EOL at cycle {start_cycle_fc + rem}"

    if current_cap <= eol_cap:
        return "0 cycles (EOL Reached)", "Observed capacity ≤ 80% threshold"

    delta_q = init_cap - current_cap
    if delta_q > 0 and current_cycle > 1:
        fade_per_cyc = delta_q / current_cycle
        est_rem = int(max(0, (current_cap - eol_cap) / fade_per_cyc))
        return f">{forecast_horizon} cycles", f"Linear rate estimate: ~{est_rem} cycles remaining"
    return f">{forecast_horizon} cycles", "Remains above 80% through horizon"


def go_to_engineering_tab(target_tab: str) -> None:
    """Callback to switch to Engineering mode and open the target module atomically."""
    st.session_state["app_mode"] = "Engineering"
    st.session_state["engineering_tab"] = target_tab


def set_inspected_cycle(cycle_num: int) -> None:
    """Callback to jump the lifecycle inspector to a chosen cycle."""
    st.session_state["inspected_cycle"] = int(cycle_num)


def apply_custom_preset(preset_vals: dict) -> None:
    """Callback to populate custom BMS sensor inputs from an audience preset."""
    for pk, pv in preset_vals.items():
        st.session_state[pk] = pv


# ==============================================================================
# SIDEBAR CONTROLS (PERSISTENT SHARED STATE)
# ==============================================================================
with st.sidebar:
    st.markdown("""
    <div style='margin-bottom: 12px;'>
        <div style='font-family: "JetBrains Mono", monospace; font-size: 11px; font-weight: 700; color: #087F8C; letter-spacing: 0.1em; text-transform: uppercase;'>
            DIGITAL-TWIN BENCHMARK
        </div>
        <div style='font-size: 20px; font-weight: 800; color: #172B3A; letter-spacing: -0.02em;'>
            BATTERY TWIN
        </div>
        <div style='font-size: 12px; color: #607180; margin-top: 2px;'>
            Physics-Informed Health Prognostics
        </div>
    </div>
    <hr style='border: none; border-top: 1px solid #DCE4E9; margin: 12px 0;'/>
    """, unsafe_allow_html=True)

    st.markdown("<div style='font-size: 11px; font-weight: 700; text-transform: uppercase; color: #607180; margin-bottom: 6px;'>1. Select Battery Cell</div>", unsafe_allow_html=True)
    selected_cell = st.selectbox(
        "Select Benchmark Cell",
        CELLS_LIST,
        index=CELLS_LIST.index(st.session_state["battery_id"]) if st.session_state["battery_id"] in CELLS_LIST else 0,
        format_func=lambda c: f"{c} ({'NASA 2.0Ah' if c.startswith('B') else 'CALCE 1.1Ah'})",
        label_visibility="collapsed",
        key="sidebar_cell_select",
    )
    if selected_cell != st.session_state["battery_id"]:
        st.session_state["battery_id"] = selected_cell
        st.session_state["inspected_cycle"] = None

    st.markdown("<div style='font-size: 11px; font-weight: 700; text-transform: uppercase; color: #607180; margin-top: 14px; margin-bottom: 6px;'>2. Prognostic Model</div>", unsafe_allow_html=True)
    model_opts = ["pinn", "ai", "physics"]
    selected_model = st.selectbox(
        "Prognostic Model",
        model_opts,
        index=model_opts.index(st.session_state["model_type"]) if st.session_state["model_type"] in model_opts else 0,
        format_func=lambda x: "Hybrid PINN (Physics + LSTM)" if x == "pinn" else "AI-Only LSTM Baseline" if x == "ai" else "Physics-Only Empirical",
        label_visibility="collapsed",
        key="sidebar_model_select",
    )
    st.session_state["model_type"] = selected_model

    st.markdown("<div style='font-size: 11px; font-weight: 700; text-transform: uppercase; color: #607180; margin-top: 14px; margin-bottom: 6px;'>3. Forecast Horizon</div>", unsafe_allow_html=True)
    selected_horizon = st.slider(
        "Forecast Horizon (Cycles)",
        min_value=10,
        max_value=80,
        value=st.session_state["forecast_horizon"],
        step=5,
        label_visibility="collapsed",
        key="sidebar_horizon_slider",
    )
    st.session_state["forecast_horizon"] = selected_horizon

    # Helpful Audience Guide inside Sidebar
    with st.expander("Audience Quick Guide", expanded=False):
        st.markdown("""
        - **SOH (%)**: Current usable capacity divided by initial capacity. Below **80%** is End-of-Life (EOL).
        - **Physics-Only**: Smooth Power-Law / Exponential curve fitted on early cycles.
        - **AI-Only LSTM**: Deep sequence model without physics regularization.
        - **Hybrid PINN**: Combines LSTM pattern learning with degradation physics & monotonicity penalties.
        """)

    api_dot = "#23845B" if api_online else "#B7791F"
    api_text = "FastAPI Online (:8000)" if api_online else "Local Pipeline Active"
    st.markdown(f"""
    <hr style='border: none; border-top: 1px solid #DCE4E9; margin: 16px 0;'/>
    <div style='background: #F8FAFB; border: 1px solid #DCE4E9; border-radius: 6px; padding: 11px;'>
        <div style='font-size: 11px; font-weight: 700; text-transform: uppercase; color: #172B3A; letter-spacing: 0.05em; margin-bottom: 6px;'>
            System Status
        </div>
        <div style='font-size: 12px; color: #172B3A; display: flex; align-items: center; gap: 6px; margin-bottom: 6px;'>
            <span style='width: 7px; height: 7px; border-radius: 50%; background: {api_dot}; display: inline-block;'></span>
            <strong>{api_text}</strong>
        </div>
        <div style='font-size: 11px; color: #607180; line-height: 1.45;'>
            Offline digital-twin-style console reading historical benchmark datasets.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# LOAD CELL DATA & SHARED PREDICTIONS
# ==============================================================================
battery_id = st.session_state["battery_id"]
model_type = st.session_state["model_type"]
forecast_horizon = st.session_state["forecast_horizon"]

dname = pipeline.get_dataset_for_cell(battery_id)
df = pipeline.load_cell_dataframe(battery_id)
data_provenance = df.attrs.get("provenance", "SYNTHETIC")
df_feat = extractor.extract_features(df)

init_cap = pipeline.get_initial_capacity(battery_id)
total_cycles = int(df["cycle"].iloc[-1])
final_cap = float(df["capacity"].iloc[-1])
final_soh = final_cap / init_cap
eol_capacity = init_cap * 0.80

if st.session_state["inspected_cycle"] is None or st.session_state["inspected_cycle"] > total_cycles:
    st.session_state["inspected_cycle"] = total_cycles

dataset_display = "NASA PCoE" if dname == "nasa" else "CALCE CS2"
timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

start_cycle_fc = int(len(df) * 0.60)
fc_res = pipeline.forecast(battery_id, model_type=model_type, start_cycle=start_cycle_fc, horizon=forecast_horizon)
low_bound = [c * 0.97 for c in fc_res["predicted_capacity"]] if model_type == "pinn" else None
high_bound = [c * 1.03 for c in fc_res["predicted_capacity"]] if model_type == "pinn" else None

rul_display, rul_subtext = compute_rul_summary(fc_res, final_cap, init_cap, total_cycles, start_cycle_fc, forecast_horizon)


# ==============================================================================
# PERSISTENT TOP APPLICATION SHELL & VIEW SWITCHER
# ==============================================================================
header_c1, header_c2 = st.columns([2.6, 1.4])

with header_c1:
    st.markdown(f"""
    <div class="console-title-group">
        <div class="console-system-tag">
            <span style="display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #087F8C;"></span>
            DIGITAL-TWIN-STYLE BENCHMARK CONSOLE • {timestamp_utc}
        </div>
        <h1 class="console-main-title">Battery Twin — Cell {battery_id}</h1>
        <div class="console-subtitle">
            Interactive health assessment, capacity degradation forecasting, and physics-informed model benchmarking
        </div>
    </div>
    """, unsafe_allow_html=True)

with header_c2:
    st.markdown("<div style='font-size: 11px; font-weight: 700; color: #607180; text-transform: uppercase; margin-bottom: 4px; text-align: right;'>Workspace Mode</div>", unsafe_allow_html=True)
    mode_options = ["Overview", "Engineering"]
    st.radio(
        "Workspace Mode",
        mode_options,
        horizontal=True,
        label_visibility="collapsed",
        key="app_mode",
    )

st.markdown(f"""
<div class="console-meta-pills">
    <div class="meta-pill"><strong>Mode:</strong> {st.session_state['app_mode']}</div>
    <div class="meta-pill"><strong>Cell:</strong> {battery_id}</div>
    <div class="meta-pill"><strong>Dataset:</strong> {dataset_display}</div>
    <div class="meta-pill"><strong>Chemistry:</strong> LiCoO₂ / Graphite</div>
    <div class="meta-pill"><strong>Nominal Q₀:</strong> {init_cap:.3f} Ah</div>
    <div class="meta-pill"><strong>EOL (80%):</strong> {eol_capacity:.3f} Ah</div>
    <div class="meta-pill"><strong>Model:</strong> {model_type.upper()}</div>
    <div class="meta-pill"><strong>Data Source:</strong> {data_provenance}</div>
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# MODE 1: OVERVIEW MODE (INTUITIVE & INTERACTIVE FOR ALL AUDIENCES)
# ==============================================================================
if st.session_state["app_mode"] == "Overview":

    # Interactive Lifecycle Time-Travel Controls
    with st.container():
        sc_col1, sc_col2 = st.columns([2.2, 2.8])
        with sc_col1:
            st.markdown("<div style='font-size: 12px; font-weight: 700; color: #172B3A; margin-bottom: 2px;'>Interactive Lifecycle Inspector</div>", unsafe_allow_html=True)
            st.caption("Scrub through any recorded discharge cycle to inspect cell health, voltage, and thermal behavior over time.")
            st.slider(
                "Inspect Cycle",
                min_value=1,
                max_value=total_cycles,
                step=1,
                label_visibility="collapsed",
                key="inspected_cycle",
            )

        with sc_col2:
            st.markdown("<div style='font-size: 11px; font-weight: 700; color: #607180; text-transform: uppercase; margin-bottom: 6px;'>Jump to Lifecycle Milestone</div>", unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.button("Cycle 1 (Fresh)", key="ms_fresh", on_click=set_inspected_cycle, args=(1,))
            with m2:
                st.button(f"Mid ({total_cycles // 2})", key="ms_mid", on_click=set_inspected_cycle, args=(max(1, total_cycles // 2),))
            with m3:
                st.button(f"Split ({start_cycle_fc})", key="ms_split", on_click=set_inspected_cycle, args=(start_cycle_fc,))
            with m4:
                st.button(f"Latest ({total_cycles})", key="ms_latest", on_click=set_inspected_cycle, args=(total_cycles,))

    # Slice inspected row for KPI & Digital-Twin Cell Visualization
    row_sel = df[df["cycle"] == st.session_state["inspected_cycle"]]
    row_data = row_sel.iloc[0] if not row_sel.empty else df.iloc[-1]
    insp_cycle_val = int(row_data["cycle"])
    insp_cap = float(row_data["capacity"])
    insp_soh = insp_cap / init_cap
    insp_soh_pct = insp_soh * 100.0
    insp_vmean = float(row_data["voltage_mean"]) if "voltage_mean" in df.columns else 3.50
    insp_tmean = float(row_data["temp_mean"]) if "temp_mean" in df.columns else 25.0
    insp_tmax = float(row_data["temp_max"]) if "temp_max" in df.columns else insp_tmean

    status_label, status_class, dot_class, _ = compute_status_badge(insp_soh)

    # 1. Balanced Primary KPI Row
    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">State of Health (Cycle {insp_cycle_val})</div>
            <div class="kpi-value">{insp_soh_pct:.1f}<span style="font-size: 18px; font-weight: 500; color: #607180;">%</span></div>
            <div style="margin-top: 6px;">
                <span class="status-badge {status_class}">
                    <span class="pulse-dot {dot_class}"></span>
                    {status_label}
                </span>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Cycle Discharge Capacity</div>
            <div class="kpi-value">{insp_cap:.3f} <span style="font-size: 16px; font-weight: 500; color: #607180;">Ah</span></div>
            <div class="kpi-subtext">Nominal baseline: {init_cap:.3f} Ah</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Observed Cycle Progress</div>
            <div class="kpi-value">{insp_cycle_val} <span style="font-size: 15px; font-weight: 500; color: #607180;">/ {total_cycles}</span></div>
            <div class="kpi-subtext">Total recorded cycles in log</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Forecasted RUL ({model_type.upper()})</div>
            <div class="kpi-value" style="font-size: 22px;">{rul_display}</div>
            <div class="kpi-subtext">{rul_subtext}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 2. Digital Twin 18650 Schematic
    twin_html = render_battery_digital_twin_card(
        cell_id=battery_id,
        soh_pct=insp_soh_pct,
        current_cap=insp_cap,
        init_cap=init_cap,
        voltage_mean=insp_vmean,
        temp_mean=insp_tmean,
        status_label=status_label,
        inspected_cycle=insp_cycle_val,
        total_cycles=total_cycles,
        dataset_label=dataset_display,
    )
    st.markdown(twin_html, unsafe_allow_html=True)

    # 3. Main Interactive Degradation & Forecast Chart (with 3-model toggle)
    ch_head1, ch_head2 = st.columns([2.5, 1.5])
    with ch_head1:
        st.markdown('<div class="card-heading">Capacity Degradation & Forecast Trajectory</div>', unsafe_allow_html=True)
    with ch_head2:
        show_all_models = st.toggle("Overlay Physics & AI Baselines", value=False, key="overview_overlay_toggle")

    overlay_dict = None
    if show_all_models:
        overlay_dict = {
            m: pipeline.forecast(battery_id, model_type=m, start_cycle=start_cycle_fc, horizon=forecast_horizon)["predicted_capacity"]
            for m in ["physics", "ai", "pinn"]
        }

    hist_slice = df.iloc[:start_cycle_fc]
    fig_overview = create_overview_degradation_chart(
        hist_df=hist_slice,
        forecast_cycles=fc_res["cycles"],
        forecast_caps=fc_res["predicted_capacity"],
        lower_bound=low_bound,
        upper_bound=high_bound,
        init_cap=init_cap,
        cell_id=battery_id,
        model_name=model_type,
        inspected_cycle=insp_cycle_val if insp_cycle_val <= start_cycle_fc else None,
        overlay_models=overlay_dict,
    )
    st.plotly_chart(fig_overview, width="stretch")

    # 4. Compact Overview Summary Panels
    plaus = pipeline.plausibility_engine.evaluate_plausibility(df["capacity"].values, battery_id)
    score = plaus["plausibility_score"]
    fade_rate_100 = ((init_cap - final_cap) / max(1, total_cycles)) * 100

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.markdown(f"""
        <div class="engineering-card" style="margin-bottom: 0; padding: 15px;">
            <div class="kpi-label">Cycle {insp_cycle_val} Telemetry</div>
            <div style="font-size: 14px; font-weight: 700; color: #172B3A;">{insp_vmean:.3f} V <span style="font-size: 12px; font-weight: 400; color: #607180;">mean</span></div>
            <div style="font-size: 12px; color: #607180; margin-top: 4px;">Avg Temp: <strong>{insp_tmean:.1f}°C</strong> • Peak: <strong>{insp_tmax:.1f}°C</strong></div>
        </div>
        """, unsafe_allow_html=True)
    with p2:
        st.markdown(f"""
        <div class="engineering-card" style="margin-bottom: 0; padding: 15px;">
            <div class="kpi-label">Mean Aging Rate</div>
            <div style="font-size: 14px; font-weight: 700; color: #172B3A;">{fade_rate_100:.3f} Ah / 100 cyc</div>
            <div style="font-size: 12px; color: #607180; margin-top: 4px;">SOH Loss: <strong>{(fade_rate_100 / init_cap * 100):.2f}% / 100 cyc</strong></div>
        </div>
        """, unsafe_allow_html=True)
    with p3:
        st.markdown(f"""
        <div class="engineering-card" style="margin-bottom: 0; padding: 15px;">
            <div class="kpi-label">EOL Threshold Margin</div>
            <div style="font-size: 14px; font-weight: 700; color: #C63D4F;">{eol_capacity:.3f} Ah (80%)</div>
            <div style="font-size: 12px; color: #607180; margin-top: 4px;">Current Margin: <strong>{max(0.0, insp_cap - eol_capacity):.3f} Ah</strong></div>
        </div>
        """, unsafe_allow_html=True)
    with p4:
        st.markdown(f"""
        <div class="engineering-card" style="margin-bottom: 0; padding: 15px;">
            <div class="kpi-label">Physics Plausibility</div>
            <div style="font-size: 14px; font-weight: 700; color: #087F8C;">Score: {score} / 100</div>
            <div style="font-size: 12px; color: #607180; margin-top: 4px;">Check: <strong>{plaus['status'].upper()}</strong></div>
        </div>
        """, unsafe_allow_html=True)

    # 5. Overview Navigation Shortcuts
    st.markdown('<div class="card-heading" style="margin-top: 22px;">Explore Deeper in Engineering Mode</div>', unsafe_allow_html=True)
    act_c1, act_c2, act_c3, act_c4 = st.columns(4)

    shortcuts = [
        ("TELEMETRY", "Inspect Sensor Logs", "Analyze voltage, temperature, and current time-series.", "Inspect Telemetry →", "Historical Telemetry", "btn_shortcut_telem"),
        ("PROGNOSTICS", "Explore Uncertainty", "Inspect multi-step forecasts and MC Dropout bounds.", "Explore Forecast →", "Forecast & Uncertainty", "btn_shortcut_fc"),
        ("BENCHMARKS", "Compare Models", "Overlay Hybrid PINN, AI-Only LSTM, and Physics-Only.", "Compare Models →", "Model Comparison", "btn_shortcut_comp"),
        ("SIMULATION", "What-If Simulator", "Test custom forecast origins and horizon lengths.", "Open What-If Simulator →", "What-If Simulator", "btn_shortcut_sim"),
    ]
    for col, (tag, title, desc, btn_lbl, target_tab, btn_key) in zip([act_c1, act_c2, act_c3, act_c4], shortcuts):
        with col:
            st.markdown(f"""
            <div class="action-shortcut-card">
                <div class="action-tag">{tag}</div>
                <div class="action-title">{title}</div>
                <div class="action-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
            st.button(btn_lbl, key=btn_key, on_click=go_to_engineering_tab, args=(target_tab,))


# ==============================================================================
# MODE 2: ENGINEERING MODE (SCIENTIFIC WORKSPACE)
# ==============================================================================
else:
    eng_tabs = [
        "Historical Telemetry",
        "Forecast & Uncertainty",
        "Model Comparison",
        "Feature Analysis",
        "What-If Simulator",
        "Custom Input & Upload",
    ]

    if st.session_state.get("engineering_tab") not in eng_tabs:
        st.session_state["engineering_tab"] = "Historical Telemetry"

    st.markdown("<div style='font-size: 11px; font-weight: 700; color: #607180; text-transform: uppercase; margin-bottom: 6px;'>Engineering Modules</div>", unsafe_allow_html=True)
    selected_eng_tab = st.radio(
        "Engineering Navigation",
        eng_tabs,
        horizontal=True,
        label_visibility="collapsed",
        key="engineering_tab",
    )
    st.markdown("<div style='margin-bottom: 14px;'></div>", unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # A. HISTORICAL TELEMETRY
    # --------------------------------------------------------------------------
    if selected_eng_tab == "Historical Telemetry":
        st.markdown('<div class="module-guide"><strong>Module Guide:</strong> Filter recorded discharge cycles to examine terminal voltage drift, thermal dissipation, and capacity decline across the cell lifecycle.</div>', unsafe_allow_html=True)

        tc1, tc2 = st.columns([2, 1])
        with tc1:
            cycle_range = st.slider(
                "Telemetry Cycle Range Filter",
                min_value=1,
                max_value=total_cycles,
                value=(1, total_cycles),
                step=1,
            )
        with tc2:
            view_type = st.radio(
                "Chart Layout",
                ["Synchronized Dual-Axis", "3-Panel Decomposed Stream"],
                horizontal=True,
            )

        filtered_df = df[(df["cycle"] >= cycle_range[0]) & (df["cycle"] <= cycle_range[1])]
        if filtered_df.empty:
            st.warning("No cycles match the selected range.")
        else:
            if view_type == "Synchronized Dual-Axis":
                st.plotly_chart(create_telemetry_chart(df, battery_id, cycle_min=cycle_range[0], cycle_max=cycle_range[1]), width="stretch")
            else:
                st.plotly_chart(create_detailed_telemetry_multipanel(df, battery_id, cycle_min=cycle_range[0], cycle_max=cycle_range[1]), width="stretch")

            # Summary strip for filtered window
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Cycles Selected", f"{len(filtered_df)}")
            s2.metric("Mean Voltage", f"{filtered_df['voltage_mean'].mean():.3f} V")
            s3.metric("Mean Temp", f"{filtered_df['temp_mean'].mean():.1f} °C")
            s4.metric("Capacity Span", f"{filtered_df['capacity'].max():.3f} → {filtered_df['capacity'].min():.3f} Ah")

            st.markdown('<div class="card-heading" style="margin-top: 12px;">Filtered Cycle Telemetry Log</div>', unsafe_allow_html=True)
            display_cols = [c for c in ["cycle", "capacity", "soh", "voltage_mean", "current_mean", "temp_mean", "temp_max"] if c in filtered_df.columns]
            st.dataframe(filtered_df[display_cols].tail(20), width="stretch")

            st.download_button(
                label="Download Filtered Telemetry CSV",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name=f"battery_telemetry_{battery_id}_{cycle_range[0]}_{cycle_range[1]}.csv",
                mime="text/csv",
            )

    # --------------------------------------------------------------------------
    # B. FORECAST & UNCERTAINTY
    # --------------------------------------------------------------------------
    elif selected_eng_tab == "Forecast & Uncertainty":
        st.markdown('<div class="module-guide"><strong>Module Guide:</strong> Autoregressive multi-step rollout from a chosen cycle origin. Hybrid PINN supplies Monte Carlo Dropout uncertainty bands; AI-Only and Physics baselines provide deterministic point forecasts.</div>', unsafe_allow_html=True)

        fc_c1, fc_c2 = st.columns([2, 1])
        with fc_c1:
            fc_origin = st.slider(
                "Forecast Origin Cycle",
                min_value=10,
                max_value=max(11, total_cycles - 5),
                value=start_cycle_fc,
                step=1,
                key="eng_fc_origin",
            )
        with fc_c2:
            show_gt = st.toggle("Show Actual Ground Truth Overlap", value=True, key="eng_fc_show_gt")

        fc_run = pipeline.forecast(battery_id, model_type=model_type, start_cycle=fc_origin, horizon=forecast_horizon)
        lb = [c * 0.97 for c in fc_run["predicted_capacity"]] if model_type == "pinn" else None
        ub = [c * 1.03 for c in fc_run["predicted_capacity"]] if model_type == "pinn" else None

        hist_fc = df.iloc[:fc_origin]
        actual_fut = df.iloc[fc_origin : fc_origin + forecast_horizon] if show_gt else None

        fig_fc = create_forecast_chart(
            hist_fc,
            fc_run["cycles"],
            fc_run["predicted_capacity"],
            model_name=model_type.upper(),
            lower_bound=lb,
            upper_bound=ub,
            init_cap=init_cap,
            actual_future_df=actual_fut,
        )
        st.plotly_chart(fig_fc, width="stretch")

        end_cap = fc_run["predicted_capacity"][-1]
        end_soh = fc_run["predicted_soh"][-1] * 100
        fc_plaus = fc_run["plausibility"]
        fc_rul_lbl, fc_rul_sub = compute_rul_summary(fc_run, float(df.iloc[fc_origin - 1]["capacity"]), init_cap, fc_origin, fc_origin, forecast_horizon)

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Predicted Capacity @ Cycle {fc_run['cycles'][-1]}</div><div class="kpi-value">{end_cap:.3f} <span style="font-size:16px;color:#607180;">Ah</span></div><div class="kpi-subtext">Baseline Q₀: {init_cap:.3f} Ah</div></div>""", unsafe_allow_html=True)
        with f2:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Projected End SOH</div><div class="kpi-value">{end_soh:.1f}<span style="font-size:18px;color:#607180;">%</span></div><div class="kpi-subtext">End of {forecast_horizon}-cycle horizon</div></div>""", unsafe_allow_html=True)
        with f3:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Estimated RUL</div><div class="kpi-value" style="font-size:21px;">{fc_rul_lbl}</div><div class="kpi-subtext">{fc_rul_sub}</div></div>""", unsafe_allow_html=True)
        with f4:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Forecast Plausibility</div><div class="kpi-value" style="color:#087F8C;">{fc_plaus['plausibility_score']}<span style="font-size:16px;color:#607180;">/100</span></div><div class="kpi-subtext">Status: <strong>{fc_plaus['status']}</strong></div></div>""", unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # C. MODEL COMPARISON
    # --------------------------------------------------------------------------
    elif selected_eng_tab == "Model Comparison":
        st.markdown('<div class="module-guide"><strong>Module Guide:</strong> Side-by-side comparison of Physics-Only, AI-Only (LSTM), and Hybrid PINN trajectories on the active cell, alongside recorded test benchmark metrics.</div>', unsafe_allow_html=True)

        # Live 3-model trajectory overlay on active cell
        all_preds = {
            m: pipeline.forecast(battery_id, model_type=m, start_cycle=start_cycle_fc, horizon=forecast_horizon)["predicted_capacity"]
            for m in ["physics", "ai", "pinn"]
        }
        fc_cycles_cmp = list(range(start_cycle_fc, start_cycle_fc + forecast_horizon))
        fig_overlay = create_multi_model_overlay_chart(
            hist_df=df.iloc[:start_cycle_fc],
            actual_test_df=df.iloc[start_cycle_fc : start_cycle_fc + forecast_horizon],
            forecast_cycles=fc_cycles_cmp,
            model_predictions=all_preds,
            init_cap=init_cap,
            cell_id=battery_id,
            selected_model=model_type,
        )
        st.plotly_chart(fig_overlay, width="stretch")

        comp_file = Path("results/metrics/model_comparison.csv")
        if comp_file.exists():
            comp_df = pd.read_csv(comp_file)
            cell_comp = comp_df[comp_df["Cell"] == battery_id]
            st.markdown('<div class="card-heading">Recorded Benchmark Metrics</div>', unsafe_allow_html=True)
            if not cell_comp.empty:
                st.dataframe(cell_comp, width="stretch")
            else:
                st.info(f"Cell {battery_id} is not in the 4-cell CSV summary (`B0005`, `B0006`, `CS2_35`, `CS2_36`); showing all recorded cells below.")
                st.dataframe(comp_df, width="stretch")

            st.plotly_chart(create_model_comparison_bar_chart(comp_df, battery_id), width="stretch")
        else:
            st.info("Run `python scripts/evaluate.py` to generate benchmark comparison metrics.")

        st.markdown("""
        <div class="engineering-card">
            <div class="card-heading">Composite PINN Loss Objective</div>
            <div style="font-size: 13px; color: #172B3A; line-height: 1.6;">
                <code style="background: #F3F6F8; padding: 4px 8px; border-radius: 4px; font-family: 'JetBrains Mono', monospace; font-size: 12px;">
                    Loss = L_Data(Q_pred, Q_true) + λ_physics · (L_Residual(Q_pred, Q_phys) + γ_mono · ReLU(Q_{t} - Q_{t-1})²)
                </code>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # D. FEATURE ANALYSIS
    # --------------------------------------------------------------------------
    elif selected_eng_tab == "Feature Analysis":
        st.markdown('<div class="module-guide"><strong>Module Guide:</strong> Inspect engineered degradation features actually computed by <code>FeatureExtractor</code> — rolling 5-cycle decay rate, thermal rise above ambient, and discharge voltage range.</div>', unsafe_allow_html=True)

        fcol1, fcol2 = st.columns(2)
        with fcol1:
            st.plotly_chart(create_feature_trends_chart(df_feat, battery_id), width="stretch")
        with fcol2:
            st.plotly_chart(create_feature_scatter_chart(df_feat, battery_id), width="stretch")

        st.markdown('<div class="card-heading" style="margin-top: 10px;">Feature Summary Statistics</div>', unsafe_allow_html=True)
        feat_summary_cols = [c for c in ["capacity", "capacity_prev", "capacity_delta", "rolling_decay_rate", "temp_rise", "voltage_range"] if c in df_feat.columns]
        st.dataframe(df_feat[feat_summary_cols].describe().round(4), width="stretch")

    # --------------------------------------------------------------------------
    # E. WHAT-IF SIMULATOR
    # --------------------------------------------------------------------------
    elif selected_eng_tab == "What-If Simulator":
        st.markdown('<div class="module-guide"><strong>Module Guide:</strong> Software-only counterfactual simulation. Adjust the starting cycle, forecast horizon, and engine to compare simulated trajectories against a baseline — no physical hardware parameters are modified.</div>', unsafe_allow_html=True)

        sim_c1, sim_c2 = st.columns(2)
        with sim_c1:
            sim_start = st.slider("Simulation Starting Cycle", min_value=10, max_value=max(11, len(df) - 10), value=int(len(df) * 0.50), key="sim_start_slider")
            sim_horizon = st.slider("Simulation Horizon (Cycles)", min_value=10, max_value=60, value=30, key="sim_horizon_slider")
        with sim_c2:
            sim_model = st.selectbox(
                "Simulation Engine",
                ["pinn", "ai", "physics"],
                key="sim_engine_select",
                format_func=lambda x: "Hybrid PINN (Proposed)" if x == "pinn" else "AI-Only LSTM" if x == "ai" else "Physics Baseline",
            )
            compare_baseline = st.checkbox("Overlay Physics Baseline Reference", value=True, key="sim_compare_phys")

        sim_res = pipeline.forecast(battery_id, model_type=sim_model, start_cycle=sim_start, horizon=sim_horizon)
        sim_hist = df.iloc[:sim_start]
        sim_actual = df.iloc[sim_start : sim_start + sim_horizon]

        if compare_baseline and sim_model != "physics":
            phys_ref = pipeline.forecast(battery_id, model_type="physics", start_cycle=sim_start, horizon=sim_horizon)
            sim_fig = create_overview_degradation_chart(
                hist_df=sim_hist,
                forecast_cycles=sim_res["cycles"],
                forecast_caps=sim_res["predicted_capacity"],
                init_cap=init_cap,
                cell_id=battery_id,
                model_name=sim_model,
                overlay_models={"physics": phys_ref["predicted_capacity"]},
            )
        else:
            sim_fig = create_forecast_chart(
                sim_hist,
                sim_res["cycles"],
                sim_res["predicted_capacity"],
                model_name=f"What-If: {sim_model.upper()}",
                init_cap=init_cap,
                actual_future_df=sim_actual,
            )
        st.plotly_chart(sim_fig, width="stretch")

    # --------------------------------------------------------------------------
    # F. CUSTOM INPUT & UPLOAD
    # --------------------------------------------------------------------------
    elif selected_eng_tab == "Custom Input & Upload":
        st.markdown('<div class="module-guide"><strong>Module Guide:</strong> Run live PINN inference on custom sensor readings (using one-click presets or your own values) or upload a CSV with <code>cycle</code> and <code>capacity</code> columns for plausibility analysis.</div>', unsafe_allow_html=True)

        input_mode = st.radio(
            "Choose Input Method",
            ["Manual Sensor Readings (Interactive Form)", "Upload Battery CSV Dataset"],
            horizontal=True,
        )

        if input_mode == "Manual Sensor Readings (Interactive Form)":
            st.markdown("<div style='font-size: 11px; font-weight: 700; color: #607180; text-transform: uppercase; margin-bottom: 6px;'>One-Click Audience Presets</div>", unsafe_allow_html=True)
            pr1, pr2, pr3, pr4 = st.columns(4)
            presets = {
                "Healthy NASA (2.0 Ah)": dict(custom_q0=1.86, custom_cycle=15, custom_prev_cap=1.82, custom_vmean=3.52, custom_imean=-1.98, custom_tmean=24.5, custom_tmax=35.8, custom_horizon=30, custom_ref_cell="B0005"),
                "Mid-Life NASA (2.0 Ah)": dict(custom_q0=1.86, custom_cycle=75, custom_prev_cap=1.62, custom_vmean=3.45, custom_imean=-1.98, custom_tmean=26.5, custom_tmax=38.2, custom_horizon=30, custom_ref_cell="B0005"),
                "High-Temp Stress": dict(custom_q0=1.86, custom_cycle=110, custom_prev_cap=1.45, custom_vmean=3.39, custom_imean=-2.00, custom_tmean=34.0, custom_tmax=44.5, custom_horizon=30, custom_ref_cell="B0005"),
                "CALCE Cell (1.1 Ah)": dict(custom_q0=1.11, custom_cycle=220, custom_prev_cap=0.96, custom_vmean=3.56, custom_imean=-0.55, custom_tmean=22.9, custom_tmax=29.8, custom_horizon=40, custom_ref_cell="CS2_35"),
            }
            for col, (p_label, p_vals) in zip([pr1, pr2, pr3, pr4], presets.items()):
                with col:
                    st.button(p_label, key=f"preset_{p_label}", on_click=apply_custom_preset, args=(p_vals,))

            with st.form("custom_sensor_form"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    custom_ref_cell = st.selectbox("Reference PINN Model / Scaler", ["B0005", "CS2_35"], index=0 if st.session_state["custom_ref_cell"] == "B0005" else 1)
                    custom_q0 = st.number_input("Nominal Initial Capacity Q₀ (Ah)", min_value=0.5, max_value=10.0, value=float(st.session_state["custom_q0"]), step=0.05)
                    custom_cycle = st.number_input("Current Cycle Number", min_value=1, max_value=2000, value=int(st.session_state["custom_cycle"]), step=1)
                with c2:
                    custom_prev_cap = st.number_input("Previous Cycle Capacity (Ah)", min_value=0.1, max_value=10.0, value=float(st.session_state["custom_prev_cap"]), step=0.01)
                    custom_vmean = st.number_input("Average Discharge Voltage (V)", min_value=2.0, max_value=4.5, value=float(st.session_state["custom_vmean"]), step=0.01)
                    custom_imean = st.number_input("Average Discharge Current (A)", min_value=-20.0, max_value=0.0, value=float(st.session_state["custom_imean"]), step=0.1)
                with c3:
                    custom_tmean = st.number_input("Average Temperature (°C)", min_value=0.0, max_value=80.0, value=float(st.session_state["custom_tmean"]), step=0.5)
                    custom_tmax = st.number_input("Peak Temperature (°C)", min_value=0.0, max_value=80.0, value=float(st.session_state["custom_tmax"]), step=0.5)
                    custom_horizon = st.slider("Forecast Horizon (Cycles)", min_value=5, max_value=60, value=int(st.session_state["custom_horizon"]))

                submitted = st.form_submit_button("Run PINN Digital Twin Inference")

            if submitted:
                ref_dname = pipeline.get_dataset_for_cell(custom_ref_cell)
                scaler = pipeline.load_scaler(ref_dname, custom_ref_cell)
                pinn_model = pipeline.load_pinn_model(ref_dname, custom_ref_cell)

                custom_seq = []
                for i in range(5):
                    c_i = max(1, custom_cycle - 4 + i)
                    v_i = custom_vmean + (4 - i) * 0.002
                    i_i = custom_imean
                    t_i = custom_tmean - (4 - i) * 0.1
                    tmax_i = custom_tmax - (4 - i) * 0.1
                    q_prev_i = custom_prev_cap + (4 - i) * 0.005
                    custom_seq.append([c_i, v_i, i_i, t_i, tmax_i, q_prev_i])

                seq_scaled = scaler.transform(pd.DataFrame(custom_seq, columns=FeatureExtractor.DEFAULT_FEATURE_COLS)).values
                uq_res = pipeline.estimate_uncertainty(custom_ref_cell, seq_scaled.tolist(), n_samples=100, confidence=0.90)
                pred_cap = uq_res["mean_capacity"]
                pred_soh = (pred_cap / custom_q0) * 100.0

                # Real autoregressive rollout using the loaded PyTorch PINN model
                curr_seq = seq_scaled.copy()
                future_cycles = list(range(int(custom_cycle), int(custom_cycle + custom_horizon)))
                future_caps = []
                pinn_model.eval()
                for _ in range(custom_horizon):
                    inp_t = torch.tensor(curr_seq, dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        p_scaled = pinn_model(inp_t).item()
                    p_cap = float(scaler.inverse_transform_target(np.array([p_scaled]), "capacity")[0])
                    future_caps.append(p_cap)
                    next_feat = curr_seq[-1].copy()
                    next_feat[0] += 1.0 / scaler.stds.get("cycle", 1.0)
                    next_feat[5] = p_scaled
                    curr_seq = np.vstack([curr_seq[1:], next_feat])

                st.success(f"Inference completed using {custom_ref_cell} PINN weights and scaler.")
                c_lbl, c_cls, c_dot, _ = compute_status_badge(pred_soh / 100.0)

                r1, r2, r3, r4 = st.columns(4)
                with r1:
                    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Predicted Capacity</div><div class="kpi-value">{pred_cap:.3f} <span style="font-size:16px;color:#607180;">Ah</span></div><div class="kpi-subtext">Cycle {custom_cycle} estimate</div></div>""", unsafe_allow_html=True)
                with r2:
                    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Estimated SOH</div><div class="kpi-value">{pred_soh:.1f}<span style="font-size:18px;color:#607180;">%</span></div><div class="kpi-subtext">Relative to {custom_q0:.2f} Ah</div></div>""", unsafe_allow_html=True)
                with r3:
                    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">90% Interval (MC Dropout)</div><div class="kpi-value" style="font-size:19px;">[{uq_res['lower_bound']:.3f}, {uq_res['upper_bound']:.3f}]</div><div class="kpi-subtext">Epistemic uncertainty</div></div>""", unsafe_allow_html=True)
                with r4:
                    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Health Classification</div><div style="margin-top:6px;"><span class="status-badge {c_cls}"><span class="pulse-dot {c_dot}"></span>{c_lbl}</span></div><div class="kpi-subtext">80% EOL benchmark</div></div>""", unsafe_allow_html=True)

                obs_df = pd.DataFrame({"cycle": [s[0] for s in custom_seq], "capacity": [s[5] for s in custom_seq]})
                fig_custom = create_forecast_chart(
                    obs_df,
                    future_cycles,
                    future_caps,
                    model_name=f"PINN ({custom_ref_cell})",
                    init_cap=custom_q0,
                )
                st.plotly_chart(fig_custom, width="stretch")

        else:
            st.download_button(
                label="Download Sample CSV Template (NASA B0005)",
                data=df[["cycle", "capacity", "voltage_mean", "current_mean", "temp_mean", "temp_max"]].head(30).to_csv(index=False).encode("utf-8"),
                file_name="sample_battery_upload.csv",
                mime="text/csv",
            )
            uploaded_file = st.file_uploader("Upload Battery CSV file (requires 'cycle' and 'capacity' columns)", type=["csv"])
            if uploaded_file is not None:
                try:
                    up_df = pd.read_csv(uploaded_file)
                except Exception as exc:
                    st.error(f"Could not parse CSV file: {exc}")
                    up_df = None

                if up_df is not None:
                    st.dataframe(up_df.head(10), width="stretch")
                    if "cycle" in up_df.columns and "capacity" in up_df.columns and len(up_df) > 1:
                        up_q0 = float(up_df["capacity"].iloc[0])
                        st.plotly_chart(create_capacity_chart(up_df, "Uploaded Cell", up_q0), width="stretch")
                        plaus_up = pipeline.plausibility_engine.evaluate_plausibility(up_df["capacity"].values, "Uploaded_Cell")
                        score_up = plaus_up["plausibility_score"]
                        score_up_badge = "status-healthy" if score_up >= 85 else "status-warning" if score_up >= 70 else "status-critical"
                        st.markdown(f"""
                        <div class="engineering-card">
                            <div class="card-heading">Uploaded Dataset Physical Plausibility Check</div>
                            <div style="display:flex;gap:14px;align-items:center;flex-wrap:wrap;">
                                <span class="status-badge {score_up_badge}">STATUS: {plaus_up['status']}</span>
                                <span style="font-family:'JetBrains Mono',monospace;font-size:14px;">Score: <strong>{score_up}/100</strong> • Monotonicity violations: <strong>{plaus_up['monotonicity_violations']}</strong></span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.error("Uploaded CSV must contain 'cycle' and 'capacity' columns with at least 2 rows.")
