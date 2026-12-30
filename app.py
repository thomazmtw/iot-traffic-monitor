"""
Streamlit Web App: Real-Time IoT Intrusion Detection & Traffic Monitor (10-Class Edition)
Features icon-free top navigation (Home, Test & Results, Dashboard, About),
moving cyber background animation, custom logo & artwork, both Independent and
Copy-Paste testing on the same page, Batch CSV scanning, and full Dashboard proof.
Run with: streamlit run app.py
"""

import base64
import io
import os
import sys
import altair as alt
import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import ExtraTreesClassifier
from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

if __name__ == "__main__" and get_script_run_ctx() is None and not st.runtime.exists():
    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", os.path.abspath(__file__)] + sys.argv[1:]
    sys.exit(stcli.main())

# ------------------------------------------------------------------------------
# 1. PAGE CONFIG, ASSETS & ANIMATED CYBER GLASSMORPHISM UI
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Traffic Monitor | IoT Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BG_IMAGE_PATH = os.path.join(BASE_DIR, "assets", "cyber_bg.jpg")
LOGO_IMAGE_PATH = os.path.join(BASE_DIR, "assets", "logo.jpg")
HERO_IMAGE_PATH = os.path.join(BASE_DIR, "assets", "iot_hero.jpg")


@st.cache_data
def get_img_base64(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return ""


bg_b64 = get_img_base64(BG_IMAGE_PATH)
logo_b64 = get_img_base64(LOGO_IMAGE_PATH)
hero_b64 = get_img_base64(HERO_IMAGE_PATH)

bg_css = (
    f'background-image: linear-gradient(180deg, rgba(8, 13, 25, 0.74) 0%, rgba(9, 17, 32, 0.88) 100%), url("data:image/jpeg;base64,{bg_b64}");'
    if bg_b64
    else "background: radial-gradient(circle at top right, #122940 0%, #091120 65%);"
)

st.markdown(
    f"""
    <style>
    @keyframes bgGridDrift {{
        0% {{ transform: translate3d(0px, 0px, 0); }}
        100% {{ transform: translate3d(56px, 56px, 0); }}
    }}
    @keyframes bgAuroraShift {{
        0%, 100% {{ transform: translate3d(-4%, -3%, 0) scale(1); opacity: 0.72; }}
        50% {{ transform: translate3d(5%, 4%, 0) scale(1.12); opacity: 1; }}
    }}
    @keyframes bgPan {{
        0%, 100% {{ background-position: 50% 45%; }}
        50% {{ background-position: 52% 55%; }}
    }}
    @keyframes pulseHalo {{
        0%, 100% {{ box-shadow: 0 0 18px rgba(20, 184, 166, 0.35), 0 12px 32px rgba(0, 0, 0, 0.45); }}
        50% {{ box-shadow: 0 0 34px rgba(56, 189, 248, 0.62), 0 16px 40px rgba(0, 0, 0, 0.55); }}
    }}
    @keyframes scanBeam {{
        0% {{ top: -15%; opacity: 0; }}
        15% {{ opacity: 0.85; }}
        85% {{ opacity: 0.85; }}
        100% {{ top: 105%; opacity: 0; }}
    }}

    .stApp {{
        {bg_css}
        background-size: 108% 108%;
        background-position: 50% 50%;
        background-attachment: fixed;
        animation: bgPan 18s ease-in-out infinite;
        overflow-x: hidden;
    }}
    .cyber-bg-anim {{
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 0;
        overflow: hidden;
    }}
    .cyber-bg-grid {{
        position: absolute;
        inset: -56px;
        background-image:
            linear-gradient(rgba(45, 212, 191, 0.11) 1px, transparent 1px),
            linear-gradient(90deg, rgba(56, 189, 248, 0.11) 1px, transparent 1px);
        background-size: 56px 56px;
        animation: bgGridDrift 8s linear infinite;
    }}
    .cyber-bg-aurora {{
        position: absolute;
        inset: -15%;
        background:
            radial-gradient(circle at 18% 24%, rgba(20, 184, 166, 0.24) 0%, transparent 40%),
            radial-gradient(circle at 82% 76%, rgba(56, 189, 248, 0.20) 0%, transparent 42%),
            radial-gradient(circle at 55% 18%, rgba(99, 102, 241, 0.12) 0%, transparent 36%);
        animation: bgAuroraShift 11s ease-in-out infinite;
    }}
    section.main, header[data-testid="stHeader"] {{
        position: relative;
        z-index: 2;
    }}
    section.main > div.block-container {{
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }}

    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background: rgba(10, 17, 32, 0.92);
        backdrop-filter: blur(14px);
        border-right: 1px solid rgba(45, 212, 191, 0.18);
    }}
    .brand-header {{
        display: flex;
        align-items: center;
        gap: 0.8rem;
        margin-bottom: 0.6rem;
    }}
    .brand-logo {{
        width: 52px;
        height: 52px;
        border-radius: 13px;
        border: 1.5px solid rgba(94, 234, 212, 0.55);
        object-fit: cover;
        animation: pulseHalo 3.2s ease-in-out infinite;
    }}
    .sidebar-card {{
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(94, 234, 212, 0.18);
        border-radius: 14px;
        padding: 0.95rem 1.05rem;
        margin-bottom: 0.9rem;
    }}
    .sidebar-kicker {{
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #2dd4bf;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }}

    /* Top & Sub Navigation Bars (No Tabs, No Icons) */
    .top-navbar-brand {{
        display: flex;
        align-items: center;
        gap: 0.7rem;
        padding-top: 0.15rem;
    }}
    .top-navbar-logo {{
        width: 44px;
        height: 44px;
        border-radius: 11px;
        border: 1.5px solid rgba(94, 234, 212, 0.55);
        object-fit: cover;
    }}
    .top-navbar-title {{
        font-size: 1.48rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -0.02em;
        line-height: 1.1;
    }}
    div[data-testid="stHorizontalBlock"]:has(.top-navbar-brand) {{
        background: rgba(15, 24, 44, 0.88);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(45, 212, 191, 0.25);
        border-radius: 16px;
        padding: 0.55rem 0.9rem;
        margin-bottom: 1.15rem;
        align-items: center;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
    }}
    div[data-testid="stHorizontalBlock"]:has(.top-navbar-brand) div.stButton > button[kind="secondary"],
    div[data-testid="stHorizontalBlock"]:has(.sub-navbar-label) div.stButton > button[kind="secondary"] {{
        background: transparent;
        border: 1px solid transparent;
        box-shadow: none;
        color: #cbd5e1 !important;
        font-weight: 600;
        min-height: 2.3rem;
    }}
    div[data-testid="stHorizontalBlock"]:has(.top-navbar-brand) div.stButton > button[kind="secondary"]:hover,
    div[data-testid="stHorizontalBlock"]:has(.sub-navbar-label) div.stButton > button[kind="secondary"]:hover {{
        background: rgba(45, 212, 191, 0.12);
        border-color: rgba(45, 212, 191, 0.30);
        color: #ffffff !important;
        transform: none;
    }}
    div[data-testid="stHorizontalBlock"]:has(.top-navbar-brand) div.stButton > button[kind="primary"],
    div[data-testid="stHorizontalBlock"]:has(.sub-navbar-label) div.stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, rgba(13, 148, 136, 0.40) 0%, rgba(2, 132, 199, 0.38) 100%);
        border: 1px solid rgba(94, 234, 212, 0.55);
        color: #5eead4 !important;
        font-weight: 700;
        min-height: 2.3rem;
        box-shadow: 0 2px 12px rgba(20, 184, 166, 0.22);
    }}
    div[data-testid="stHorizontalBlock"]:has(.sub-navbar-label) {{
        background: rgba(15, 24, 44, 0.72);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 13px;
        padding: 0.4rem 0.7rem;
        margin-bottom: 1rem;
        align-items: center;
    }}
    .sub-navbar-label {{
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
    }}

    /* Home Hero & Animated Frame */
    .home-showcase {{
        background: linear-gradient(135deg, rgba(13, 22, 42, 0.90) 0%, rgba(15, 34, 60, 0.86) 60%, rgba(13, 148, 136, 0.24) 100%);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(45, 212, 191, 0.30);
        border-radius: 20px;
        padding: 1.75rem 1.95rem;
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.38);
    }}
    .hero-title {{
        font-size: 2.65rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.025em;
        line-height: 1.1;
        color: #ffffff;
    }}
    .hero-subtitle {{
        font-size: 0.98rem;
        color: #cbd5e1;
        line-height: 1.55;
        margin: 0 0 1.1rem 0;
    }}
    .pill-row {{ display: flex; flex-wrap: wrap; gap: 0.5rem; }}
    .hero-pill {{
        display: inline-block;
        background: rgba(20, 184, 166, 0.16);
        border: 1px solid rgba(45, 212, 191, 0.35);
        color: #99f6e4;
        padding: 0.26rem 0.78rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }}
    .hero-frame {{
        position: relative;
        overflow: hidden;
        border-radius: 16px;
        border: 1.5px solid rgba(56, 189, 248, 0.45);
        animation: pulseHalo 3.6s ease-in-out infinite;
    }}
    .hero-frame img {{ width: 100%; display: block; border-radius: 15px; }}
    .scan-line {{
        position: absolute;
        left: 0;
        width: 100%;
        height: 16%;
        background: linear-gradient(180deg, rgba(20,184,166,0) 0%, rgba(56,189,248,0.28) 50%, rgba(94,234,212,0.75) 100%);
        border-bottom: 2px solid #5eead4;
        pointer-events: none;
        animation: scanBeam 3.4s linear infinite;
    }}

    /* Glass KPI & Info Cards */
    .kpi-card {{
        background: rgba(17, 28, 51, 0.82);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-top: 3px solid #14b8a6;
        border-radius: 14px;
        padding: 1.0rem 1.2rem;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.24);
        margin-bottom: 0.85rem;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
        border-color: rgba(94, 234, 212, 0.48);
        box-shadow: 0 12px 28px rgba(20, 184, 166, 0.18);
    }}
    .kpi-label {{
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        font-weight: 700;
        margin-bottom: 0.22rem;
    }}
    .kpi-value {{ font-size: 1.6rem; font-weight: 800; color: #f8fafc; line-height: 1.2; }}
    .kpi-sub {{ font-size: 0.78rem; color: #5eead4; margin-top: 0.22rem; }}

    .info-card {{
        background: rgba(17, 28, 51, 0.78);
        border: 1px solid rgba(94, 234, 212, 0.22);
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        height: 100%;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.20);
    }}
    .info-card-title {{ font-size: 1.02rem; font-weight: 700; color: #5eead4; margin-bottom: 0.35rem; }}
    .info-card-body {{ font-size: 0.87rem; color: #cbd5e1; line-height: 1.5; }}

    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: rgba(15, 24, 44, 0.78);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        border-radius: 16px !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.24);
    }}
    .panel-header {{ font-size: 1.08rem; font-weight: 700; color: #f8fafc; margin-bottom: 0.15rem; }}
    .panel-sub {{ font-size: 0.85rem; color: #94a3b8; margin-bottom: 0.75rem; }}
    .filter-pill {{
        background: linear-gradient(90deg, rgba(20, 184, 166, 0.18) 0%, rgba(56, 189, 248, 0.18) 100%);
        border: 1px solid rgba(45, 212, 191, 0.35);
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        font-size: 0.86rem;
        color: #ccfbf1;
        margin-bottom: 0.8rem;
    }}

    /* Verdict Cards */
    .verdict-card {{
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }}
    .verdict-normal {{
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.88) 0%, rgba(16, 185, 129, 0.26) 100%);
        border: 1.5px solid #10b981;
        color: #ecfdf5;
    }}
    .verdict-attack {{
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.90) 0%, rgba(239, 68, 68, 0.28) 100%);
        border: 1.5px solid #ef4444;
        color: #fef2f2;
    }}
    .verdict-idle {{
        background: rgba(17, 28, 51, 0.55);
        border: 1.5px dashed rgba(148, 163, 184, 0.40);
        color: #e2e8f0;
        text-align: center;
        padding: 2.0rem 1.5rem;
    }}
    .verdict-badge {{
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }}
    .badge-normal {{ background: #10b981; color: #ffffff; }}
    .badge-attack {{ background: #ef4444; color: #ffffff; }}
    .verdict-class {{ font-size: 1.7rem; font-weight: 800; margin: 0.15rem 0 0.35rem 0; color: #ffffff; }}
    .tech-chip {{
        display: inline-block;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #bae6fd;
        padding: 0.32rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.25rem 0.35rem 0.25rem 0;
    }}

    /* Action Buttons */
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] button,
    div[data-testid="stDownloadButton"] button {{
        background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%);
        color: #ffffff !important;
        border: 1px solid rgba(94, 234, 212, 0.35);
        font-weight: 700;
        min-height: 2.65rem;
        border-radius: 11px;
        box-shadow: 0 4px 14px rgba(13, 148, 136, 0.32);
        transition: all 0.18s ease-in-out;
    }}
    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] button:hover,
    div[data-testid="stDownloadButton"] button:hover {{
        background: linear-gradient(135deg, #14b8a6 0%, #0ea5e9 100%);
        transform: translateY(-1px);
        box-shadow: 0 7px 20px rgba(20, 184, 166, 0.48);
        border-color: #99f6e4;
    }}
    div[data-testid="stHorizontalBlock"] div.stButton > button[kind="secondary"] {{
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.92) 0%, rgba(15, 76, 92, 0.85) 100%);
        border: 1px solid rgba(45, 212, 191, 0.35);
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
        font-size: 0.84rem;
    }}
    div[data-testid="stHorizontalBlock"] div.stButton > button[kind="secondary"]:hover {{
        background: linear-gradient(135deg, #0f766e 0%, #0369a1 100%);
    }}
    </style>
    <div class="cyber-bg-anim">
        <div class="cyber-bg-grid"></div>
        <div class="cyber-bg-aurora"></div>
        <svg viewBox="0 0 1440 820" preserveAspectRatio="none" style="position:absolute;inset:0;width:100%;height:100%;opacity:0.55;">
            <path id="bgPath1" d="M-40,180 Q360,90 720,210 T1480,150" fill="none" stroke="rgba(45,212,191,0.22)" stroke-width="1.5"/>
            <path id="bgPath2" d="M-40,560 Q420,440 860,590 T1480,500" fill="none" stroke="rgba(56,189,248,0.20)" stroke-width="1.5"/>
            <path id="bgPath3" d="M180,-20 Q520,380 340,840" fill="none" stroke="rgba(45,212,191,0.14)" stroke-width="1.2" stroke-dasharray="6 8"/>
            <path id="bgPath4" d="M1180,-20 Q920,410 1240,840" fill="none" stroke="rgba(56,189,248,0.14)" stroke-width="1.2" stroke-dasharray="6 8"/>
            <circle r="4.5" fill="#2dd4bf"><animateMotion dur="9s" repeatCount="indefinite"><mpath href="#bgPath1"/></animateMotion></circle>
            <circle r="3.5" fill="#38bdf8"><animateMotion dur="12s" begin="2s" repeatCount="indefinite"><mpath href="#bgPath2"/></animateMotion></circle>
            <circle r="3.5" fill="#5eead4"><animateMotion dur="10s" begin="1s" repeatCount="indefinite"><mpath href="#bgPath3"/></animateMotion></circle>
            <circle r="4" fill="#38bdf8"><animateMotion dur="11s" begin="3s" repeatCount="indefinite"><mpath href="#bgPath4"/></animateMotion></circle>
        </svg>
    </div>
    """,
    unsafe_allow_html=True,
)


def render_kpi_card(label: str, value: str, sub: str):
    """Render a consistent glass KPI card."""
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------
# 2. LOAD MODELS, ARTIFACTS & HELPERS
# ------------------------------------------------------------------------------
MODEL_PATH = os.path.join(BASE_DIR, "models", "iot_ids_model.joblib")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "eda", "plots")
EDA_TABLES_DIR = os.path.join(BASE_DIR, "outputs", "eda", "tables")
EDA_CLASS_CSV = os.path.join(EDA_TABLES_DIR, "class_summary.csv")
EDA_WEIGHTS_CSV = os.path.join(EDA_TABLES_DIR, "class_weights.csv")
EDA_84COLS_CSV = os.path.join(EDA_TABLES_DIR, "all_84_columns_mi_correlation.csv")
EDA_SEL6_CSV = os.path.join(EDA_TABLES_DIR, "selected_6_features_proof.csv")
EDA_ABLATION_CSV = os.path.join(EDA_TABLES_DIR, "feature_selection_ablation.csv")
CM_PATH = os.path.join(BASE_DIR, "outputs", "confusion_matrix.png")
COMP_CSV_PATH = os.path.join(BASE_DIR, "outputs", "model_comparison.csv")
COMP_IMG_PATH = os.path.join(BASE_DIR, "outputs", "model_comparison.png")
TUNING_CSV_PATH = os.path.join(BASE_DIR, "outputs", "tuning_results.csv")
F1_BREAKDOWN_CSV_PATH = os.path.join(BASE_DIR, "outputs", "f1_calculation_breakdown.csv")
FIT_CSV_PATH = os.path.join(BASE_DIR, "outputs", "overfit_underfit_report.csv")
LC_IMG_PATH = os.path.join(BASE_DIR, "outputs", "learning_curve.png")
TRAIN_CSV_PATH = os.path.join(BASE_DIR, "data", "ready", "train.csv")
TEST_CSV_PATH = os.path.join(BASE_DIR, "data", "ready", "test.csv")
RAW_CSV_PATH = os.path.join(BASE_DIR, "RT_IOT2022.csv")
if not os.path.exists(RAW_CSV_PATH):
    RAW_CSV_PATH = os.path.join(os.path.dirname(BASE_DIR), "RT_IOT2022.csv")

if not os.path.exists(MODEL_PATH):
    st.error("Model bundle not found. Run `python etl_pipeline.py` and `python train_model.py` first.")
    st.stop()

EXCLUDED_CLASSES = {"Metasploit_Brute_Force_SSH", "NMAP_FIN_SCAN"}


@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_weighted_extratrees(train_csv_path, features):
    if not os.path.exists(train_csv_path):
        return None
    tr = pd.read_csv(train_csv_path)
    clf = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    sw = tr["sample_weight"].values if "sample_weight" in tr.columns else None
    clf.fit(tr[features], tr["target_id"], sample_weight=sw)
    return clf


@st.cache_data
def load_csv_cached(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data
def load_sample_85_batch_csv():
    if os.path.exists(RAW_CSV_PATH):
        raw_slice = pd.read_csv(RAW_CSV_PATH, nrows=2500)
        raw_slice = raw_slice[~raw_slice["Attack_type"].isin(EXCLUDED_CLASSES)]
        sample_df = raw_slice.groupby("Attack_type", group_keys=False).head(3).reset_index(drop=True)
        return sample_df.to_csv(index=False)
    if os.path.exists(TEST_CSV_PATH):
        df = pd.read_csv(TEST_CSV_PATH, nrows=500)
        sample_df = (
            df.groupby("Attack_type", group_keys=False)
            .head(3)
            .drop(columns=["target_id", "Attack_type"], errors="ignore")
            .reset_index(drop=True)
        )
        return sample_df.to_csv(index=False)
    return None


bundle = load_model_bundle()
primary_model = bundle["model"]
FEATURES = bundle["features"]
target_encoder = bundle["target_encoder"]
NORMAL_CLASSES = set(bundle["normal_classes"])
NUM_CLASSES = len(target_encoder.classes_)
primary_metrics = bundle["metrics"]
presets = bundle.get("sample_presets", {})
RAW_COLUMNS_85 = bundle.get("raw_columns_85", [])
RAW_85_SAMPLES = bundle.get("raw_85_samples", {})

et_model = load_weighted_extratrees(TRAIN_CSV_PATH, FEATURES)
comp_csv_df = load_csv_cached(COMP_CSV_PATH)
et_metrics = dict(primary_metrics)
if comp_csv_df is not None and "ExtraTrees" in comp_csv_df["Model"].values:
    et_row = comp_csv_df[comp_csv_df["Model"] == "ExtraTrees"].iloc[0]
    et_metrics.update({
        "accuracy": float(et_row["Accuracy"]),
        "macro_f1": float(et_row["Macro_F1"]),
        "binary_accuracy": float(et_row["Binary_Accuracy"]),
    })

FEATURE_INFO = {
    "flow_pkts_payload.avg": ("Avg Packet Payload (bytes)", "Mean payload bytes per packet", "Separates empty scan probes from data flows"),
    "id.resp_p": ("Destination Port (id.resp_p)", "Target port (e.g., 21 FTP, 22 SSH, 53 DNS, 1883 MQTT)", "Identifies targeted IoT protocols & services"),
    "fwd_init_window_size": ("Initial TCP Window Size", "Sender's initial TCP window size", "Fingerprints OS & attack tool TCP stacks"),
    "flow_pkts_per_sec": ("Flow Packet Rate (pkts/s)", "Packets transmitted per second", "Captures high-rate DoS/SYN flood bursts"),
    "fwd_PSH_flag_count": ("Forward PSH Flag Count", "TCP PSH flags sent in forward direction", "Distinguishes interactive sessions & Xmas scans"),
    "flow_duration": ("Flow Duration (seconds)", "Total connection lifetime in seconds", "Catches slow-rate Slowloris vs instant scans"),
}

PRESET_LABELS = {
    "Custom Input": "Custom Input (Manual Entry)",
    "MQTT_Publish": "MQTT_Publish  [Normal IoT]",
    "Thing_Speak": "Thing_Speak  [Normal IoT]",
    "DOS_SYN_Hping": "DOS_SYN_Hping  [DoS Attack]",
    "ARP_poisioning": "ARP_poisioning  [MitM Attack]",
    "NMAP_XMAS_TREE_SCAN": "NMAP_XMAS_TREE_SCAN  [Recon Scan]",
    "DDOS_Slowloris": "DDOS_Slowloris  [DDoS Attack]",
}


def parse_pasted_traffic(raw_text: str):
    """Parse pasted raw traffic data (85, 84, 83, or 6 cols) and filter to the 6 model inputs."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Please paste at least one row of network traffic data.")

    lines = [ln.strip().rstrip("\t,") for ln in cleaned.splitlines() if ln.strip().rstrip("\t,")]
    if not lines:
        raise ValueError("Please paste at least one row of network traffic data.")
    first_line = lines[0]
    sep = "\t" if "\t" in first_line else ("," if "," in first_line else r"\s+")
    has_header = any(tok in first_line for tok in ["flow_pkts_payload.avg", "id.resp_p", "Unnamed: 0", "Attack_type"])

    if has_header:
        parsed_df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep)
    else:
        parsed_df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=None)
        ncols = parsed_df.shape[1]
        if RAW_COLUMNS_85 and ncols == len(RAW_COLUMNS_85):
            parsed_df.columns = RAW_COLUMNS_85
        elif RAW_COLUMNS_85 and ncols == len(RAW_COLUMNS_85) - 1:
            proto_val = str(parsed_df.iloc[0, 3]).strip().lower()
            parsed_df.columns = RAW_COLUMNS_85[:-1] if proto_val in ("tcp", "udp", "icmp") else RAW_COLUMNS_85[1:]
        elif RAW_COLUMNS_85 and ncols == len(RAW_COLUMNS_85) - 2:
            parsed_df.columns = RAW_COLUMNS_85[1:-1]
        elif ncols == len(FEATURES):
            parsed_df.columns = FEATURES
        else:
            raise ValueError(
                f"Detected {ncols} columns without a header row. Paste 85, 84, 83, or 6 columns—or include the header row."
            )

    total_input_cols = parsed_df.shape[1]
    missing = [f for f in FEATURES if f not in parsed_df.columns]
    if missing:
        raise ValueError(f"Could not locate required model columns: {missing}")

    actual_labels = parsed_df["Attack_type"].astype(str).tolist() if "Attack_type" in parsed_df.columns else None
    filtered_df = parsed_df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if filtered_df.isna().any().any():
        bad_cols = filtered_df.columns[filtered_df.isna().any()].tolist()
        raise ValueError(f"Non-numeric or missing values found in extracted feature(s): {bad_cols}")

    return filtered_df, total_input_cols, actual_labels


def style_altair(chart):
    """Apply dark glassmorphism theme to Altair charts."""
    return (
        chart.configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#cbd5e1",
            titleColor="#e2e8f0",
            gridColor="rgba(148, 163, 184, 0.14)",
            domainColor="rgba(148, 163, 184, 0.25)",
        )
        .configure_legend(labelColor="#cbd5e1", titleColor="#f8fafc")
        .configure_title(color="#f8fafc", fontSize=14, anchor="start")
    )


def render_risk_gauge_svg(attack_prob: float, is_normal: bool):
    """Render an inline SVG semi-circular Threat Risk Gauge graphic."""
    pct = max(0.0, min(100.0, float(attack_prob)))
    arc_len = 251.2
    dash_offset = arc_len * (1.0 - pct / 100.0)
    stroke_color = "#10b981" if pct < 30 else ("#f59e0b" if pct < 65 else "#ef4444")
    risk_label = "LOW THREAT" if pct < 30 else ("ELEVATED" if pct < 65 else "CRITICAL THREAT")
    status_note = "Benign IoT Signature" if is_normal else "Intrusion Signature"

    return f"""
    <div style="background:rgba(15,24,44,0.72);border:1px solid rgba(148,163,184,0.22);border-radius:14px;padding:0.85rem 1rem;text-align:center;">
        <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em;color:#94a3b8;font-weight:700;margin-bottom:0.2rem;">
            Real-Time Attack Risk Gauge
        </div>
        <svg viewBox="0 0 200 118" style="width:100%;max-width:230px;height:auto;">
            <path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="15" stroke-linecap="round"/>
            <path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="{stroke_color}" stroke-width="15" stroke-linecap="round"
                  stroke-dasharray="{arc_len}" stroke-dashoffset="{dash_offset:.2f}"/>
            <text x="100" y="84" text-anchor="middle" fill="#ffffff" font-size="24" font-weight="800">{pct:.1f}%</text>
            <text x="100" y="103" text-anchor="middle" fill="{stroke_color}" font-size="10.5" font-weight="700">{risk_label}</text>
        </svg>
        <div style="font-size:0.78rem;color:#cbd5e1;margin-top:-0.2rem;">{status_note}</div>
    </div>
    """


def render_single_verdict(pred_id, probs, actual_label=None):
    """Display verdict card, SVG attack risk gauge, and Altair probability chart."""
    pred_label = target_encoder.inverse_transform([pred_id])[0]
    is_normal = pred_label in NORMAL_CLASSES
    conf = float(probs[pred_id]) * 100
    normal_prob = sum(float(p) for cls, p in zip(target_encoder.classes_, probs) if cls in NORMAL_CLASSES) * 100
    attack_prob = 100.0 - normal_prob

    card_cls = "verdict-normal" if is_normal else "verdict-attack"
    badge_cls = "badge-normal" if is_normal else "badge-attack"
    status_badge = "Normal IoT Traffic" if is_normal else "Cyberattack Detected"
    actual_html = f"<br/>Actual Label in Input: <b>{actual_label}</b>" if actual_label else ""

    v_col, g_col = st.columns([1.45, 1.0], gap="medium")
    with v_col:
        st.markdown(
            f"""
            <div class="verdict-card {card_cls}" style="height:100%;">
                <span class="verdict-badge {badge_cls}">{status_badge}</span>
                <div class="verdict-class">{pred_label}</div>
                <div style="font-size:0.93rem;">
                    Confidence: <b>{conf:.2f}%</b> &nbsp;|&nbsp;
                    Normal Prob: <b>{normal_prob:.2f}%</b>{actual_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g_col:
        st.markdown(render_risk_gauge_svg(attack_prob, is_normal), unsafe_allow_html=True)

    prob_df = pd.DataFrame({
        "Traffic Class": target_encoder.classes_,
        "Probability (%)": (probs * 100).round(2),
        "Group": ["Normal" if c in NORMAL_CLASSES else "Attack" for c in target_encoder.classes_],
    }).sort_values("Probability (%)", ascending=False).head(5)

    prob_chart = style_altair(
        alt.Chart(prob_df)
        .mark_bar(cornerRadiusEnd=6)
        .encode(
            x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 105])),
            y=alt.Y("Traffic Class:N", sort="-x", title="", axis=alt.Axis(labelLimit=220)),
            color=alt.Color(
                "Group:N",
                scale=alt.Scale(domain=["Normal", "Attack"], range=["#10b981", "#ef4444"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Traffic Class", "Group", "Probability (%)"],
        )
        .properties(height=220, title="Top 5 Predicted Class Probabilities")
    )
    st.altair_chart(prob_chart, width="stretch", height=240, theme=None)


# ------------------------------------------------------------------------------
# 3. SIDEBAR: BRANDING, ENGINE SELECTOR & LIVE METRICS
# ------------------------------------------------------------------------------
MODEL_OPTIONS = (
    [f"{bundle['model_name']} (Macro F1 #1)", "ExtraTrees (Weighted — Accuracy #1)"]
    if et_model is not None
    else [bundle["model_name"]]
)
if "selected_engine" not in st.session_state or st.session_state["selected_engine"] not in MODEL_OPTIONS:
    st.session_state["selected_engine"] = MODEL_OPTIONS[0]

with st.sidebar:
    if logo_b64:
        st.markdown(
            f"""
            <div class="brand-header">
                <img src="data:image/jpeg;base64,{logo_b64}" class="brand-logo" alt="Logo"/>
                <div>
                    <div style="font-size:1.38rem;font-weight:800;color:#ffffff;line-height:1.15;">Traffic Monitor</div>
                    <div style="font-size:0.78rem;color:#94a3b8;">Team 2 — DSA Main Project</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown("## Traffic Monitor")
        st.caption("Team 2 — DSA Main Project")

    chosen_engine = st.selectbox("Active Detection Model", options=MODEL_OPTIONS, key="selected_engine")
    if chosen_engine.startswith("ExtraTrees") and et_model is not None:
        model = et_model
        active_model_name = "ExtraTrees (Weighted)"
        metrics = et_metrics
    else:
        model = primary_model
        active_model_name = bundle["model_name"]
        metrics = primary_metrics

    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-kicker">Deployed Model</div>
            <div style="font-size:1.02rem;font-weight:700;margin-bottom:0.35rem;color:#ffffff;">{active_model_name}</div>
            <div style="font-size:0.83rem;color:#cbd5e1;">
                Active Classes: <b>{NUM_CLASSES} (3 Normal / {NUM_CLASSES - len(NORMAL_CLASSES)} Attacks)</b><br/>
                Active Predictors: <b>6 Key Features (MI + Corr)</b><br/>
                DOS_SYN_Hping Cap: <b>10,000 (10^4 range)</b><br/>
                Preparation: <b>Weighted Classes (Balanced)</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-kicker">Validated Test Metrics</div>
            <div style="font-size:0.86rem;line-height:1.75;color:#e2e8f0;">
                {NUM_CLASSES}-Class Accuracy: <b>{metrics['accuracy']*100:.2f}%</b><br/>
                {NUM_CLASSES}-Class Macro F1: <b>{metrics['macro_f1']*100:.2f}%</b><br/>
                Attack vs Normal: <b>{metrics['binary_accuracy']*100:.2f}%</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**6 Auto-Filtered Model Features**")
    for i, feat in enumerate(FEATURES, start=1):
        st.caption(f"{i}. `{feat}`")


# ------------------------------------------------------------------------------
# 4. TOP NAVIGATION BAR (WITHOUT TABS OR ICONS)
# ------------------------------------------------------------------------------
NAV_PAGES = ["Home", "Test & Results", "Dashboard", "About"]
if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV_PAGES:
    st.session_state["active_page"] = "Home"

nav_brand_col, *nav_btn_cols = st.columns([2.2, 1.0, 1.25, 1.05, 1.0], gap="small")
with nav_brand_col:
    nav_logo_html = (
        f'<img src="data:image/jpeg;base64,{logo_b64}" class="top-navbar-logo" alt="Logo"/>'
        if logo_b64 else ""
    )
    st.markdown(
        f'<div class="top-navbar-brand">{nav_logo_html}<span class="top-navbar-title">IoT Traffic Monitor</span></div>',
        unsafe_allow_html=True,
    )

for col, page_name in zip(nav_btn_cols, NAV_PAGES):
    if col.button(
        page_name,
        key=f"nav_{page_name}",
        type="primary" if st.session_state["active_page"] == page_name else "secondary",
        width="stretch",
    ):
        st.session_state["active_page"] = page_name
        st.rerun()

active_page = st.session_state["active_page"]


# ==============================================================================
# PAGE 1: HOME
# ==============================================================================
if active_page == "Home":
    logo_inline = (
        f'<img src="data:image/jpeg;base64,{logo_b64}" style="width:66px;height:66px;border-radius:16px;border:1.5px solid #5eead4;object-fit:cover;"/>'
        if logo_b64 else ""
    )

    h_left, h_right = st.columns([1.15, 1.0], gap="large", vertical_alignment="center")
    with h_left:
        st.markdown(
            f'<div class="home-showcase">'
            f'<div style="display:flex;align-items:center;gap:1rem;margin-bottom:0.95rem;">{logo_inline}'
            f'<div><div class="hero-title">IoT Traffic Monitor</div>'
            f'<div style="font-size:0.95rem;color:#5eead4;font-weight:600;margin-top:0.2rem;">Real-Time Intrusion Detection System</div></div></div>'
            f'<div class="hero-subtitle">'
            f'Detect cyberattacks across smart IoT networks in milliseconds using <b>6 key flow signals</b>. '
            f'Use <b>Test &amp; Results</b> to inspect traffic or <b>Dashboard</b> for accuracy &amp; analytics.</div>'
            f'<div class="pill-row">'
            f'<span class="hero-pill">Model: {active_model_name}</span>'
            f'<span class="hero-pill">Accuracy: {metrics["accuracy"]*100:.2f}%</span>'
            f'<span class="hero-pill">Macro F1: {metrics["macro_f1"]*100:.2f}%</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    with h_right:
        if hero_b64:
            st.markdown(
                f'<div class="hero-frame"><img src="data:image/jpeg;base64,{hero_b64}" alt="IoT Network Security Monitor"/><div class="scan-line"></div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        render_kpi_card("Monitored Classes", f"{NUM_CLASSES} Classes", f"{len(NORMAL_CLASSES)} Normal Devices • {NUM_CLASSES - len(NORMAL_CLASSES)} Cyberattacks")
    with m2:
        render_kpi_card("Input Optimization", "85 → 6", "Auto-filtered lightweight features")
    with m3:
        render_kpi_card("Attack Detection", f"{metrics['binary_accuracy']*100:.2f}%", "Real-time Normal vs Attack split")


# ==============================================================================
# PAGE 2: TEST & RESULTS (BOTH SINGLE-FLOW MODES ON SAME PAGE + BATCH + RESULT)
# ==============================================================================
elif active_page == "Test & Results":
    st.markdown('<div class="panel-header">Interactive Intrusion Testing &amp; Real-Time Results</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-sub">Use either <b>Independent 6-Feature Input</b> or <b>Copy-Paste Data</b> on the same page below, or switch to Batch CSV Scanner.</div>',
        unsafe_allow_html=True,
    )

    TEST_MODES = ["Single Flow Test", "Batch CSV Scanner", "Test Result"]
    if "test_mode_nav" not in st.session_state or st.session_state["test_mode_nav"] not in TEST_MODES:
        st.session_state["test_mode_nav"] = TEST_MODES[0]

    tm_lbl_col, *tm_btn_cols = st.columns([0.9, 1.2, 1.2, 1.0], gap="small")
    with tm_lbl_col:
        st.markdown('<span class="sub-navbar-label">Input Mode</span>', unsafe_allow_html=True)
    for col, mode_name in zip(tm_btn_cols, TEST_MODES):
        if col.button(
            mode_name,
            key=f"subnav_test_{mode_name}",
            type="primary" if st.session_state["test_mode_nav"] == mode_name else "secondary",
            width="stretch",
        ):
            st.session_state["test_mode_nav"] = mode_name
            st.rerun()

    test_mode = st.session_state["test_mode_nav"]

    # Mode 1: Both Independent Input and Copy-Paste Data on the SAME page
    if test_mode == "Single Flow Test":
        col_ind, col_paste = st.columns([1.0, 1.08], gap="large")

        with col_ind:
            with st.container(border=True):
                st.markdown('<div class="panel-header">1. Independent 6-Feature Input</div>', unsafe_allow_html=True)
                st.markdown('<div class="panel-sub">Enter or paste each feature value independently, or load a preset flow.</div>', unsafe_allow_html=True)

                preset_keys = ["Custom Input"] + list(presets.keys())
                preset_choice = st.selectbox(
                    "Load Sample Traffic Preset",
                    options=preset_keys,
                    format_func=lambda k: PRESET_LABELS.get(k, k),
                )

                defaults = presets.get(
                    preset_choice,
                    {
                        "flow_pkts_payload.avg": 7.8,
                        "id.resp_p": 1883.0,
                        "fwd_init_window_size": 502.0,
                        "flow_pkts_per_sec": 1.2,
                        "fwd_PSH_flag_count": 3.0,
                        "flow_duration": 30.0,
                    },
                )

                if st.session_state.get("ind_active_preset") != preset_choice:
                    for feat in FEATURES:
                        st.session_state[f"ind_input_{feat}"] = float(defaults[feat])
                    st.session_state["ind_active_preset"] = preset_choice

                def _reset_ind_inputs():
                    for feat in FEATURES:
                        st.session_state[f"ind_input_{feat}"] = 0.0

                with st.form("predict_form"):
                    c1, c2 = st.columns(2)
                    user_inputs = {}
                    for idx, feat in enumerate(FEATURES):
                        label, help_txt, _ = FEATURE_INFO[feat]
                        with (c1 if idx % 2 == 0 else c2):
                            user_inputs[feat] = st.number_input(
                                label,
                                min_value=0.0,
                                format="%.4f",
                                help=help_txt,
                                key=f"ind_input_{feat}",
                            )
                    btn_c1, btn_c2 = st.columns([2, 1])
                    submitted = btn_c1.form_submit_button("Analyze 6-Feature Flow", width="stretch")
                    btn_c2.form_submit_button("Reset to 0", on_click=_reset_ind_inputs, width="stretch")

        with col_paste:
            with st.container(border=True):
                st.markdown('<div class="panel-header">2. Copy-Paste Data (85-Col or 6-Col)</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="panel-sub">Paste 1 or more rows from <code>RT_IOT2022.csv</code> / Excel (85, 84, 83, or 6 columns — comma, tab, or space separated).</div>',
                    unsafe_allow_html=True,
                )

                if "pasted_raw_text" not in st.session_state:
                    st.session_state["pasted_raw_text"] = RAW_85_SAMPLES.get("DOS_SYN_Hping", "")

                st.caption("Quick-Fill Sample Rows:")
                b1, b2, b3, b4, b5 = st.columns(5)
                if b1.button("MQTT (85)", key="btn_mqtt_85", width="stretch"):
                    st.session_state["pasted_raw_text"] = RAW_85_SAMPLES.get("MQTT_Publish", "")
                if b2.button("ThingSpeak", key="btn_ts_85", width="stretch"):
                    st.session_state["pasted_raw_text"] = RAW_85_SAMPLES.get("Thing_Speak", "")
                if b3.button("SYN Flood", key="btn_syn_85", width="stretch"):
                    st.session_state["pasted_raw_text"] = RAW_85_SAMPLES.get("DOS_SYN_Hping", "")
                if b4.button("Nmap Xmas", key="btn_xmas_85", width="stretch"):
                    st.session_state["pasted_raw_text"] = RAW_85_SAMPLES.get("NMAP_XMAS_TREE_SCAN", "")
                if b5.button("6-Col Row", key="btn_sample_6", width="stretch"):
                    p6 = presets.get("MQTT_Publish", {})
                    if p6:
                        st.session_state["pasted_raw_text"] = f"{','.join(FEATURES)}\n{','.join(str(p6[f]) for f in FEATURES)}"

                raw_text = st.text_area(
                    "Paste 85-Column or 6-Column Row(s) Here",
                    key="pasted_raw_text",
                    height=185,
                    placeholder="Paste 85-column or 6-column CSV/Excel row(s) here (header optional)...",
                )

                def _clear_pasted_raw():
                    st.session_state["pasted_raw_text"] = ""

                c_act1, c_act2 = st.columns([2, 1])
                analyze_85_clicked = c_act1.button("Filter & Predict", key="btn_predict_85", width="stretch")
                c_act2.button("Clear Input", key="btn_clear_85", on_click=_clear_pasted_raw, width="stretch")

        paste_error = None
        if submitted:
            input_df = pd.DataFrame([user_inputs])[FEATURES]
            pred_id = int(model.predict(input_df)[0])
            probs = model.predict_proba(input_df)[0]
            st.session_state["last_test_result"] = {
                "kind": "single",
                "source": "Independent 6-Feature Input",
                "model_name": active_model_name,
                "pred_id": pred_id,
                "probs": probs,
                "actual_label": None,
                "features_df": input_df,
                "total_cols": len(FEATURES),
            }
        elif analyze_85_clicked:
            try:
                filtered_df, total_cols, actual_labels = parse_pasted_traffic(raw_text)
                pred_ids = model.predict(filtered_df[FEATURES])
                pred_labels = target_encoder.inverse_transform(pred_ids)
                probs = model.predict_proba(filtered_df[FEATURES])
                if len(filtered_df) == 1:
                    st.session_state["last_test_result"] = {
                        "kind": "single",
                        "source": "Copy-Paste Data",
                        "model_name": active_model_name,
                        "pred_id": int(pred_ids[0]),
                        "probs": probs[0],
                        "actual_label": actual_labels[0] if actual_labels else None,
                        "features_df": filtered_df[FEATURES].copy(),
                        "total_cols": total_cols,
                    }
                else:
                    out_multi = filtered_df.copy()
                    out_multi["Predicted_Class"] = pred_labels
                    out_multi["Status"] = ["Normal" if c in NORMAL_CLASSES else "Attack" for c in pred_labels]
                    out_multi["Confidence_%"] = [round(float(probs[i, pid]) * 100, 2) for i, pid in enumerate(pred_ids)]
                    if actual_labels:
                        out_multi["Actual_Class"] = actual_labels
                    st.session_state["last_test_result"] = {
                        "kind": "multi",
                        "source": "Copy-Paste Data",
                        "model_name": active_model_name,
                        "out_df": out_multi,
                        "total_cols": total_cols,
                    }
            except ValueError as err:
                paste_error = str(err)

        with st.container(border=True):
            st.markdown('<div class="panel-header">Detection Verdict &amp; Result</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-sub">Updates immediately from either Independent 6-Feature Input or Copy-Paste Data.</div>', unsafe_allow_html=True)
            if paste_error:
                st.error(paste_error)
            else:
                res = st.session_state.get("last_test_result")
                if res and res["kind"] == "single":
                    dropped_cols = max(0, res["total_cols"] - len(FEATURES))
                    used_model = res.get("model_name", active_model_name)
                    st.markdown(
                        f'<div class="filter-pill">Source: <b>{res["source"]}</b> • Detected <b>{res["total_cols"]} columns</b> → Dropped <b>{dropped_cols} extra columns</b> → Fed <b>{len(FEATURES)} selected features</b> to {used_model}.</div>',
                        unsafe_allow_html=True,
                    )
                    render_single_verdict(res["pred_id"], res["probs"], res.get("actual_label"))
                    st.markdown("**Extracted 6 Model Inputs**")
                    ext_table = pd.DataFrame([
                        {"Selected Feature": f, "Meaning": FEATURE_INFO[f][0], "Value": float(res["features_df"].iloc[0][f])}
                        for f in FEATURES
                    ])
                    st.dataframe(ext_table, width="stretch", hide_index=True)
                elif res and res["kind"] == "multi":
                    st.markdown(
                        f'<div class="filter-pill">Source: <b>{res["source"]}</b> • Rows: <b>{len(res["out_df"]):,}</b> • Columns: <b>{res["total_cols"]} → {len(FEATURES)}</b></div>',
                        unsafe_allow_html=True,
                    )
                    st.dataframe(res["out_df"], width="stretch", hide_index=True)
                else:
                    st.markdown(
                        """
                        <div class="verdict-card verdict-idle">
                            <div style="font-size:1.06rem;font-weight:700;margin-bottom:0.3rem;">Ready for Flow Inspection</div>
                            <div style="font-size:0.88rem;color:#94a3b8;">
                                Enter values in <b>1. Independent 6-Feature Input</b> or paste a row in <b>2. Copy-Paste Data</b>,
                                then click <b>Analyze 6-Feature Flow</b> or <b>Filter &amp; Predict</b>.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # Mode 2: Batch CSV Scanner
    elif test_mode == "Batch CSV Scanner":
        with st.container(border=True):
            b_col1, b_col2 = st.columns([2.2, 1.0])
            with b_col1:
                st.markdown('<div class="panel-header">Batch Network Flow Scanner (85-Column or 6-Column CSV)</div>', unsafe_allow_html=True)
                st.markdown(
                    "Upload a raw 85-column `RT_IOT2022` CSV or a 6-column CSV. Extra columns are automatically filtered out before prediction."
                )
            with b_col2:
                sample_csv = load_sample_85_batch_csv()
                if sample_csv:
                    st.download_button(
                        "Download Sample 85-Col CSV",
                        data=sample_csv,
                        file_name="sample_raw_85cols.csv",
                        mime="text/csv",
                        width="stretch",
                    )

            uploaded = st.file_uploader("Upload Network Flow CSV", type=["csv"])

            if uploaded is not None:
                batch_df = pd.read_csv(uploaded)
                total_cols = batch_df.shape[1]
                missing = [f for f in FEATURES if f not in batch_df.columns]
                if missing:
                    st.error(f"Missing required columns: {missing}")
                else:
                    st.markdown(
                        f'<div class="filter-pill">Uploaded <b>{len(batch_df):,} flows × {total_cols} columns</b> → Automatically filtered to <b>{len(FEATURES)} selected model features</b>.</div>',
                        unsafe_allow_html=True,
                    )
                    X_batch = batch_df[FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0)
                    pred_ids = model.predict(X_batch)
                    pred_labels = target_encoder.inverse_transform(pred_ids)
                    probs = model.predict_proba(X_batch)
                    confidences = [round(float(probs[i, pid]) * 100, 2) for i, pid in enumerate(pred_ids)]

                    out_df = X_batch.copy()
                    out_df["Predicted_Class"] = pred_labels
                    out_df["Status"] = ["Normal" if c in NORMAL_CLASSES else "Attack" for c in pred_labels]
                    out_df["Confidence_%"] = confidences
                    if "Attack_type" in batch_df.columns:
                        out_df["Actual_Class"] = batch_df["Attack_type"].astype(str)

                    total_flows = len(out_df)
                    attack_flows = int((out_df["Status"] == "Attack").sum())
                    normal_flows = total_flows - attack_flows
                    threat_rate = (attack_flows / total_flows * 100) if total_flows else 0.0

                    s1, s2, s3, s4 = st.columns(4, gap="medium")
                    with s1:
                        render_kpi_card("Total Flows Scanned", f"{total_flows:,}", "Batch CSV records")
                    with s2:
                        render_kpi_card("Normal Flows", f"{normal_flows:,}", "Benign IoT traffic")
                    with s3:
                        render_kpi_card("Attacks Detected", f"{attack_flows:,}", "Flagged threats")
                    with s4:
                        render_kpi_card("Threat Rate", f"{threat_rate:.1f}%", "Attack share of batch")

                    c_donut, c_bar = st.columns([0.9, 1.3], gap="large")
                    with c_donut:
                        status_df = out_df["Status"].value_counts().reset_index()
                        status_df.columns = ["Status", "Flows"]
                        donut = style_altair(
                            alt.Chart(status_df)
                            .mark_arc(innerRadius=55, outerRadius=95)
                            .encode(
                                theta="Flows:Q",
                                color=alt.Color("Status:N", scale=alt.Scale(domain=["Normal", "Attack"], range=["#10b981", "#ef4444"])),
                                tooltip=["Status", "Flows"],
                            )
                            .properties(height=240, title="Normal vs Attack Split")
                        )
                        st.altair_chart(donut, width="stretch", height=250, theme=None)
                    with c_bar:
                        cls_df = out_df["Predicted_Class"].value_counts().reset_index()
                        cls_df.columns = ["Class", "Flows"]
                        cls_df["Status"] = ["Normal" if c in NORMAL_CLASSES else "Attack" for c in cls_df["Class"]]
                        cls_bar = style_altair(
                            alt.Chart(cls_df)
                            .mark_bar(cornerRadiusEnd=5)
                            .encode(
                                x="Flows:Q",
                                y=alt.Y("Class:N", sort="-x", title="", axis=alt.Axis(labelLimit=220)),
                                color=alt.Color("Status:N", scale=alt.Scale(domain=["Normal", "Attack"], range=["#10b981", "#f97316"]), legend=None),
                                tooltip=["Class", "Status", "Flows"],
                            )
                            .properties(height=240, title="Detected Traffic Class Breakdown")
                        )
                        st.altair_chart(cls_bar, width="stretch", height=250, theme=None)

                    st.markdown("**Filtered Predictions Preview (First 25 Flows)**")
                    st.dataframe(out_df.head(25), width="stretch", hide_index=True)

                    st.session_state["last_test_result"] = {
                        "kind": "batch",
                        "source": "Batch CSV Scanner",
                        "out_df": out_df,
                        "total_cols": total_cols,
                        "total_flows": total_flows,
                        "normal_flows": normal_flows,
                        "attack_flows": attack_flows,
                        "threat_rate": threat_rate,
                    }

                    st.download_button(
                        "Download Filtered Predictions CSV",
                        data=out_df.to_csv(index=False),
                        file_name="iot_predictions.csv",
                        mime="text/csv",
                    )

    # Mode 3: Saved Test Result
    else:
        res = st.session_state.get("last_test_result")
        with st.container(border=True):
            st.markdown('<div class="panel-header">Latest Test Result</div>', unsafe_allow_html=True)
            if not res:
                st.markdown(
                    """
                    <div class="verdict-card verdict-idle">
                        <div style="font-size:1.06rem;font-weight:700;margin-bottom:0.3rem;">No Test Run Yet</div>
                        <div style="font-size:0.88rem;color:#94a3b8;">
                            Run a prediction in <b>Single Flow Test</b> or <b>Batch CSV Scanner</b> to inspect the full result here.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif res["kind"] == "single":
                st.markdown(
                    f'<div class="filter-pill">Source: <b>{res["source"]}</b> • Model: <b>{res.get("model_name", active_model_name)}</b> • Columns: <b>{res["total_cols"]} → {len(FEATURES)}</b></div>',
                    unsafe_allow_html=True,
                )
                render_single_verdict(res["pred_id"], res["probs"], res.get("actual_label"))
                st.markdown("**Model Feature Values Used**")
                ext_table = pd.DataFrame([
                    {"Selected Feature": f, "Meaning": FEATURE_INFO[f][0], "Value": float(res["features_df"].iloc[0][f])}
                    for f in FEATURES
                ])
                st.dataframe(ext_table, width="stretch", hide_index=True)
            elif res["kind"] == "multi":
                st.markdown(
                    f'<div class="filter-pill">Source: <b>{res["source"]}</b> • Rows: <b>{len(res["out_df"]):,}</b> • Columns: <b>{res["total_cols"]} → {len(FEATURES)}</b></div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(res["out_df"], width="stretch", hide_index=True)
            else:
                st.markdown(
                    f'<div class="filter-pill">Source: <b>{res["source"]}</b> • Scanned <b>{res["total_flows"]:,} flows</b> ({res["total_cols"]} → {len(FEATURES)} columns)</div>',
                    unsafe_allow_html=True,
                )
                r1, r2, r3, r4 = st.columns(4, gap="medium")
                with r1:
                    render_kpi_card("Total Flows Scanned", f"{res['total_flows']:,}", "Batch CSV records")
                with r2:
                    render_kpi_card("Normal Flows", f"{res['normal_flows']:,}", "Benign IoT traffic")
                with r3:
                    render_kpi_card("Attacks Detected", f"{res['attack_flows']:,}", "Flagged threats")
                with r4:
                    render_kpi_card("Threat Rate", f"{res['threat_rate']:.1f}%", "Attack share of batch")
                st.dataframe(res["out_df"].head(50), width="stretch", hide_index=True)


# ==============================================================================
# PAGE 3: DASHBOARD
# ==============================================================================
elif active_page == "Dashboard":
    test_rows_n = metrics.get("test_rows", 7554)

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(f"{NUM_CLASSES}-Class Accuracy", f"{metrics['accuracy'] * 100:.2f}%", f"{test_rows_n:,} stratified test flows")
    with k2:
        render_kpi_card("Macro F1-Score", f"{metrics['macro_f1'] * 100:.2f}%", f"Balanced across all {NUM_CLASSES} classes")
    with k3:
        render_kpi_card("Attack vs Normal", f"{metrics['binary_accuracy'] * 100:.2f}%", "Binary intrusion detection")
    with k4:
        render_kpi_card("Feature Audit", "84 → 6", "Verified via MI & Correlation")

    DASH_VIEWS = ["Model Performance & F1 Proof", "Dataset Balance & 84-Col Audit"]
    if "dash_view_nav" not in st.session_state or st.session_state["dash_view_nav"] not in DASH_VIEWS:
        st.session_state["dash_view_nav"] = DASH_VIEWS[0]

    dv_lbl_col, *dv_btn_cols = st.columns([0.9, 1.35, 1.35], gap="small")
    with dv_lbl_col:
        st.markdown('<span class="sub-navbar-label">Analytics View</span>', unsafe_allow_html=True)
    for col, view_name in zip(dv_btn_cols, DASH_VIEWS):
        if col.button(
            view_name,
            key=f"subnav_dash_{view_name}",
            type="primary" if st.session_state["dash_view_nav"] == view_name else "secondary",
            width="stretch",
        ):
            st.session_state["dash_view_nav"] = view_name
            st.rerun()

    dash_view = st.session_state["dash_view_nav"]

    if dash_view == "Model Performance & F1 Proof":
        comp_df = load_csv_cached(COMP_CSV_PATH)
        f1_df = load_csv_cached(F1_BREAKDOWN_CSV_PATH)

        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            if comp_df is not None:
                with st.container(border=True):
                    comp_long = comp_df.melt(
                        id_vars=["Model", "Family"],
                        value_vars=["Accuracy", "Macro_F1", "Binary_Accuracy"],
                        var_name="Metric",
                        value_name="Score",
                    )
                    comp_long["Score (%)"] = (comp_long["Score"] * 100).round(2)
                    bench_chart = style_altair(
                        alt.Chart(comp_long)
                        .mark_bar(cornerRadiusEnd=4)
                        .encode(
                            x=alt.X("Score (%):Q", scale=alt.Scale(domain=[0, 105])),
                            y=alt.Y("Model:N", sort=comp_df["Model"].tolist(), title=""),
                            yOffset="Metric:N",
                            color=alt.Color(
                                "Metric:N",
                                scale=alt.Scale(domain=["Accuracy", "Macro_F1", "Binary_Accuracy"], range=["#38bdf8", "#14b8a6", "#a855f7"]),
                                legend=alt.Legend(orient="top", title=None),
                            ),
                            tooltip=["Model", "Family", "Metric", "Score (%)"],
                        )
                        .properties(height=340, title="10-Model Interactive Benchmark (Accuracy vs Macro F1)")
                    )
                    st.altair_chart(bench_chart, width="stretch", height=360, theme=None)

        with c_right:
            if f1_df is not None:
                with st.container(border=True):
                    f1_plot = f1_df.copy()
                    f1_plot["F1 (%)"] = (f1_plot["F1_Score"] * 100).round(2)
                    f1_plot["Group"] = ["Normal" if c in NORMAL_CLASSES else "Attack" for c in f1_plot["Class"]]
                    f1_chart = style_altair(
                        alt.Chart(f1_plot)
                        .mark_bar(cornerRadiusEnd=5)
                        .encode(
                            x=alt.X("F1 (%):Q", scale=alt.Scale(domain=[0, 105])),
                            y=alt.Y("Class:N", sort="-x", title="", axis=alt.Axis(labelLimit=220)),
                            color=alt.Color(
                                "Group:N",
                                scale=alt.Scale(domain=["Normal", "Attack"], range=["#10b981", "#14b8a6"]),
                                legend=alt.Legend(orient="top", title=None),
                            ),
                            tooltip=["Class", "Support", "Precision", "Recall", "F1 (%)"],
                        )
                        .properties(height=340, title=f"Per-Class F1-Score — {bundle['model_name']}")
                    )
                    st.altair_chart(f1_chart, width="stretch", height=360, theme=None)

        row1_left, row1_right = st.columns([1.15, 1.0], gap="large")
        with row1_left:
            with st.container(border=True):
                st.markdown("**10-Model Benchmark Table (Sorted by Macro F1)**")
                if comp_df is not None:
                    display_comp = comp_df.copy()
                    for col in ["Accuracy", "Macro_F1", "Weighted_F1", "Binary_Accuracy"]:
                        if col in display_comp.columns:
                            display_comp[col] = (display_comp[col] * 100).map(lambda v: f"{v:.2f}%")
                    st.dataframe(display_comp, width="stretch", hide_index=True)

                st.markdown(f"**3-Fold Stratified GridSearchCV Tuning (`{bundle['model_name']}`)**")
                tune_df = load_csv_cached(TUNING_CSV_PATH)
                if tune_df is not None:
                    st.dataframe(tune_df.head(8), width="stretch", hide_index=True)

                st.markdown("**Step-by-Step Per-Class F1 Calculation (`TP`, `FP`, `FN`, `P`, `R`, `F1`)**")
                if f1_df is not None:
                    st.dataframe(f1_df, width="stretch", hide_index=True)

        with row1_right:
            with st.container(border=True):
                if os.path.exists(COMP_IMG_PATH):
                    st.image(COMP_IMG_PATH, caption="Accuracy vs Macro F1-Score Across All 10 Models", width="stretch")
                if os.path.exists(CM_PATH):
                    st.image(CM_PATH, caption=f"Confusion Matrix — {bundle['model_name']} ({test_rows_n:,} Test Flows)", width="stretch")

        fit_df = load_csv_cached(FIT_CSV_PATH)
        if fit_df is not None or os.path.exists(LC_IMG_PATH):
            st.markdown('<div class="panel-header" style="margin-top:0.5rem;">Overfitting &amp; Underfitting Verification</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="panel-sub">Compares Training vs. Unseen Test Macro F1 across all 10 models and inspects the 5-Fold Stratified Learning Curve.</div>',
                unsafe_allow_html=True,
            )
            ov_left, ov_right = st.columns([1.15, 1.0], gap="large")
            with ov_left:
                if fit_df is not None:
                    with st.container(border=True):
                        fit_long = fit_df.melt(
                            id_vars=["Model", "Fit_Diagnosis"],
                            value_vars=["Train_Macro_F1", "Test_Macro_F1"],
                            var_name="Split",
                            value_name="Score",
                        )
                        fit_long["Macro F1 (%)"] = (fit_long["Score"] * 100).round(2)
                        fit_long["Split"] = fit_long["Split"].map({
                            "Train_Macro_F1": "Train Macro F1",
                            "Test_Macro_F1": "Test Macro F1",
                        })
                        fit_chart = style_altair(
                            alt.Chart(fit_long)
                            .mark_bar(cornerRadiusEnd=4)
                            .encode(
                                x=alt.X("Macro F1 (%):Q", scale=alt.Scale(domain=[0, 105])),
                                y=alt.Y("Model:N", sort=fit_df["Model"].tolist(), title=""),
                                yOffset="Split:N",
                                color=alt.Color(
                                    "Split:N",
                                    scale=alt.Scale(domain=["Train Macro F1", "Test Macro F1"], range=["#38bdf8", "#14b8a6"]),
                                    legend=alt.Legend(orient="top", title=None),
                                ),
                                tooltip=["Model", "Split", "Macro F1 (%)", "Fit_Diagnosis"],
                            )
                            .properties(height=280, title="Train vs. Test Macro F1 (Overfitting & Underfitting Check)")
                        )
                        st.altair_chart(fit_chart, width="stretch", height=300, theme=None)

                        fit_disp = fit_df.copy()
                        for col in ["Train_Accuracy", "Test_Accuracy", "Acc_Gap", "Train_Macro_F1", "Test_Macro_F1", "F1_Gap"]:
                            if col in fit_disp.columns:
                                fit_disp[col] = (fit_disp[col] * 100).map(lambda v: f"{v:+.2f}%" if "Gap" in col else f"{v:.2f}%")
                        st.dataframe(fit_disp, width="stretch", hide_index=True)
            with ov_right:
                if os.path.exists(LC_IMG_PATH):
                    with st.container(border=True):
                        st.image(LC_IMG_PATH, caption=f"5-Fold Learning Curve — {bundle['model_name']}", width="stretch")

    else:
        cs_df_raw = load_csv_cached(EDA_CLASS_CSV)
        sel6_df = load_csv_cached(EDA_SEL6_CSV)

        g1, g2 = st.columns(2, gap="large")
        with g1:
            if cs_df_raw is not None:
                with st.container(border=True):
                    dist_long = cs_df_raw.melt(
                        id_vars=["Attack_type"],
                        value_vars=["dedup_pct", "balanced_pct"],
                        var_name="Stage",
                        value_name="Share (%)",
                    )
                    dist_long["Stage"] = dist_long["Stage"].map({
                        "dedup_pct": f"Before Cap ({int(cs_df_raw['dedup_count'].sum()):,})",
                        "balanced_pct": f"After 10^4 Cap ({int(cs_df_raw['balanced_count'].sum()):,})",
                    })
                    dist_chart = style_altair(
                        alt.Chart(dist_long)
                        .mark_bar(cornerRadiusEnd=4)
                        .encode(
                            x="Share (%):Q",
                            y=alt.Y("Attack_type:N", sort=cs_df_raw["Attack_type"].tolist(), title="", axis=alt.Axis(labelLimit=220)),
                            yOffset="Stage:N",
                            color=alt.Color(
                                "Stage:N",
                                scale=alt.Scale(range=["#f97316", "#14b8a6"]),
                                legend=alt.Legend(orient="top", title=None),
                            ),
                            tooltip=["Attack_type", "Stage", "Share (%)"],
                        )
                        .properties(height=330, title="DOS_SYN_Hping Reduction (76.44% → 26.48%)")
                    )
                    st.altair_chart(dist_chart, width="stretch", height=350, theme=None)

        with g2:
            if sel6_df is not None:
                with st.container(border=True):
                    mi_chart = style_altair(
                        alt.Chart(sel6_df)
                        .mark_circle(size=180, opacity=0.92, stroke="#ffffff", strokeWidth=1.5)
                        .encode(
                            x=alt.X("max_class_abs_corr:Q", title="Max Class |Pearson r|"),
                            y=alt.Y("mi_12class:Q", title="Multi-Class Mutual Information (MI)"),
                            color=alt.Color("column_name:N", legend=alt.Legend(title="Selected Predictor")),
                            tooltip=["column_name", "mi_rank", "mi_12class", "max_class_abs_corr", "top_correlated_class", "abs_corr_binary"],
                        )
                        .properties(height=330, title="Selected 6 Predictors: MI vs Target Correlation")
                    )
                    st.altair_chart(mi_chart, width="stretch", height=350, theme=None)

        f_col, c_col = st.columns([1.15, 1.15], gap="large")
        with f_col:
            with st.container(border=True):
                st.markdown("**6 Selected Predictors — Mutual Information &amp; Target Correlation Proof**")
                if sel6_df is not None:
                    show_sel = sel6_df[[
                        "column_name", "mi_rank", "mi_12class", "mi_binary",
                        "max_class_abs_corr", "top_correlated_class", "abs_corr_binary"
                    ]].copy()
                    show_sel["Role"] = [FEATURE_INFO[f][0] for f in show_sel["column_name"]]
                    st.dataframe(show_sel, width="stretch", hide_index=True)

                st.markdown("**Feature Selection Ablation Proof (6 Chosen vs Naive Top-6 MI / Corr)**")
                abl_df = load_csv_cached(EDA_ABLATION_CSV)
                if abl_df is not None:
                    abl_disp = abl_df[["Feature_Set", "Num_Features", "Max_Pairwise_Corr", "Accuracy", "Macro_F1"]].copy()
                    abl_disp["Accuracy"] = (abl_disp["Accuracy"] * 100).map(lambda v: f"{v:.2f}%")
                    abl_disp["Macro_F1"] = (abl_disp["Macro_F1"] * 100).map(lambda v: f"{v:.2f}%")
                    st.dataframe(abl_disp, width="stretch", hide_index=True)

        with c_col:
            with st.container(border=True):
                st.markdown("**Percentage Distribution &amp; Collection Class Weights**")
                if cs_df_raw is not None:
                    cs_df = cs_df_raw.copy()
                    for pct_col in ["raw_pct", "dedup_pct", "balanced_pct"]:
                        if pct_col in cs_df.columns:
                            cs_df[pct_col] = cs_df[pct_col].map(lambda v: f"{v:.2f}%")
                    st.dataframe(cs_df, width="stretch", hide_index=True)

                w_df = load_csv_cached(EDA_WEIGHTS_CSV)
                if w_df is not None:
                    st.markdown("**Preparation Split Counts, Percentages &amp; Balanced Sample Weights**")
                    w_disp = w_df[["Attack_type", "train_count", "train_pct", "test_count", "balanced_weight"]].copy()
                    w_disp["train_pct"] = w_disp["train_pct"].map(lambda v: f"{v:.2f}%")
                    st.dataframe(w_disp, width="stretch", hide_index=True)

        with st.container(border=True):
            st.markdown("**Full 84-Column Audit: Mutual Information (MI) &amp; Correlations Against Target Columns**")
            audit_df = load_csv_cached(EDA_84COLS_CSV)
            if audit_df is not None:
                st.dataframe(
                    audit_df[[
                        "mi_rank", "corr_rank", "column_name", "mi_12class", "mi_binary",
                        "max_class_abs_corr", "top_correlated_class", "abs_corr_binary",
                        "max_corr_with_selected6", "closest_selected_feature", "selection_status"
                    ]],
                    width="stretch",
                    hide_index=True,
                    height=310,
                )

        p1, p2, p3 = st.columns(3, gap="medium")
        for col, fname, caption in [
            (p1, "01_class_distribution.png", "Percentage Distribution (Before vs After DOS_SYN Reduction)"),
            (p2, "02_top_ports.png", "Top Targeted Destination Ports (% Share)"),
            (p3, "03_feature_correlation.png", "6-Feature Correlation Heatmap (Max |r| = 0.39)"),
        ]:
            fpath = os.path.join(PLOTS_DIR, fname)
            if os.path.exists(fpath):
                with col:
                    with st.container(border=True):
                        st.image(fpath, caption=caption, width="stretch")

        p4, p5, p6 = st.columns(3, gap="medium")
        for col, fname, caption in [
            (p4, "04_mi_and_target_correlation.png", "Top 20 by Mutual Information & Target Class Correlation"),
            (p5, "05_all84_mi_vs_corr_proof.png", "All 84 Columns Audit: MI vs Target Correlation"),
            (p6, "06_feature_vs_target_heatmap.png", "Feature vs Target Class Correlation Heatmap"),
        ]:
            fpath = os.path.join(PLOTS_DIR, fname)
            if os.path.exists(fpath):
                with col:
                    with st.container(border=True):
                        st.image(fpath, caption=caption, width="stretch")


# ==============================================================================
# PAGE 4: ABOUT
# ==============================================================================
else:
    a_left, a_right = st.columns([1.25, 1.0], gap="large")

    with a_left:
        with st.container(border=True):
            st.markdown('<div class="panel-header">About the RT-IoT2022 Traffic Monitor Project</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div style="font-size:0.93rem;color:#cbd5e1;line-height:1.68;">
                    <b>Team 2 — Data Science &amp; Analytics (DSA) Main Project</b><br/><br/>
                    This system is a lightweight, real-time Intrusion Detection System (IDS) built on the
                    <b>RT-IoT2022</b> network flow dataset (UCI Machine Learning Repository ID: 942), monitoring
                    <b>{NUM_CLASSES} traffic classes</b>: 3 benign IoT device patterns (<code>Thing_Speak</code>, <code>MQTT_Publish</code>, <code>Wipro_bulb</code>)
                    and 7 major cyberattack types (DoS, DDoS Slowloris, ARP Poisoning, and Nmap scans).
                    <br/><br/>
                    <b>Key Engineering Highlights:</b>
                    <ul>
                        <li><b>Clean Data &amp; Rare-Class Filtering:</b> Deduplicated <code>123,117</code> → <code>117,922</code> flows,
                        dropped ultra-rare ambiguous classes (<code>Metasploit_Brute_Force_SSH</code> &amp; <code>NMAP_FIN_SCAN</code>, 64 rows),
                        and capped majority <code>DOS_SYN_Hping</code> from <code>90,089</code> (10^5) down to <code>10,000</code> (10^4),
                        forming a clean <code>37,769</code>-row dataset across <b>10 classes</b>.</li>
                        <li><b>Balanced Class Weighting:</b> Computed inverse-frequency weights <code>w_c = N / (K · N_c)</code>
                        during both collection and stratified 80/20 preparation.</li>
                        <li><b>Leakage-Free 84 → 6 Reduction:</b> Dropped row-index leakage (<code>Unnamed: 0</code>),
                        constant zero-variance columns (<code>bwd_URG_flag_count</code>), and ephemeral source ports (<code>id.orig_p</code>),
                        retaining 6 orthogonal predictors verified by Mutual Information &amp; ablation testing.</li>
                        <li><b>Validated Performance:</b> Confirmed <b>{bundle['model_name']}</b> achieving
                        <b>{primary_metrics['accuracy']*100:.2f}%</b> {NUM_CLASSES}-class accuracy, <b>{primary_metrics['macro_f1']*100:.2f}%</b> Macro F1,
                        and <b>{primary_metrics['binary_accuracy']*100:.2f}%</b> binary intrusion detection accuracy.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with a_right:
        with st.container(border=True):
            st.markdown('<div class="panel-header">Technology Stack &amp; Architecture</div>', unsafe_allow_html=True)
            st.markdown(
                """
                <div style="margin-bottom:0.9rem;">
                    <span class="tech-chip">Python 3</span>
                    <span class="tech-chip">scikit-learn</span>
                    <span class="tech-chip">pandas &amp; NumPy</span>
                    <span class="tech-chip">Altair &amp; Matplotlib</span>
                    <span class="tech-chip">Streamlit UI</span>
                    <span class="tech-chip">SQLite Warehouse</span>
                    <span class="tech-chip">Joblib Serialization</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Dataset & Split Summary**")
            about_stats = pd.DataFrame([
                {"Stage": "Raw Dataset (RT_IOT2022.csv)", "Rows": "123,117", "Columns": "85"},
                {"Stage": "Deduplicated & 10-Class Filter", "Rows": "117,858", "Columns": "85 (dropped Metasploit/FIN)"},
                {"Stage": "Balanced Dataset (DOS_SYN=10k)", "Rows": "37,769", "Columns": "8 (6 features + target + weight)"},
                {"Stage": "Training Split (80% Stratified)", "Rows": f"{primary_metrics.get('train_rows', 30215):,}", "Columns": "Weighted (sample_weight)"},
                {"Stage": "Test Split (20% Unseen)", "Rows": f"{primary_metrics.get('test_rows', 7554):,}", "Columns": "Unweighted evaluation"},
            ])
            st.dataframe(about_stats, width="stretch", hide_index=True)

    with st.container(border=True):
        st.markdown('<div class="panel-header">The 6 Selected Network Flow Predictors</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-sub">Each selected feature captures a distinct physical behavior with low inter-feature correlation (max |r| = 0.39).</div>', unsafe_allow_html=True)

        for row_feats in (FEATURES[:3], FEATURES[3:]):
            cols = st.columns(3, gap="medium")
            for col, feat in zip(cols, row_feats):
                title, desc, why = FEATURE_INFO[feat]
                with col:
                    st.markdown(
                        f"""
                        <div class="info-card">
                            <div class="info-card-title">{title}</div>
                            <div class="info-card-body">
                                <code>{feat}</code><br/>
                                <b>Meaning:</b> {desc}<br/>
                                <b>Security Role:</b> {why}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
