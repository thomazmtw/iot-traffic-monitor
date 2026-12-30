"""PART 4 (Member 4): Streamlit web app and unified command-line entry point.

  streamlit run src/part4_app.py          # web app
  python src/part4_app.py --mode all      # run parts 1 -> 2 -> 3
"""
import argparse, base64, io, os, sys
import altair as alt
import joblib
import pandas as pd
import streamlit as st
from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
from sklearn.ensemble import ExtraTreesClassifier

from part1_data_cleaning import BASE_DIR, EXCLUDED_CLASSES, TARGET_COL, run_part1_clean
from part2_eda_etl import run_part2_etl
from part3_model_training import run_part3_train


# ==============================================================================
# PART 4 (TEAM MEMBER 4): FULL STREAMLIT WEB APP & UNIFIED ENTRY POINT
#                         (Home, Test & Results, Dashboard, About)
# ==============================================================================
FEATURE_INFO = {
    "flow_pkts_payload.avg": ("Avg Packet Payload (bytes)", "Mean payload bytes per packet", "Separates empty scan probes from data flows"),
    "id.resp_p": ("Destination Port (id.resp_p)", "Target port (21 FTP, 22 SSH, 53 DNS, 1883 MQTT)", "Identifies targeted IoT protocols & services"),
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


@st.cache_data
def _img_b64(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return ""


@st.cache_resource
def _load_bundle(path):
    return joblib.load(path)


@st.cache_resource
def _load_extratrees(train_path, features):
    if not os.path.exists(train_path):
        return None
    tr = pd.read_csv(train_path)
    sw = tr["sample_weight"].values if "sample_weight" in tr.columns else None
    return ExtraTreesClassifier(100, random_state=42, n_jobs=-1).fit(tr[features], tr["target_id"], sample_weight=sw)


@st.cache_data
def _load_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def parse_pasted_traffic(raw_text: str, raw_cols_85, features):
    """Parse pasted 85, 84, 83, or 6-column rows (CSV/TSV/space) into the 6 model inputs."""
    lines = [ln.strip().rstrip("\t,") for ln in raw_text.strip().splitlines() if ln.strip().rstrip("\t,")]
    if not lines:
        raise ValueError("Please paste at least one row of network traffic data.")
    sep = "\t" if "\t" in lines[0] else ("," if "," in lines[0] else r"\s+")
    has_hdr = any(t in lines[0] for t in ("flow_pkts_payload.avg", "id.resp_p", "Unnamed: 0", TARGET_COL))
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=0 if has_hdr else None)
    if not has_hdr:
        n = df.shape[1]
        if raw_cols_85 and n == len(raw_cols_85):
            df.columns = raw_cols_85
        elif raw_cols_85 and n == len(raw_cols_85) - 1:
            df.columns = raw_cols_85[:-1] if str(df.iloc[0, 3]).strip().lower() in ("tcp", "udp", "icmp") else raw_cols_85[1:]
        elif raw_cols_85 and n == len(raw_cols_85) - 2:
            df.columns = raw_cols_85[1:-1]
        elif n == len(features):
            df.columns = features
        else:
            raise ValueError(f"Detected {n} columns without header; paste 85, 84, 83, or 6 columns.")
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    actual = df[TARGET_COL].astype(str).tolist() if TARGET_COL in df.columns else None
    X = df[features].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError("Non-numeric or missing values found in extracted features.")
    return X, df.shape[1], actual


def _style_altair(chart):
    return (
        chart.configure(background="transparent").configure_view(strokeWidth=0)
        .configure_axis(labelColor="#cbd5e1", titleColor="#e2e8f0", gridColor="rgba(148,163,184,0.14)")
        .configure_legend(labelColor="#cbd5e1", titleColor="#f8fafc").configure_title(color="#f8fafc", fontSize=14, anchor="start")
    )


def _kpi_card(label: str, value: str, sub: str):
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)


def _render_verdict(pred_id, probs, enc, normal_classes, actual_label=None):
    lbl = enc.inverse_transform([pred_id])[0]
    is_norm = lbl in normal_classes
    conf = float(probs[pred_id]) * 100
    norm_p = sum(float(p) for c, p in zip(enc.classes_, probs) if c in normal_classes) * 100
    atk_p = 100.0 - norm_p
    stroke = "#10b981" if atk_p < 30 else ("#f59e0b" if atk_p < 65 else "#ef4444")
    risk_lbl = "LOW THREAT" if atk_p < 30 else ("ELEVATED" if atk_p < 65 else "CRITICAL THREAT")
    c_cls, b_cls = ("verdict-normal", "badge-normal") if is_norm else ("verdict-attack", "badge-attack")
    s_txt = "Normal IoT Traffic" if is_norm else "Cyberattack Detected"
    act_html = f"<br/>Actual Label: <b>{actual_label}</b>" if actual_label else ""

    c_v, c_g = st.columns([1.45, 1.0], gap="medium")
    with c_v:
        st.markdown(f'<div class="verdict-card {c_cls}"><span class="verdict-badge {b_cls}">{s_txt}</span>'
                    f'<div class="verdict-class">{lbl}</div><div style="font-size:0.93rem;">Confidence: <b>{conf:.2f}%</b> | '
                    f'Normal Prob: <b>{norm_p:.2f}%</b>{act_html}</div></div>', unsafe_allow_html=True)
    with c_g:
        st.markdown(
            f'<div style="background:rgba(15,24,44,0.72);border:1px solid rgba(148,163,184,0.22);border-radius:14px;padding:0.85rem;text-align:center;">'
            f'<div style="font-size:0.75rem;color:#94a3b8;font-weight:700;">ATTACK RISK GAUGE</div>'
            f'<svg viewBox="0 0 200 115" style="width:100%;max-width:220px;"><path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="15" stroke-linecap="round"/>'
            f'<path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="{stroke}" stroke-width="15" stroke-linecap="round" stroke-dasharray="251.2" stroke-dashoffset="{251.2*(1-atk_p/100):.2f}"/>'
            f'<text x="100" y="84" text-anchor="middle" fill="#fff" font-size="24" font-weight="800">{atk_p:.1f}%</text>'
            f'<text x="100" y="103" text-anchor="middle" fill="{stroke}" font-size="10.5" font-weight="700">{risk_lbl}</text></svg></div>',
            unsafe_allow_html=True,
        )
    pdf = pd.DataFrame({"Traffic Class": enc.classes_, "Probability (%)": (probs * 100).round(2),
                        "Group": ["Normal" if c in normal_classes else "Attack" for c in enc.classes_]}).sort_values("Probability (%)", ascending=False).head(5)
    ch = _style_altair(alt.Chart(pdf).mark_bar(cornerRadiusEnd=6).encode(
        x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 105])),
        y=alt.Y("Traffic Class:N", sort="-x", title="", axis=alt.Axis(labelLimit=220)),
        color=alt.Color("Group:N", scale=alt.Scale(domain=["Normal", "Attack"], range=["#10b981", "#ef4444"]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["Traffic Class", "Group", "Probability (%)"],
    ).properties(height=210, title="Top 5 Predicted Class Probabilities"))
    st.altair_chart(ch, width="stretch", height=230, theme=None)


def run_part4_streamlit_app():
    """Run Part 4: Full 4-page Streamlit SOC Web Application."""
    st.set_page_config(page_title="Traffic Monitor | IoT IDS", page_icon="🛡️", layout="wide")
    bg_b64 = _img_b64(os.path.join(BASE_DIR, "assets", "cyber_bg.jpg"))
    logo_b64 = _img_b64(os.path.join(BASE_DIR, "assets", "logo.jpg"))
    hero_b64 = _img_b64(os.path.join(BASE_DIR, "assets", "iot_hero.jpg"))
    bg_css = (f'background-image: linear-gradient(180deg, rgba(8,13,25,0.74), rgba(9,17,32,0.88)), url("data:image/jpeg;base64,{bg_b64}");'
              if bg_b64 else "background: radial-gradient(circle at top right, #122940 0%, #091120 65%);")

    st.markdown(f"""
    <style>
    @keyframes bgGridDrift {{ 0% {{ transform: translate3d(0,0,0); }} 100% {{ transform: translate3d(56px,56px,0); }} }}
    @keyframes bgAuroraShift {{ 0%,100% {{ transform: translate3d(-4%,-3%,0) scale(1); opacity:.72; }} 50% {{ transform: translate3d(5%,4%,0) scale(1.12); opacity:1; }} }}
    @keyframes scanBeam {{ 0% {{ top:-15%; opacity:0; }} 20%,80% {{ opacity:.85; }} 100% {{ top:105%; opacity:0; }} }}
    .stApp {{ {bg_css} background-size:cover; background-attachment:fixed; overflow-x:hidden; }}
    .cyber-bg-anim {{ position:fixed; inset:0; pointer-events:none; z-index:0; overflow:hidden; }}
    .cyber-bg-grid {{ position:absolute; inset:-56px; background-image:linear-gradient(rgba(45,212,191,.11) 1px,transparent 1px),linear-gradient(90deg,rgba(56,189,248,.11) 1px,transparent 1px); background-size:56px 56px; animation:bgGridDrift 8s linear infinite; }}
    .cyber-bg-aurora {{ position:absolute; inset:-15%; background:radial-gradient(circle at 18% 24%,rgba(20,184,166,.24),transparent 40%),radial-gradient(circle at 82% 76%,rgba(56,189,248,.20),transparent 42%); animation:bgAuroraShift 11s ease-in-out infinite; }}
    section.main, header[data-testid="stHeader"] {{ position:relative; z-index:2; }}
    section.main > div.block-container {{ padding-top:1.2rem; max-width:1280px; }}
    section[data-testid="stSidebar"] {{ background:rgba(10,17,32,.92); backdrop-filter:blur(14px); border-right:1px solid rgba(45,212,191,.18); }}
    .top-navbar-brand {{ display:flex; align-items:center; gap:.7rem; }}
    .top-navbar-logo {{ width:44px; height:44px; border-radius:11px; border:1.5px solid rgba(94,234,212,.55); object-fit:cover; }}
    .top-navbar-title {{ font-size:1.48rem; font-weight:800; color:#fff; }}
    div[data-testid="stHorizontalBlock"]:has(.top-navbar-brand), div[data-testid="stHorizontalBlock"]:has(.sub-navbar-label) {{
        background:rgba(15,24,44,.86); backdrop-filter:blur(12px); border:1px solid rgba(45,212,191,.24); border-radius:15px; padding:.5rem .85rem; margin-bottom:1rem; align-items:center;
    }}
    .sub-navbar-label {{ font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.08em; color:#94a3b8; }}
    .home-showcase {{ background:linear-gradient(135deg,rgba(13,22,42,.90),rgba(15,34,60,.86),rgba(13,148,136,.24)); border:1px solid rgba(45,212,191,.30); border-radius:20px; padding:1.75rem 1.95rem; }}
    .hero-title {{ font-size:2.65rem; font-weight:800; color:#fff; line-height:1.1; }}
    .hero-pill {{ display:inline-block; background:rgba(20,184,166,.16); border:1px solid rgba(45,212,191,.35); color:#99f6e4; padding:.26rem .78rem; border-radius:999px; font-size:.78rem; font-weight:600; margin-right:.4rem; }}
    .hero-frame {{ position:relative; overflow:hidden; border-radius:16px; border:1.5px solid rgba(56,189,248,.45); }}
    .hero-frame img {{ width:100%; display:block; }}
    .scan-line {{ position:absolute; left:0; width:100%; height:16%; background:linear-gradient(180deg,transparent,rgba(56,189,248,.3),rgba(94,234,212,.75)); border-bottom:2px solid #5eead4; animation:scanBeam 3.4s linear infinite; }}
    .kpi-card {{ background:rgba(17,28,51,.82); border:1px solid rgba(148,163,184,.22); border-top:3px solid #14b8a6; border-radius:14px; padding:1rem 1.2rem; margin-bottom:.85rem; }}
    .kpi-label {{ font-size:.74rem; text-transform:uppercase; color:#94a3b8; font-weight:700; }}
    .kpi-value {{ font-size:1.6rem; font-weight:800; color:#f8fafc; }}
    .kpi-sub {{ font-size:.78rem; color:#5eead4; }}
    .verdict-card {{ border-radius:14px; padding:1.25rem; margin-bottom:.85rem; }}
    .verdict-normal {{ background:linear-gradient(135deg,rgba(6,78,59,.88),rgba(16,185,129,.26)); border:1.5px solid #10b981; color:#ecfdf5; }}
    .verdict-attack {{ background:linear-gradient(135deg,rgba(127,29,29,.90),rgba(239,68,68,.28)); border:1.5px solid #ef4444; color:#fef2f2; }}
    .verdict-badge {{ display:inline-block; font-size:.74rem; font-weight:800; padding:.24rem .72rem; border-radius:999px; margin-bottom:.5rem; color:#fff; }}
    .badge-normal {{ background:#10b981; }} .badge-attack {{ background:#ef4444; }}
    .verdict-class {{ font-size:1.7rem; font-weight:800; color:#fff; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{ background:rgba(15,24,44,.78); border:1px solid rgba(148,163,184,.22)!important; border-radius:16px!important; }}
    </style><div class="cyber-bg-anim"><div class="cyber-bg-grid"></div><div class="cyber-bg-aurora"></div></div>""", unsafe_allow_html=True)

    model_path = os.path.join(BASE_DIR, "models", "iot_ids_model.joblib")
    if not os.path.exists(model_path):
        st.error("Model missing. Run: python src/part4_app.py --mode all")
        st.stop()

    bundle = _load_bundle(model_path)
    primary_model, features, enc = bundle["model"], bundle["features"], bundle["target_encoder"]
    normal_classes, primary_metrics = set(bundle["normal_classes"]), bundle["metrics"]
    presets, raw_85, raw_cols_85 = bundle.get("sample_presets", {}), bundle.get("raw_85_samples", {}), bundle.get("raw_columns_85", [])
    n_cls = len(enc.classes_)
    et_model = _load_extratrees(os.path.join(BASE_DIR, "data", "ready", "train.csv"), features)
    comp_df = _load_csv(os.path.join(BASE_DIR, "outputs", "model_comparison.csv"))
    et_metrics = dict(primary_metrics)
    if comp_df is not None and "ExtraTrees" in comp_df["Model"].values:
        r = comp_df[comp_df["Model"] == "ExtraTrees"].iloc[0]
        et_metrics.update({"accuracy": float(r["Accuracy"]), "macro_f1": float(r["Macro_F1"]), "binary_accuracy": float(r["Binary_Accuracy"])})

    opts = [f"{bundle['model_name']} (Macro F1 #1)", "ExtraTrees (Weighted — Accuracy #1)"] if et_model else [bundle["model_name"]]
    with st.sidebar:
        st.markdown(f"<div style='font-size:1.38rem;font-weight:800;color:#fff;'>Traffic Monitor</div>", unsafe_allow_html=True)
        st.caption("Team 2 — DSA Main Project")
        eng = st.selectbox("Active Detection Model", opts)
        model, active_name, metrics = (et_model, "ExtraTrees (Weighted)", et_metrics) if (eng.startswith("ExtraTrees") and et_model) else (primary_model, bundle["model_name"], primary_metrics)
        st.info(f"**{active_name}**\n\nAccuracy: **{metrics['accuracy']*100:.2f}%** | Macro F1: **{metrics['macro_f1']*100:.2f}%** | Binary: **{metrics['binary_accuracy']*100:.2f}%**")
        for i, f in enumerate(features, 1):
            st.caption(f"{i}. `{f}`")

    # Top Icon-Free Navigation Bar
    NAV = ["Home", "Test & Results", "Dashboard", "About"]
    if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV:
        st.session_state["active_page"] = "Home"
    c_brand, *nav_cols = st.columns([2.2, 1.0, 1.25, 1.05, 1.0], gap="small")
    with c_brand:
        l_html = f'<img src="data:image/jpeg;base64,{logo_b64}" class="top-navbar-logo"/>' if logo_b64 else ""
        st.markdown(f'<div class="top-navbar-brand">{l_html}<span class="top-navbar-title">IoT Traffic Monitor</span></div>', unsafe_allow_html=True)
    for col, pname in zip(nav_cols, NAV):
        if col.button(pname, key=f"nav_{pname}", type="primary" if st.session_state["active_page"] == pname else "secondary", width="stretch"):
            st.session_state["active_page"] = pname
            st.rerun()
    page = st.session_state["active_page"]

    if page == "Home":
        l_in = f'<img src="data:image/jpeg;base64,{logo_b64}" style="width:66px;height:66px;border-radius:16px;border:1.5px solid #5eead4;object-fit:cover;"/>' if logo_b64 else ""
        hl, hr = st.columns([1.15, 1.0], gap="large", vertical_alignment="center")
        with hl:
            st.markdown(f'<div class="home-showcase"><div style="display:flex;align-items:center;gap:1rem;margin-bottom:.9rem;">{l_in}'
                        f'<div><div class="hero-title">IoT Traffic Monitor</div><div style="color:#5eead4;font-weight:600;">Real-Time Intrusion Detection System</div></div></div>'
                        f'<p style="color:#cbd5e1;">Detect cyberattacks across smart IoT networks using <b>6 key flow signals</b>. Use <b>Test &amp; Results</b> to inspect traffic or <b>Dashboard</b> for analytics.</p>'
                        f'<span class="hero-pill">Model: {active_name}</span><span class="hero-pill">Accuracy: {metrics["accuracy"]*100:.2f}%</span><span class="hero-pill">Macro F1: {metrics["macro_f1"]*100:.2f}%</span></div>', unsafe_allow_html=True)
        with hr:
            if hero_b64:
                st.markdown(f'<div class="hero-frame"><img src="data:image/jpeg;base64,{hero_b64}"/><div class="scan-line"></div></div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3, gap="medium")
        with m1: _kpi_card("Monitored Classes", f"{n_cls} Classes", f"{len(normal_classes)} Normal • {n_cls - len(normal_classes)} Attacks")
        with m2: _kpi_card("Input Optimization", "85 → 6", "Auto-filtered lightweight features")
        with m3: _kpi_card("Attack Detection", f"{metrics['binary_accuracy']*100:.2f}%", "Normal vs Attack split")

    elif page == "Test & Results":
        MODES = ["Single Flow Test", "Batch CSV Scanner", "Test Result"]
        if "test_mode_nav" not in st.session_state or st.session_state["test_mode_nav"] not in MODES:
            st.session_state["test_mode_nav"] = MODES[0]
        lbl_c, *m_cols = st.columns([0.9, 1.2, 1.2, 1.0], gap="small")
        lbl_c.markdown('<span class="sub-navbar-label">Input Mode</span>', unsafe_allow_html=True)
        for col, m_name in zip(m_cols, MODES):
            if col.button(m_name, key=f"sub_{m_name}", type="primary" if st.session_state["test_mode_nav"] == m_name else "secondary", width="stretch"):
                st.session_state["test_mode_nav"] = m_name
                st.rerun()

        mode = st.session_state["test_mode_nav"]
        if mode == "Single Flow Test":
            c_ind, c_paste = st.columns([1.0, 1.08], gap="large")
            with c_ind, st.container(border=True):
                st.subheader("1. Independent 6-Feature Input")
                choice = st.selectbox("Preset", ["Custom Input"] + list(presets.keys()), format_func=lambda k: PRESET_LABELS.get(k, k))
                defs = presets.get(choice, {f: 0.0 for f in features})
                if st.session_state.get("ind_preset") != choice:
                    for f in features: st.session_state[f"ind_{f}"] = float(defs[f])
                    st.session_state["ind_preset"] = choice
                with st.form("ind_form"):
                    c1, c2 = st.columns(2)
                    u_in = {f: (c1 if i % 2 == 0 else c2).number_input(FEATURE_INFO[f][0], min_value=0.0, format="%.4f", key=f"ind_{f}") for i, f in enumerate(features)}
                    b1, b2 = st.columns([2, 1])
                    ind_go = b1.form_submit_button("Analyze 6-Feature Flow", width="stretch")
                    b2.form_submit_button("Reset to 0", on_click=lambda: [st.session_state.__setitem__(f"ind_{f}", 0.0) for f in features], width="stretch")
            with c_paste, st.container(border=True):
                st.subheader("2. Copy-Paste Data (85-Col or 6-Col)")
                if "raw85" not in st.session_state:
                    st.session_state["raw85"] = raw_85.get("DOS_SYN_Hping", "")
                b_cols = st.columns(4)
                for bc, (bl, bk) in zip(b_cols, [("MQTT (85)", "MQTT_Publish"), ("ThingSpeak", "Thing_Speak"), ("SYN Flood", "DOS_SYN_Hping"), ("Nmap Xmas", "NMAP_XMAS_TREE_SCAN")]):
                    if bc.button(bl, key=f"q_{bk}", width="stretch"): st.session_state["raw85"] = raw_85.get(bk, "")
                raw_txt = st.text_area("Paste Row(s)", key="raw85", height=160)
                a1, a2 = st.columns([2, 1])
                paste_go = a1.button("Filter & Predict", key="go_85", width="stretch")
                a2.button("Clear Input", key="clr_85", on_click=lambda: st.session_state.__setitem__("raw85", ""), width="stretch")

            err = None
            if ind_go:
                X_in = pd.DataFrame([u_in])[features]
                st.session_state["last_res"] = {"kind": "single", "src": "Independent Input", "pid": int(model.predict(X_in)[0]), "probs": model.predict_proba(X_in)[0], "X": X_in, "ncols": len(features), "actual": None}
            elif paste_go:
                try:
                    X_p, nc, act = parse_pasted_traffic(raw_txt, raw_cols_85, features)
                    pids, prbs = model.predict(X_p), model.predict_proba(X_p)
                    if len(X_p) == 1:
                        st.session_state["last_res"] = {"kind": "single", "src": "Copy-Paste Data", "pid": int(pids[0]), "probs": prbs[0], "X": X_p, "ncols": nc, "actual": act[0] if act else None}
                    else:
                        out = X_p.assign(Predicted_Class=enc.inverse_transform(pids))
                        st.session_state["last_res"] = {"kind": "multi", "src": "Copy-Paste Data", "out": out, "ncols": nc}
                except ValueError as e:
                    err = str(e)
            with st.container(border=True):
                st.subheader("Detection Verdict & Result")
                res = st.session_state.get("last_res")
                if err: st.error(err)
                elif res and res["kind"] == "single":
                    _render_verdict(res["pid"], res["probs"], enc, normal_classes, res["actual"])
                    st.dataframe(res["X"], width="stretch", hide_index=True)
                elif res and res["kind"] == "multi":
                    st.dataframe(res["out"], width="stretch", hide_index=True)
                else:
                    st.info("Enter values on the left or paste a row on the right, then click Predict.")
        elif mode == "Batch CSV Scanner":
            up = st.file_uploader("Upload 85-col or 6-col CSV", type=["csv"])
            if up:
                bdf = pd.read_csv(up)
                X_b = bdf[features].apply(pd.to_numeric, errors="coerce").fillna(0.0)
                pids = model.predict(X_b); lbls = enc.inverse_transform(pids)
                out = X_b.assign(Predicted_Class=lbls, Status=["Normal" if c in normal_classes else "Attack" for c in lbls])
                st.session_state["last_res"] = {"kind": "multi", "src": "Batch CSV Scanner", "out": out, "ncols": bdf.shape[1]}
                st.dataframe(out.head(25), width="stretch", hide_index=True)
                st.download_button("Download Predictions CSV", out.to_csv(index=False), "iot_predictions.csv", "text/csv")
        else:
            res = st.session_state.get("last_res")
            if not res: st.info("Run a prediction first to view the saved result.")
            elif res["kind"] == "single": _render_verdict(res["pid"], res["probs"], enc, normal_classes, res["actual"])
            else: st.dataframe(res["out"], width="stretch", hide_index=True)

    elif page == "Dashboard":
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1: _kpi_card(f"{n_cls}-Class Accuracy", f"{metrics['accuracy']*100:.2f}%", f"{metrics.get('test_rows', 7554):,} test flows")
        with k2: _kpi_card("Macro F1-Score", f"{metrics['macro_f1']*100:.2f}%", f"Balanced across {n_cls} classes")
        with k3: _kpi_card("Attack vs Normal", f"{metrics['binary_accuracy']*100:.2f}%", "Binary intrusion detection")
        with k4: _kpi_card("Feature Audit", "84 → 6", "Verified via MI & Corr")
        for p in ("model_comparison.csv", "overfit_underfit_report.csv", "tuning_results.csv", "f1_calculation_breakdown.csv"):
            df_p = _load_csv(os.path.join(BASE_DIR, "outputs", p))
            if df_p is not None: st.subheader(p); st.dataframe(df_p, width="stretch", hide_index=True)
        for img in ("model_comparison.png", "confusion_matrix.png", "learning_curve.png"):
            ip = os.path.join(BASE_DIR, "outputs", img)
            if os.path.exists(ip): st.image(ip, width="stretch")
        for p in ("selected_6_features_proof.csv", "feature_selection_ablation.csv", "class_summary.csv", "class_weights.csv", "all_84_columns_mi_correlation.csv"):
            df_e = _load_csv(os.path.join(BASE_DIR, "outputs", "eda", "tables", p))
            if df_e is not None: st.subheader(p); st.dataframe(df_e, width="stretch", hide_index=True)

    else:
        st.subheader("About RT-IoT2022 Traffic Monitor (10-Class System)")
        st.write(f"Dropped ultra-rare classes ({', '.join(EXCLUDED_CLASSES)}), capped `DOS_SYN_Hping` at 10,000, weighted classes during collection & 80/20 preparation, and trained 10 models on 6 orthogonal features.")
        st.dataframe(pd.DataFrame([{"Feature": f, "Meaning": FEATURE_INFO[f][0], "Role": FEATURE_INFO[f][2]} for f in features]), width="stretch", hide_index=True)


def print_team_split_guide():
    """Print the 4-part team split map for dividing this combined file."""
    print("=" * 84)
    print("RT-IoT2022 COMPLETE COMBINED CODEBASE — 4-PART TEAM SPLIT GUIDE")
    print("=" * 84)
    print("  PART 1 (Member 1): Setup, Cleaning, Rare-Class Drop, DOS_SYN Cap & Weights")
    print("                     -> clean_and_balance_dataset(), run_part1_clean()")
    print("  PART 2 (Member 2): 84-Col MI/Corr Audit, Ablation, EDA Plots & ETL -> SQLite")
    print("                     -> analyze_all_84_columns(), prepare_weighted_splits(), run_part2_etl()")
    print("  PART 3 (Member 3): 10-Model Benchmark, Overfit Check, Learning Curve & F1 Proof")
    print("                     -> compute_f1_metrics_step_by_step(), run_part3_train()")
    print("  PART 4 (Member 4): Streamlit Web App (Home, Test & Results, Dashboard, About)")
    print("                     -> parse_pasted_traffic(), run_part4_streamlit_app()")
    print("\nRun individually: --mode part1 | part2 | part3 | all | app (or streamlit run)")


if __name__ == "__main__":
    if get_script_run_ctx() is not None or st.runtime.exists():
        run_part4_streamlit_app()
    else:
        ap = argparse.ArgumentParser(description="Combined RT-IoT2022 Codebase (4 Team Parts)")
        ap.add_argument("--mode", choices=["summary", "part1", "part2", "part3", "all", "app"], default="summary")
        mode = ap.parse_args().mode
        if mode == "summary":
            print_team_split_guide()
        elif mode == "part1":
            run_part1_clean()
        elif mode == "part2":
            run_part2_etl()
        elif mode == "part3":
            run_part3_train()
        elif mode == "all":
            run_part1_clean(); run_part2_etl(); run_part3_train()
        elif mode == "app":
            from streamlit.web import cli as stcli
            sys.argv = ["streamlit", "run", os.path.abspath(__file__)]
            sys.exit(stcli.main())
