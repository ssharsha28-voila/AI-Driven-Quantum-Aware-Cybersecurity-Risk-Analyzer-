from pathlib import Path
from datetime import datetime
import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from auth import logout_button, require_login
from quantum_engine import (
    RATING_ORDER,
    icon,
    assess_attack,
    init_quantum_state,
    refresh_inventory,
    render_quantum_page,
)


# ==================================================
# FILE CONNECTIONS
# ==================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "results" / "demo_model_top20_new"

MODEL_PATH = MODEL_DIR / "model.joblib"
IMPUTER_PATH = MODEL_DIR / "imputer.joblib"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

DATA_FILE = "cic_test_stream.csv"
DATA_PATH = BASE_DIR / DATA_FILE

STREAM_BENIGN = 300
STREAM_PER_ATTACK = 25

# Dashboard indicators: all are genuine inputs from the supplied top-20 model.
# They are selected for interpretability and useful traffic-behaviour coverage,
# not presented as a ranking of the model's learned feature importances.
DISPLAY_FEATURES = [
    {"column": "Flow Packets/s", "label": "Packet rate", "unit": "packets/s"},
    {"column": "Fwd Packets/s", "label": "Forward packet rate", "unit": "packets/s"},
    {"column": "Bwd Packets/s", "label": "Backward packet rate", "unit": "packets/s"},
    {"column": "Flow Duration", "label": "Flow duration", "unit": "µs"},
    {"column": "Flow IAT Mean", "label": "Mean inter-arrival time", "unit": "µs"},
]


# ==================================================
# STREAMLIT CONFIGURATION
# ==================================================
st.set_page_config(
    page_title="Quantum-Aware Security Monitor",
    page_icon="🛡️",
    layout="wide",
)


# ==================================================
# THEME  (dark / red, monospace, corner-bracket cards)
# ==================================================
ACCENT = "#e8341c"
ACCENT_SOFT = "rgba(232, 52, 28, 0.14)"
OK_COLOR = "#2ecc8f"
WARN_COLOR = "#f5a524"
TEXT_DIM = "#8b8486"

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Inter:wght@400;500;600&display=swap');

:root {
    --bg: #070304;
    --panel: #100a0b;
    --panel-2: #160d0e;
    --line: rgba(255, 255, 255, 0.08);
    --accent: #e8341c;
    --accent-soft: rgba(232, 52, 28, 0.14);
    --text: #f3eeee;
    --dim: #8b8486;
    --ok: #2ecc8f;
    --warn: #f5a524;
}

/* ---------- base ---------- */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
    color: var(--text);
}
.stApp {
    background:
        radial-gradient(900px 500px at 85% -10%, rgba(232, 52, 28, 0.20), transparent 60%),
        radial-gradient(700px 400px at -10% 110%, rgba(232, 52, 28, 0.10), transparent 60%),
        var(--bg);
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }

h1, h2, h3, h4 { font-family: 'JetBrains Mono', monospace !important; letter-spacing: -0.01em; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {
    background: #0a0506;
    border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
    text-transform: uppercase;
    letter-spacing: 0.18em;
    color: var(--dim);
    font-weight: 500;
}

/* ---------- buttons ---------- */
.stButton > button {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    border-radius: 2px;
    border: 1px solid var(--line);
    background: var(--panel-2);
    color: var(--text);
    padding: 0.6rem 1rem;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    border-color: var(--accent);
    color: #fff;
    background: var(--accent-soft);
}
.stButton > button[kind="primary"] {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
    font-weight: 700;
}
.stButton > button[kind="primary"]:hover {
    background: #ff4a30;
    box-shadow: 0 0 24px rgba(232, 52, 28, 0.45);
}

/* ---------- metric cards with corner brackets ---------- */
div[data-testid="stMetric"] {
    position: relative;
    background: linear-gradient(180deg, var(--panel-2), var(--panel));
    border: 1px solid var(--line);
    padding: 1.1rem 1.2rem;
    border-radius: 2px;
}
div[data-testid="stMetric"]::before,
div[data-testid="stMetric"]::after {
    content: "";
    position: absolute;
    width: 10px; height: 10px;
    border: 1px solid var(--accent);
}
div[data-testid="stMetric"]::before { top: -1px; left: -1px; border-right: 0; border-bottom: 0; }
div[data-testid="stMetric"]::after  { bottom: -1px; right: -1px; border-left: 0; border-top: 0; }
div[data-testid="stMetricLabel"] p {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem !important;
    text-transform: uppercase;
    letter-spacing: 0.16em;
    color: var(--dim);
}
div[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 1.9rem;
}

/* ---------- hero ---------- */
.hero {
    position: relative;
    border: 1px solid var(--line);
    background:
        radial-gradient(600px 260px at 90% 0%, rgba(232, 52, 28, 0.28), transparent 65%),
        linear-gradient(180deg, #120a0b, #0b0607);
    padding: 1.8rem 2rem;
    margin-bottom: 1.4rem;
    border-radius: 2px;
}
.hero::before, .hero::after {
    content: ""; position: absolute; width: 14px; height: 14px; border: 1px solid var(--accent);
}
.hero::before { top: -1px; left: -1px; border-right: 0; border-bottom: 0; }
.hero::after  { bottom: -1px; right: -1px; border-left: 0; border-top: 0; }
.eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: var(--dim);
    display: flex; align-items: center; gap: 0.6rem;
}
.dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 10px var(--accent);
    animation: pulse 1.6s infinite;
}
.dot.paused { background: var(--warn); box-shadow: 0 0 10px var(--warn); animation: none; }
@keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
.hero h1 {
    font-size: 2.3rem;
    line-height: 1.1;
    font-weight: 700;
    text-transform: uppercase;
    margin: 0.7rem 0 0.5rem 0;
    padding: 0;
}
.hero h1 span { color: var(--accent); }
.hero p { color: var(--dim); font-size: 0.9rem; margin: 0; max-width: 620px; }

/* ---------- status panel ---------- */
.status-panel {
    position: relative;
    border: 1px solid var(--line);
    background: linear-gradient(180deg, var(--panel-2), var(--panel));
    padding: 1.1rem 1.3rem;
    border-radius: 2px;
    height: 100%;
}
.status-panel .lbl {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem; letter-spacing: 0.18em; text-transform: uppercase; color: var(--dim);
}
.status-panel .val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.7rem; font-weight: 700; margin-top: 0.35rem;
    display: flex; align-items: center; gap: 0.7rem;
}
.status-panel .sub { font-size: 0.74rem; color: var(--dim); margin-top: 0.35rem; }
.chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem; letter-spacing: 0.14em; text-transform: uppercase;
    padding: 0.2rem 0.55rem; border-radius: 999px; border: 1px solid; font-weight: 500;
}
.chip.ok   { color: var(--ok);     border-color: rgba(46,204,143,.45); background: rgba(46,204,143,.08); }
.chip.bad  { color: var(--accent); border-color: rgba(232,52,28,.55);  background: var(--accent-soft); }
.chip.warn { color: var(--warn);   border-color: rgba(245,165,36,.45); background: rgba(245,165,36,.08); }

/* ---------- section headers ---------- */
.section {
    display: flex; align-items: center; gap: 0.8rem;
    margin: 1.8rem 0 0.8rem 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem; letter-spacing: 0.2em; text-transform: uppercase;
}
.section .bar { width: 22px; height: 2px; background: var(--accent); }
.section .line { flex: 1; height: 1px; background: var(--line); }
.section .tag { color: var(--dim); font-size: 0.64rem; }

/* ---------- alerts / banners ---------- */
div[data-testid="stAlert"] {
    border-radius: 2px;
    border: 1px solid var(--line);
    background: var(--panel-2);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
}

/* ---------- tables / charts ---------- */
div[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 2px;
    overflow: hidden;
}
div[data-testid="stPlotlyChart"] {
    border: 1px solid var(--line);
    background: var(--panel);
    padding: 0.4rem 0.4rem 0 0.4rem;
    border-radius: 2px;
}
hr { border-color: var(--line) !important; }
</style>
"""

st.markdown(THEME_CSS, unsafe_allow_html=True)


def section(title, tag=""):
    """Render a themed section header."""
    st.markdown(
        f'<div class="section"><span class="bar"></span>{title}'
        f'<span class="line"></span><span class="tag">{tag}</span></div>',
        unsafe_allow_html=True,
    )


def threat_style(label):
    """Return (colour, chip class, chip text) for a threat label."""
    if label == "NORMAL":
        return OK_COLOR, "ok", "SECURE"
    if label == "MODEL ERROR":
        return WARN_COLOR, "warn", "UNAVAILABLE"
    return ACCENT, "bad", "THREAT DETECTED"


# Everything below this line requires a signed-in user.
require_login()


# ==================================================
# LABEL NORMALIZATION
# ==================================================
ATTACK_MAP = {
    "BENIGN": "NORMAL",
    "NORMAL": "NORMAL",
    "FTP-PATATOR": "BRUTE FORCE",
    "SSH-PATATOR": "BRUTE FORCE",
    "PORTSCAN": "PORT SCAN",
    "PORT SCAN": "PORT SCAN",
    "DOS HULK": "DOS/DDOS",
    "DOS SLOWLORIS": "DOS/DDOS",
    "DOS GOLDENEYE": "DOS/DDOS",
    "DOS SLOWHTTPTEST": "DOS/DDOS",
    "DDOS": "DOS/DDOS",
    "WEB ATTACK - BRUTE FORCE": "WEB ATTACK",
    "WEB ATTACK - XSS": "WEB ATTACK",
    "WEB ATTACK - SQL INJECTION": "WEB ATTACK",
    "HEARTBLEED": "WEB ATTACK",
    "INFILTRATION": "INFILTRATION",
    "BOT": "BOT",
}


def normalize_label(raw):
    """Convert CIC labels to dashboard threat categories."""
    label = str(raw).strip().upper()

    if label.startswith("WEB ATTACK"):
        return "WEB ATTACK"

    return ATTACK_MAP.get(label, label)


# ==================================================
# ATTACK-SIDE RISK CONFIGURATION
# ==================================================
SEV = {
    "NORMAL": 0.0,
    "PORT SCAN": 0.40,
    "BRUTE FORCE": 0.70,
    "WEB ATTACK": 0.75,
    "DOS/DDOS": 0.85,
    "INFILTRATION": 0.80,
    "BOT": 0.80,
}

SERVICE = {
    "BRUTE FORCE": "Authentication Server",
    "PORT SCAN": "Network Perimeter / Firewall",
    "DOS/DDOS": "Network Service Endpoint",
    "WEB ATTACK": "Web Application Firewall / Gateway",
    "INFILTRATION": "Internal Network / Endpoint",
    "BOT": "Outbound Proxy / DNS Gateway",
}


# ==================================================
# FALLBACK DISPLAY DATA
# These are illustrative samples, NOT model predictions.
# ==================================================
DEMO_SEQUENCE = [
    {"Threat": "NORMAL", "pps": 120.0, "bps": 45000.0, "conns": 12, "failed": 0, "ip": "N/A"},
    {"Threat": "NORMAL", "pps": 135.0, "bps": 48000.0, "conns": 14, "failed": 0, "ip": "N/A"},
    {"Threat": "PORT SCAN", "pps": 850.0, "bps": 120000.0, "conns": 140, "failed": 1, "ip": "N/A"},
    {"Threat": "NORMAL", "pps": 140.0, "bps": 46000.0, "conns": 15, "failed": 0, "ip": "N/A"},
    {"Threat": "BRUTE FORCE", "pps": 320.0, "bps": 85000.0, "conns": 45, "failed": 28, "ip": "N/A"},
    {"Threat": "NORMAL", "pps": 130.0, "bps": 44000.0, "conns": 11, "failed": 0, "ip": "N/A"},
    {"Threat": "WEB ATTACK", "pps": 410.0, "bps": 210000.0, "conns": 60, "failed": 4, "ip": "N/A"},
    {"Threat": "DOS/DDOS", "pps": 4500.0, "bps": 3500000.0, "conns": 520, "failed": 2, "ip": "N/A"},
]


# ==================================================
# MODEL AND PREPROCESSING LOADERS
# ==================================================
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_preprocessing():
    required = [IMPUTER_PATH, SCALER_PATH, METADATA_PATH]

    if not all(path.exists() for path in required):
        return None, None, None

    imputer = joblib.load(IMPUTER_PATH)
    scaler = joblib.load(SCALER_PATH)

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    return imputer, scaler, metadata


def get_model_features():
    """Return the feature names actually used by the saved model."""
    _, _, metadata = load_preprocessing()
    if not metadata:
        return []
    return list(metadata.get("features", []))


# ==================================================
# DATASET LOADER
# ==================================================
@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None

    # This file should be a manageable held-out/demo sample,
    # not the full multi-gigabyte training dataset.
    data = pd.read_csv(DATA_PATH, low_memory=False)
    data.columns = [str(column).strip() for column in data.columns]

    label_col = next(
        (column for column in data.columns
         if column.lower() == "label"),
        None,
    )

    if label_col is None:
        raise ValueError(
            "cic_test_stream.csv does not contain a Label column."
        )

    if label_col != "Label":
        data = data.rename(columns={label_col: "Label"})

    numeric_cols = data.select_dtypes(include="number").columns
    data[numeric_cols] = data[numeric_cols].replace(
        [np.inf, -np.inf], np.nan
    )

    # Create a mixed demo stream to make several classes visible.
    labels_upper = data["Label"].astype(str).str.strip().str.upper()
    groups = []

    for name, group in data.groupby(labels_upper):
        sample_size = (
            STREAM_BENIGN if name == "BENIGN"
            else STREAM_PER_ATTACK
        )

        groups.append(
            group.sample(
                n=min(sample_size, len(group)),
                random_state=42,
            )
        )

    if not groups:
        return None

    return (
        pd.concat(groups)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )


# ==================================================
# DATASET ADAPTER
# ==================================================
def safe_number(row, column, default=0.0):
    value = pd.to_numeric(row.get(column, default), errors="coerce")

    if pd.isna(value) or not np.isfinite(value):
        return float(default)

    return float(value)


def demo_traffic(step_index):
    data = load_dataset()

    if data is None or data.empty:
        sample = DEMO_SEQUENCE[step_index % len(DEMO_SEQUENCE)]

        return {
            "Source IP": sample["ip"],
            "_demo_threat": sample["Threat"],
            "_raw_row": None,
        }

    row = data.iloc[step_index % len(data)]

    return {
        "Source IP": str(row.get("Source IP", "N/A")),
        "_demo_threat": normalize_label(row["Label"]),
        "_raw_row": row,
    }


# ==================================================
# RANDOM FOREST PREDICTION
# ==================================================
def demo_classify(flow):
    model = load_model()
    row = flow.get("_raw_row")

    if model is None:
        ss.model_error = (
            "Model not found. Check results/demo_model_top20/model.joblib."
        )
        return "MODEL ERROR", None

    if row is None:
        ss.model_error = (
            "Dataset stream unavailable. No model prediction was made."
        )
        return "MODEL ERROR", None

    try:
        imputer, scaler, metadata = load_preprocessing()

        if imputer is None or scaler is None or metadata is None:
            raise FileNotFoundError(
                "Imputer, scaler, or metadata is missing."
            )

        features = metadata["features"]
        missing = [feature for feature in features if feature not in row.index]

        if missing:
            raise ValueError(
                f"Dataset is missing {len(missing)} required model features. "
                f"Examples: {missing[:5]}"
            )

        X = pd.DataFrame(
            [
                [
                    pd.to_numeric(row[feature], errors="coerce")
                    for feature in features
                ]
            ],
            columns=features,
        )

        X = X.replace([np.inf, -np.inf], np.nan)

        X_imputed = imputer.transform(X)
        X_scaled = scaler.transform(X_imputed)

        prediction = model.predict(X_scaled)[0]

        confidence = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_scaled)[0]
            confidence = float(np.max(probabilities))

        ss.model_error = None

        return normalize_label(prediction), confidence

    except Exception as error:
        ss.model_error = f"Model prediction failed: {error}"
        return "MODEL ERROR", None


# ==================================================
# SESSION STATE
# ==================================================
ss = st.session_state

if "initialized" not in ss:
    ss.initialized = True
    ss.hist = []
    ss.alerts = []
    ss.last = "NORMAL"
    ss.snap = None
    ss.ip = "N/A"
    ss.seq_step = 0
    ss.alert_paused = False
    ss.model_error = None
    ss.page = "dashboard"

init_quantum_state()

# Clear only the old chart history when switching to the feature-based layout.
if ss.get("dashboard_data_version") != 2:
    ss.hist = []
    ss.seq_step = 0
    ss.dashboard_data_version = 2


def current_quantum_level(attack=None):
    """Return the mapped component's rating, or the highest inventory rating.

    quantum_engine.py exposes assessments under ss.quantum["components"];
    it does not provide an "overall_level" field.
    """
    if attack and str(attack).upper() not in ("NORMAL", "BENIGN", "MODEL ERROR"):
        impact = assess_attack(attack)
        if impact is not None:
            return impact["rating"]

    ratings = [
        item.get("rating", "LOW")
        for item in ss.quantum.get("components", {}).values()
    ]
    if not ratings:
        return "LOW"

    return max(ratings, key=lambda value: RATING_ORDER.index(value))


def combine_severity(threat_score, quantum_level):
    """Combine attack severity and quantum rating without a numeric blend."""
    if threat_score is None:
        return "UNAVAILABLE"

    attack = (
        "HIGH" if threat_score >= 70
        else "MODERATE" if threat_score >= 40
        else "LOW"
    )

    attack_rank = RATING_ORDER.index(attack)
    quantum_rank = RATING_ORDER.index(quantum_level)

    # Active attack on a quantum-exposed system escalates to CRITICAL.
    if attack_rank >= 2 and quantum_rank >= 2:
        return "CRITICAL"

    return RATING_ORDER[max(attack_rank, quantum_rank)]


def go_to(page):
    ss.page = page


# ==================================================
# SIDEBAR AND HEADER
# ==================================================
with st.sidebar:
    st.markdown(
        '<div style="display:flex;align-items:center;gap:.6rem;'
        'font-family:JetBrains Mono,monospace;font-weight:700;'
        'letter-spacing:.12em;font-size:.85rem;margin:.2rem 0 1rem 0;">'
        '<span style="width:14px;height:14px;background:#e8341c;'
        'transform:rotate(45deg);display:inline-block;"></span>'
        'QUANTUM&nbsp;SENTINEL</div>',
        unsafe_allow_html=True,
    )
    logout_button()
    st.divider()
    st.header("Navigation")

    st.button(
        "Live Dashboard",
        on_click=go_to,
        args=("dashboard",),
        use_container_width=True,
        type="primary" if ss.page == "dashboard" else "secondary",
    )
    st.button(
        "Quantum Risk Assessment",
        on_click=go_to,
        args=("quantum",),
        use_container_width=True,
        type="primary" if ss.page == "quantum" else "secondary",
    )

    st.divider()
    st.header("Monitoring Controls")

    paused = st.toggle("Pause monitoring", False)

    if st.button("Reset dashboard", use_container_width=True):
        ss.hist = []
        ss.alerts = []
        ss.last = "NORMAL"
        ss.snap = None
        ss.seq_step = 0
        ss.alert_paused = False
        ss.model_error = None
        st.rerun()

    st.divider()
    st.header("System Status")

    try:
        model_loaded = load_model() is not None
    except Exception:
        model_loaded = False

    try:
        preprocessing_loaded = all(
            item is not None for item in load_preprocessing()
        )
    except Exception:
        preprocessing_loaded = False

    try:
        stream_loaded = load_dataset() is not None
    except Exception:
        stream_loaded = False

    def status_row(name, ok):
        cls, txt = ("ok", "ONLINE") if ok else ("warn", "OFFLINE")
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;'
            f'align-items:center;margin:.45rem 0;font-size:.8rem;">'
            f'<span style="color:#cfc8c9">{name}</span>'
            f'<span class="chip {cls}">{txt}</span></div>',
            unsafe_allow_html=True,
        )

    status_row("Model", model_loaded)
    status_row("Preprocessing", preprocessing_loaded)
    status_row("CIC stream", stream_loaded)

# Keep the quantum assessment current on every run.
refresh_inventory()

# Hero header (dashboard page only; the quantum page has its own header).
if ss.page == "dashboard":
    live_state = "paused" if (paused or ss.alert_paused) else ""
    live_text = (
        "Monitoring paused" if live_state else "Live monitoring active"
    )
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow"><span class="dot {live_state}"></span>{live_text}</div>
            <h1>Quantum-aware <span>threat intelligence</span></h1>
            <p>Real-time network intrusion detection combined with a
            post-quantum cryptographic risk assessment of your infrastructure.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="eyebrow" style="margin-bottom:.6rem;">'
        '<span class="dot"></span>Quantum Sentinel</div>',
        unsafe_allow_html=True,
    )


# ==================================================
# CHART HELPER
# ==================================================
def make_line(df, column, title, yaxis_title=""):
    """Plot one real model-input feature over the latest samples."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Time"],
            y=df[column],
            mode="lines",
            name=title,
            line=dict(color=ACCENT, width=2, shape="spline", smoothing=0.5),
            fill="tozeroy",
            fillcolor="rgba(232, 52, 28, 0.10)",
            hovertemplate="%{y:,.3f}<extra></extra>",
        )
    )

    anomalies = df[~df["Threat"].isin(["NORMAL", "MODEL ERROR"])]
    if not anomalies.empty:
        fig.add_trace(
            go.Scatter(
                x=anomalies["Time"],
                y=anomalies[column],
                mode="markers",
                name="Predicted attack",
                marker=dict(color="#ffffff", size=8, line=dict(color=ACCENT, width=2)),
                customdata=anomalies["Threat"],
                hovertemplate="%{customdata}: %{y:,.3f}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(text=title.upper(), font=dict(family="JetBrains Mono, monospace", size=11, color=TEXT_DIM), x=0.02),
        height=270,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono, monospace", size=10, color=TEXT_DIM),
        showlegend=False,
        hovermode="x unified",
        xaxis=dict(title="Sample time", showgrid=False, zeroline=False, linecolor="rgba(255,255,255,0.08)"),
        yaxis=dict(title=yaxis_title, gridcolor="rgba(255,255,255,0.06)", zeroline=False, linecolor="rgba(0,0,0,0)"),
        modebar_remove=["toImage", "zoom2d", "pan2d", "autoScale2d", "resetScale2d"],
    )
    return fig


def make_directional_rate_chart(df):
    """Compare forward and backward packet rates on the same unit scale."""
    fig = go.Figure()
    series = [
        ("ft_Fwd Packets/s", "Forward packets/s", ACCENT),
        ("ft_Bwd Packets/s", "Backward packets/s", "#e6a15a"),
    ]
    anomalies = df[~df["Threat"].isin(["NORMAL", "MODEL ERROR"])]

    for column, label, color in series:
        if column not in df.columns:
            continue
        fig.add_trace(go.Scatter(
            x=df["Time"], y=df[column], mode="lines", name=label,
            line=dict(color=color, width=2),
            hovertemplate=f"{label}: %{{y:,.3f}} packets/s<extra></extra>",
        ))
        if not anomalies.empty:
            fig.add_trace(go.Scatter(
                x=anomalies["Time"], y=anomalies[column], mode="markers",
                marker=dict(color=color, size=7, line=dict(color="#ffffff", width=1)),
                customdata=anomalies["Threat"], showlegend=False,
                hovertemplate="%{customdata}<extra></extra>",
            ))

    fig.update_layout(
        title=dict(text="FORWARD VS BACKWARD PACKET RATE", font=dict(family="JetBrains Mono, monospace", size=11, color=TEXT_DIM), x=0.02),
        height=270, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono, monospace", size=10, color=TEXT_DIM),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.12, x=0.02),
        xaxis=dict(title="Sample time", showgrid=False, zeroline=False),
        yaxis=dict(title="Packets/s", gridcolor="rgba(255,255,255,0.06)", zeroline=False),
        modebar_remove=["toImage", "zoom2d", "pan2d", "autoScale2d", "resetScale2d"],
    )
    return fig


# ==================================================
# LIVE DASHBOARD
# ==================================================
def live_demo():
    model_features = get_model_features()
    available_features = set(model_features)
    displayed_features = [
        item for item in DISPLAY_FEATURES
        if item["column"] in available_features
    ]

    if not paused and not ss.alert_paused:
        flow = demo_traffic(ss.seq_step)
        ss.seq_step += 1

        label, confidence = demo_classify(flow)
        now = datetime.now()

        source_ip = str(flow["Source IP"])

        ss.ip = source_ip

        confidence_text = (
            f"{confidence:.0%}"
            if confidence is not None
            else "Unavailable"
        )

        # Store the exact model inputs so the dashboard can graph the
        # features that actually drive this Random Forest prediction.
        raw_row = flow.get("_raw_row")
        feature_values = {}
        if raw_row is not None and model_features:
            feature_values = {
                f"ft_{feature}": safe_number(raw_row, feature)
                for feature in model_features
            }

        ss.hist = (
            ss.hist
            + [{
                "Time": now,
                "Threat": label,
                "Actual": flow["_demo_threat"],
                "Confidence": confidence,
                **feature_values,
            }]
        )[-60:]

        # Never create an attack alert for a failed model prediction.
        if label not in ("NORMAL", "MODEL ERROR") and label != ss.last:
            threat_score = (
                round(100 * SEV[label] * confidence, 1)
                if confidence is not None and label in SEV
                else None
            )

            # The detected attack selects its component in crypto_inventory.json.
            quantum_level = current_quantum_level(label)
            overall_level = combine_severity(threat_score, quantum_level)

            ss.alerts.insert(0, {
                "Time": now.strftime("%H:%M:%S"),
                "Threat": label,
                "Confidence": confidence_text,
                "Target Service": SERVICE.get(label, "Unknown service"),
                "Source": source_ip,
                "Threat Score": threat_score,
                "Quantum Risk": quantum_level,
                "Overall Severity": overall_level,
            })
            ss.alerts = ss.alerts[:100]

            ss.snap = {
                "label": label,
                "conf": confidence,
                "ts": threat_score,
                "q": quantum_level,
                "ol": overall_level,
                "time": now,
                "ip": source_ip,
                "service": SERVICE.get(label, "Unknown service"),
            }

            ss.alert_paused = True

        ss.last = label

    if not ss.hist:
        st.info("Waiting for prediction sequence to start...")
        return

    df = pd.DataFrame(ss.hist)
    latest = df.iloc[-1]
    label = latest["Threat"]

    if ss.model_error:
        st.warning(ss.model_error)

    # Status banners
    if paused:
        st.info(
            "**Monitoring paused manually.** Displaying current dashboard state."
        )

    elif ss.alert_paused and ss.snap is not None:
        col_banner, col_btn = st.columns([3, 1])

        with col_banner:
            st.error(
                f"**INCIDENT PAUSE:** {label} detected. Monitoring paused."
            )

        with col_btn:
            if st.button(
                "Bypass & Resume",
                type="primary",
                use_container_width=True,
            ):
                ss.alert_paused = False
                st.rerun()

    # Headline: cybersecurity status + overall quantum risk
    q_level = current_quantum_level(label)
    color, chip_cls, chip_txt = threat_style(label)
    conf_val = latest["Confidence"]
    conf_sub = (
        f"Model confidence {conf_val:.0%}"
        if pd.notna(conf_val) else "Model confidence unavailable"
    )

    head = st.columns(2)
    head[0].markdown(
        f"""
        <div class="status-panel">
            <div class="lbl">Cybersecurity status</div>
            <div class="val" style="color:{color}">{label}
                <span class="chip {chip_cls}">{chip_txt}</span></div>
            <div class="sub">{conf_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    q_cls = (
        "bad" if q_level in ("HIGH", "CRITICAL")
        else "warn" if q_level == "MODERATE"
        else "ok"
    )
    head[1].markdown(
        f"""
        <div class="status-panel">
            <div class="lbl">Overall quantum risk</div>
            <div class="val">{icon(q_level)} {q_level}
                <span class="chip {q_cls}">POST-QUANTUM</span></div>
            <div class="sub">Details in Quantum Risk Assessment (sidebar)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if label == "MODEL ERROR":
        st.error(
            "No valid model prediction is available. "
            "Check the warning above before interpreting this dashboard."
        )

    # Selected traffic indicators: all are among the saved model's 20 inputs.
    section("Key network indicators", "MODEL INPUT FEATURES")
    metric_features = [
        item for item in displayed_features
        if item["column"] in ("Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s", "Flow Duration")
    ]

    def display_number(value):
        if pd.isna(value):
            return "—"
        value = float(value)
        if abs(value) >= 1_000_000:
            return f"{value / 1_000_000:,.2f}M"
        if abs(value) >= 1_000:
            return f"{value:,.1f}"
        return f"{value:,.2f}"

    if metric_features:
        metric_cols = st.columns(len(metric_features))
        for metric_col, feature in zip(metric_cols, metric_features):
            key = f"ft_{feature['column']}"
            value = latest.get(key, np.nan)
            metric_col.metric(
                feature["label"],
                f"{display_number(value)} {feature['unit']}",
            )
    else:
        st.warning("None of the selected indicators are available in metadata.json.")

    section("Traffic behaviour", "LAST 60 SAMPLES")
    st.caption(
        "Charts use the raw values of these model-input features from "
        "cic_test_stream.csv. This is a dataset replay, not live packet capture."
    )
    chart_cols = st.columns(3)

    packet_rate_key = "ft_Flow Packets/s"
    if packet_rate_key in df.columns:
        chart_cols[0].plotly_chart(
            make_line(df, packet_rate_key, "Overall packet rate", "Packets/s"),
            use_container_width=True,
        )

    if "ft_Fwd Packets/s" in df.columns and "ft_Bwd Packets/s" in df.columns:
        chart_cols[1].plotly_chart(
            make_directional_rate_chart(df),
            use_container_width=True,
        )

    iat_key = "ft_Flow IAT Mean"
    if iat_key in df.columns:
        chart_cols[2].plotly_chart(
            make_line(df, iat_key, "Mean time between packets", "Microseconds (µs)"),
            use_container_width=True,
        )

    # Alert history and prediction logs
    section("Incident log", f"{len(ss.alerts)} ALERTS")
    a, b = st.columns([3, 2])

    a.caption("ALERT HISTORY")

    if ss.alerts:
        a.dataframe(
            pd.DataFrame(ss.alerts),
            hide_index=True,
            use_container_width=True,
            height=240,
        )
    else:
        a.info("No alerts recorded.")

    b.caption("RECENT PREDICTIONS")

    log = df[[c for c in df.columns if not c.startswith("ft_")]]
    b.dataframe(
        log.tail(10).iloc[::-1],
        hide_index=True,
        use_container_width=True,
        height=240,
    )


# ==================================================
# MAIN EXECUTION
# ==================================================
if ss.page == "quantum":
    render_quantum_page(
        attack=ss.last if ss.last not in ("NORMAL", "MODEL ERROR") else None
    )

elif not paused and not ss.alert_paused:
    st.fragment(run_every=2.0)(live_demo)()

else:
    live_demo()