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
    init_quantum_state,
    refresh_inventory,
    render_quantum_page,
)


# ==================================================
# FILE CONNECTIONS
# ==================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "results" / "demo_model"

MODEL_PATH = MODEL_DIR / "model.joblib"
IMPUTER_PATH = MODEL_DIR / "imputer.joblib"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

DATA_FILE = "cic_test_stream.csv"
DATA_PATH = BASE_DIR / DATA_FILE

STREAM_BENIGN = 300
STREAM_PER_ATTACK = 25

# These are proxies, not direct measurements of connections or logins.
CONN_COL = "Total Fwd Packets"
FAILED_COL = "RST Flag Count"

# Behavioural flow features the third graph may pick from.
INDICATOR_CANDIDATES = [
    "Flow Packets/s", "Flow Bytes/s", "Flow Duration", "Flow IAT Mean",
    "Flow IAT Max", "Fwd Packets/s", "Bwd Packets/s", "Average Packet Size",
    "Packet Length Mean", "Fwd Packet Length Mean", "Bwd Packet Length Mean",
    "Total Backward Packets", "SYN Flag Count", "ACK Flag Count",
    "PSH Flag Count", "URG Flag Count", "Down/Up Ratio",
]


# ==================================================
# STREAMLIT CONFIGURATION
# ==================================================
st.set_page_config(
    page_title="Quantum-Aware Security Monitor (Demo)",
    page_icon="🛡️",
    layout="wide",
)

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
    "BOT": "Internal Network / Endpoint",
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
# EVIDENCE PROFILE (real values from the dataset)
# For every attack class, find the behavioural feature whose median
# differs most from BENIGN traffic (robust effect size), and record the
# benign median to draw as a baseline on the graphs.
# ==================================================
@st.cache_data
def indicator_profile():
    data = load_dataset()

    if data is None or data.empty:
        return None

    labels = data["Label"].map(normalize_label)

    candidates = [c for c in INDICATOR_CANDIDATES if c in data.columns]
    extras = [c for c in (CONN_COL, FAILED_COL) if c in data.columns]
    all_cols = list(dict.fromkeys(candidates + extras))

    if not all_cols:
        return None

    num = data[all_cols].apply(pd.to_numeric, errors="coerce")
    benign = num[labels == "NORMAL"]

    if benign.empty:
        return None

    base = benign.median()
    iqr_b = benign.quantile(0.75) - benign.quantile(0.25)

    best = {}
    for attack in sorted(set(labels) - {"NORMAL"}):
        group = num.loc[labels == attack, candidates]

        if group.empty or not candidates:
            continue

        med = group.median()
        iqr_a = group.quantile(0.75) - group.quantile(0.25)

        scale = (
            iqr_a / 1.35
            + iqr_b[candidates] / 1.35
            + 0.05 * (med.abs() + base[candidates].abs())
            + 1e-9
        )
        separation = ((med - base[candidates]).abs() / scale).dropna()

        if separation.empty:
            continue

        feature = separation.idxmax()
        best[attack] = {
            "feature": feature,
            "attack_median": float(med[feature]),
            "benign_median": float(base[feature]),
            "separation": float(separation[feature]),
        }

    return {
        "cols": candidates,
        "baseline": {
            c: float(base[c]) for c in all_cols if pd.notna(base[c])
        },
        "best": best,
    }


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
            "Flow Packets/s": sample["pps"],
            "Flow Bytes/s": sample["bps"],
            "Active Connections": sample["conns"],
            "Failed Logins": sample["failed"],
            "Source IP": sample["ip"],
            "_demo_threat": sample["Threat"],
            "_raw_row": None,
        }

    row = data.iloc[step_index % len(data)]

    return {
        "Flow Packets/s": safe_number(row, "Flow Packets/s"),
        "Flow Bytes/s": safe_number(row, "Flow Bytes/s"),
        "Active Connections": int(safe_number(row, CONN_COL)),
        "Failed Logins": int(safe_number(row, FAILED_COL)),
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
            "Model not found. Check results/demo_model/model.joblib."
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
st.title("🛡️ Quantum-Aware Security Monitor")

with st.sidebar:
    logout_button()
    st.divider()
    st.header("Navigation")

    st.button(
        "📊 LiveDashboard",
        on_click=go_to,
        args=("dashboard",),
        use_container_width=True,
        type="primary" if ss.page == "dashboard" else "secondary",
    )
    st.button(
        "🔐 Quantum Risk Assessment",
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
    st.caption("**Status**")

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

    st.caption(
        "Model: " + ("✅ loaded" if model_loaded else "⚠️ unavailable")
    )
    st.caption(
        "Preprocessing: "
        + ("✅ loaded" if preprocessing_loaded else "⚠️ unavailable")
    )

    try:
        stream_loaded = load_dataset() is not None
    except Exception:
        stream_loaded = False

    st.caption(
        "Data: "
        + ("✅ CIC stream loaded" if stream_loaded else "⚠️ unavailable")
    )

# Keep the quantum assessment current on every run.
refresh_inventory()


# ==================================================
# LIVE DASHBOARD
# ==================================================
def live_demo():
    profile = indicator_profile()

    if not paused and not ss.alert_paused:
        flow = demo_traffic(ss.seq_step)
        ss.seq_step += 1

        label, confidence = demo_classify(flow)
        now = datetime.now()

        pps = float(flow["Flow Packets/s"])
        bps = float(flow["Flow Bytes/s"])
        connections = int(flow["Active Connections"])
        failed = int(flow["Failed Logins"])
        source_ip = str(flow["Source IP"])

        ss.ip = source_ip

        confidence_text = (
            f"{confidence:.0%}"
            if confidence is not None
            else "Unavailable"
        )

        # Real feature values for the evidence graph (prefixed "ft_").
        raw_row = flow.get("_raw_row")
        feature_values = {}
        if profile is not None and raw_row is not None:
            feature_values = {
                f"ft_{col}": safe_number(raw_row, col)
                for col in profile["cols"]
            }

        ss.hist = (
            ss.hist
            + [{
                "Time": now,
                "Threat": label,
                "Actual": flow["_demo_threat"],
                "Confidence": confidence,
                "Packets/s": pps,
                "Throughput (bytes/s)": bps,
                "Connections": connections,
                "Failed logins": failed,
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

            # Quantum risk comes from the inventory engine, not the attack.
            quantum_level = ss.quantum["overall_level"]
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
            "**Monitoring Paused Manually** — Displaying current dashboard state."
        )

    elif ss.alert_paused and ss.snap is not None:
        col_banner, col_btn = st.columns([3, 1])

        with col_banner:
            st.error(f"**INCIDENT PAUSE:** {label} detected. Monitoring paused.")

        with col_btn:
            if st.button(
                "🔓 Bypass & Resume",
                type="primary",
                use_container_width=True,
            ):
                ss.alert_paused = False
                st.rerun()

    # Headline: cybersecurity status + overall quantum risk
    q = ss.quantum
    head = st.columns(2)
    head[0].metric("Cybersecurity status", label)
    head[1].metric(
        "Overall quantum risk",
        f"{icon(q['overall_level'])} {q['overall_level']}",
    )
    head[1].caption("Details: 🔐 Quantum Risk Assessment (sidebar)")

    # Metric cards
    metrics = st.columns(4)
    metrics[0].metric("Packets/s", f"{latest['Packets/s']:.1f}")
    metrics[1].metric(
        "Throughput", f"{latest['Throughput (bytes/s)'] / 1000:.1f} KB/s"
    )
    metrics[2].metric("Failed logins (RST proxy)", int(latest["Failed logins"]))
    metrics[3].metric("Active connections (proxy)", int(latest["Connections"]))

    if label == "NORMAL":
        st.success("NORMAL")

    elif label == "MODEL ERROR":
        st.error(
            "No valid model prediction is available. "
            "Check the warning above before interpreting this dashboard."
        )

        # Graphs
    def make_line(column, title):
        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=df["Time"],
                y=df[column],
                mode="lines",
                name=column,
            )
        )

        anomalies = df[
            ~df["Threat"].isin(["NORMAL", "MODEL ERROR"])
        ]

        if not anomalies.empty:
            fig.add_trace(
                go.Scatter(
                    x=anomalies["Time"],
                    y=anomalies[column],
                    mode="markers",
                    name="Predicted attack",
                    marker=dict(color="red", size=8),
                )
            )

        fig.update_layout(
            title=title,
            height=240,
            margin=dict(l=10, r=10, t=35, b=10),
            modebar_remove=[
                "toImage",
                "zoom2d",
                "pan2d",
                "autoScale2d",
                "resetScale2d",
            ],
        )

        return fig

    c1, c2, c3 = st.columns(3)

    c1.plotly_chart(
        make_line("Packets/s", "Packets per second"),
        use_container_width=True,
    )

    c2.plotly_chart(
        make_line("Connections", "Total forward packets (proxy)"),
        use_container_width=True,
    )

    c3.plotly_chart(
        make_line("Failed logins", "RST flag count (proxy)"),
        use_container_width=True,
    )

    # Alert history and prediction logs
    a, b = st.columns([3, 2])

    a.subheader("🚩 Alert History")

    if ss.alerts:
        a.dataframe(
            pd.DataFrame(ss.alerts),
            hide_index=True,
            use_container_width=True,
            height=220,
        )
    else:
        a.info("No alerts recorded.")

    b.subheader("Recent Predictions Log")

    log = df[[c for c in df.columns if not c.startswith("ft_")]]
    b.dataframe(
        log.tail(10).iloc[::-1],
        hide_index=True,
        use_container_width=True,
        height=220,
    )


# ==================================================
# MAIN EXECUTION
# ==================================================
if ss.page == "quantum":
    render_quantum_page()

elif not paused and not ss.alert_paused:
    st.fragment(run_every=2.0)(live_demo)()

else:
    live_demo()