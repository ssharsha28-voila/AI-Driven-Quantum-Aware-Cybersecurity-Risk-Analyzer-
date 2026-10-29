from pathlib import Path
from datetime import datetime
import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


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

FEATURE_FILE = "feature_importance_deduplicated.csv"
FEATURE_PATH = BASE_DIR / FEATURE_FILE

STREAM_BENIGN = 300
STREAM_PER_ATTACK = 25

# These are proxies, not direct measurements of connections or logins.
CONN_COL = "Total Fwd Packets"
FAILED_COL = "RST Flag Count"


# ==================================================
# STREAMLIT CONFIGURATION
# ==================================================
st.set_page_config(
    page_title="Quantum-Aware Security Monitor (Demo)",
    page_icon="🛡️",
    layout="wide",
)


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
# DEMO RISK CONFIGURATION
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

TOUCHES = {
    "BRUTE FORCE": ["Key Exchange", "Signature"],
    "PORT SCAN": ["Key Exchange", "Encryption"],
    "DOS/DDOS": ["Key Exchange", "Encryption", "Hash"],
    "WEB ATTACK": ["Key Exchange", "Signature", "Encryption"],
    "INFILTRATION": ["Key Exchange", "Signature", "Encryption"],
    "BOT": ["Key Exchange", "Encryption", "Hash"],
    "NORMAL": None,
}

RECS = {
    "BRUTE FORCE": (
        "Consider ML-KEM for key establishment and ML-DSA for signatures. "
        "Apply rate limits and multi-factor authentication."
    ),
    "PORT SCAN": (
        "Review exposed ports and firewall rules. Assess key establishment "
        "and encryption against your organization's security requirements."
    ),
    "DOS/DDOS": (
        "Consider upstream traffic filtering and DDoS mitigation. "
        "Review cryptographic configurations separately."
    ),
    "WEB ATTACK": (
        "Inspect HTTP requests and validate input. Review TLS configuration "
        "and consider standardized post-quantum migration where appropriate."
    ),
    "INFILTRATION": (
        "Segment the network, review internal access, and investigate "
        "affected endpoints."
    ),
    "BOT": (
        "Investigate suspected command-and-control traffic and isolate "
        "affected hosts when appropriate."
    ),
}


# Illustrative cryptographic profile.
# This is NOT discovered from the CIC-IDS2017 dataset or a live network.
DEFAULT_PROFILE = {
    "Key Exchange": "RSA-2048",
    "Signature": "ECC P-256",
    "Encryption": "AES-128",
    "Hash": "SHA-1",
}

CRYPTO = {
    "Key Exchange": {
        "RSA-2048": (
            "Shor's Algorithm",
            95,
            "Vulnerable to a sufficiently capable quantum computer.",
        ),
        "ML-KEM (Kyber)": (
            "None known",
            5,
            "Post-quantum key encapsulation mechanism.",
        ),
    },
    "Signature": {
        "ECC P-256": (
            "Shor's Algorithm",
            95,
            "Elliptic-curve signatures are vulnerable to Shor's algorithm.",
        ),
        "ML-DSA (Dilithium)": (
            "None known",
            5,
            "Post-quantum digital signature standard.",
        ),
    },
    "Encryption": {
        "AES-128": (
            "Grover's Algorithm",
            55,
            "Grover's algorithm can reduce the effective brute-force security.",
        ),
        "AES-256": (
            "Grover's Algorithm",
            15,
            "Provides a larger security margin against quantum search.",
        ),
    },
    "Hash": {
        "SHA-1": (
            "Quantum search",
            80,
            "SHA-1 has known classical weaknesses and should not be used "
            "for collision-resistant security applications.",
        ),
        "SHA-3-256": (
            "Grover's Algorithm",
            15,
            "A modern hash with a stronger security margin.",
        ),
    },
}

COMPS = list(CRYPTO)


# ==================================================
# FALLBACK DISPLAY DATA
# These are illustrative samples, NOT model predictions.
# ==================================================
DEMO_SEQUENCE = [
    {
        "Threat": "NORMAL", "pps": 120.0, "bps": 45000.0,
        "conns": 12, "failed": 0, "ip": "N/A",
    },
    {
        "Threat": "NORMAL", "pps": 135.0, "bps": 48000.0,
        "conns": 14, "failed": 0, "ip": "N/A",
    },
    {
        "Threat": "PORT SCAN", "pps": 850.0, "bps": 120000.0,
        "conns": 140, "failed": 1, "ip": "N/A",
    },
    {
        "Threat": "NORMAL", "pps": 140.0, "bps": 46000.0,
        "conns": 15, "failed": 0, "ip": "N/A",
    },
    {
        "Threat": "BRUTE FORCE", "pps": 320.0, "bps": 85000.0,
        "conns": 45, "failed": 28, "ip": "N/A",
    },
    {
        "Threat": "NORMAL", "pps": 130.0, "bps": 44000.0,
        "conns": 11, "failed": 0, "ip": "N/A",
    },
    {
        "Threat": "WEB ATTACK", "pps": 410.0, "bps": 210000.0,
        "conns": 60, "failed": 4, "ip": "N/A",
    },
    {
        "Threat": "DOS/DDOS", "pps": 4500.0, "bps": 3500000.0,
        "conns": 520, "failed": 2, "ip": "N/A",
    },
]


def level(score):
    if score >= 70:
        return "HIGH"
    if score >= 40:
        return "MEDIUM"
    return "LOW"


def icon(value):
    return {
        "HIGH": "🔴",
        "MEDIUM": "🟠",
        "LOW": "🟢",
        "CRITICAL": "🔴",
        "NORMAL": "🟢",
    }.get(value, "⚪")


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


def load_features(model):
    imputer, scaler, metadata = load_preprocessing()

    if metadata is None:
        raise FileNotFoundError(
            "Missing preprocessing files or metadata in results/demo_model."
        )

    features = metadata.get("features")

    if not features:
        raise ValueError("No model features found in metadata.json.")

    return features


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
# QUANTUM RISK LOOKUP
# ==================================================
def quantum_at(attack):
    rows = []
    affected_components = TOUCHES.get(attack) or []

    for component in COMPS:
        algorithm = DEFAULT_PROFILE[component]
        attack_name, score, note = CRYPTO[component][algorithm]
        affected = component in affected_components

        rows.append({
            "Component": component,
            "Algorithm": algorithm,
            "Quantum Threat Vector": attack_name,
            "Risk Score": score,
            "Risk Level": f"{icon(level(score))} {level(score)}",
            "Vulnerability Details": note,
            "Affected by Attack": "✅" if affected else "",
        })

    affected_scores = [
        item["Risk Score"]
        for item in rows
        if item["Affected by Attack"] == "✅"
    ]

    return pd.DataFrame(rows), max(affected_scores, default=0)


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


# ==================================================
# SIDEBAR AND HEADER
# ==================================================
st.title("🛡️ Quantum-Aware Security Monitor")

with st.sidebar:
    st.header("Monitoring Controls")

    paused = st.toggle("Pause monitoring", False)

    show_quantum_risk = st.toggle(
        "Enable quantum risk assessment",
        value=False,
    )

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
        "Model: " + (
            "✅ loaded" if model_loaded else "⚠️ unavailable"
        )
    )

    st.caption(
        "Preprocessing: " + (
            "✅ loaded" if preprocessing_loaded else "⚠️ unavailable"
        )
    )

    try:
        stream_loaded = load_dataset() is not None
    except Exception:
        stream_loaded = False

    st.caption(
        "Data: " + (
            "✅ CIC stream loaded" if stream_loaded
            else "⚠️ unavailable"
        )
    )

    st.caption(
        "Risk profile: illustrative defaults, not live network inventory"
    )


# ==================================================
# LIVE DASHBOARD
# ==================================================
def live_demo():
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
            }]
        )[-60:]

        # Never create an attack alert for a failed model prediction.
        if label not in ("NORMAL", "MODEL ERROR") and label != ss.last:
            threat_score = (
                round(100 * SEV[label] * confidence, 1)
                if confidence is not None and label in SEV
                else None
            )

            if show_quantum_risk:
                qdf, quantum_score = quantum_at(label)

                overall_score = (
                    round(0.5 * threat_score + 0.5 * quantum_score, 1)
                    if threat_score is not None
                    else None
                )
            else:
                qdf, quantum_score = None, None
                overall_score = threat_score

            if overall_score is None:
                overall_level = "UNAVAILABLE"
            elif overall_score >= 75:
                overall_level = "CRITICAL"
            elif overall_score >= 55:
                overall_level = "HIGH"
            elif overall_score >= 30:
                overall_level = "MEDIUM"
            else:
                overall_level = "LOW"

            alert = {
                "Time": now.strftime("%H:%M:%S"),
                "Threat": label,
                "Confidence": confidence_text,
                "Target Service": SERVICE.get(label, "Unknown service"),
                "Source": source_ip,
                "Threat Score": threat_score,
                "Quantum Risk": (
                    quantum_score if show_quantum_risk else "Disabled"
                ),
                "Overall Severity": overall_level,
            }

            ss.alerts.insert(0, alert)
            ss.alerts = ss.alerts[:100]

            ss.snap = {
                "label": label,
                "conf": confidence,
                "ts": threat_score,
                "q": quantum_score,
                "ov": overall_score,
                "ol": overall_level,
                "qdf": qdf,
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
            if show_quantum_risk:
                st.error(
                    f"**INCIDENT PAUSE:** **{label}** predicted on "
                    f"**{ss.snap['service']}** (Source: {ss.ip}). "
                    "Monitoring is paused for review."
                )
            else:
                st.error(
                    f"**INCIDENT PAUSE:** **{label}** predicted. "
                    "Monitoring is paused for review."
                )

        with col_btn:
            if st.button(
                "🔓 Bypass & Resume",
                type="primary",
                use_container_width=True,
            ):
                ss.alert_paused = False
                st.rerun()

    # Metric cards
    metrics = st.columns(5)

    metrics[0].metric("Detection Status", label)

    metrics[1].metric(
        "Packets/s",
        f"{latest['Packets/s']:.1f}",
    )

    metrics[2].metric(
        "Throughput",
        f"{latest['Throughput (bytes/s)'] / 1000:.1f} KB/s",
    )

    metrics[3].metric(
        "RST Flag Count (proxy)",
        int(latest["Failed logins"]),
    )

    metrics[4].metric(
        "Total Forward Packets (proxy)",
        int(latest["Connections"]),
    )

    if label == "NORMAL":
        st.success("The Random Forest classified this row as NORMAL.")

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

    # ==================================================
    # QUANTUM RISK AND PQC PANEL
    # ==================================================
    if show_quantum_risk:
        st.subheader("Service Cryptography & Quantum Risk Assessment")

        snapshot = ss.snap

        if snapshot is not None and snapshot["qdf"] is None:
            snapshot["qdf"], snapshot["q"] = quantum_at(
                snapshot["label"]
            )

        if snapshot is None:
            st.info("No intrusion alert recorded yet.")

        else:
            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Attacked Service", snapshot["service"])

            col2.metric(
                "Threat Score",
                snapshot["ts"] if snapshot["ts"] is not None else "N/A",
            )

            col3.metric("Max Quantum Risk", snapshot["q"])

            col4.metric("Overall Severity", snapshot["ol"])

            st.caption(
                "The following cryptographic profile is illustrative. "
                "The dataset does not identify the actual algorithms used "
                "by the affected system."
            )

            st.markdown("##### Illustrative Cryptographic Risk Profile")

            st.dataframe(
                snapshot["qdf"],
                hide_index=True,
                use_container_width=True,
            )

            st.warning(
                "**Suggested investigation:** "
                + RECS.get(
                    snapshot["label"],
                    "Review the affected system and its security configuration.",
                )
            )

    # ==================================================
    # ALERT HISTORY AND PREDICTION LOGS
    # ==================================================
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

    b.dataframe(
        df.tail(10).iloc[::-1],
        hide_index=True,
        use_container_width=True,
        height=220,
    )


# ==================================================
# MAIN EXECUTION
# ==================================================
if not paused and not ss.alert_paused:
    st.fragment(run_every=2.0)(live_demo)()
else:
    live_demo()