from pathlib import Path
import joblib
import time
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------
# FILE CONNECTIONS — keep these files next to this script
# --------------------------------------------------
# MODEL CONNECTION — change only this filename
MODEL_FILE = "rf_model.pkl"
MODEL_PATH = Path(__file__).resolve().parent / MODEL_FILE

# OPTIONAL: only needed if you trained with a LabelEncoder (model predicts integers)
ENCODER_FILE = "label_encoder.pkl"
ENCODER_PATH = Path(__file__).resolve().parent / ENCODER_FILE

# DATASET CONNECTION — held-out CIC rows the model never saw in training
DATA_FILE = "cic_test_stream.csv"
DATA_PATH = Path(__file__).resolve().parent / DATA_FILE

# FEATURE LIST — used only if the model has no feature_names_in_
FEATURE_FILE = "feature_importance.csv"
FEATURE_PATH = Path(__file__).resolve().parent / FEATURE_FILE
TOP_N = 20

# Demo stream mix, so attacks show up instead of thousands of BENIGN rows in a row
STREAM_BENIGN = 300
STREAM_PER_ATTACK = 25

# CIC has no "active connections" or "failed logins" column, so these are proxies
CONN_COL = "Total Fwd Packets"
FAILED_COL = "RST Flag Count"

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Quantum-Aware Security Monitor (Demo)",
    page_icon="🛡️",
    layout="wide",
)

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
    """Map any CIC / model label to a dashboard threat class."""
    s = str(raw).strip().upper()
    if s.startswith("WEB ATTACK"):  # avoids the broken-dash character in CIC labels
        return "WEB ATTACK"
    return ATTACK_MAP.get(s, s)


# INFILTRATION and BOT values below are placeholders — edit as you see fit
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
    "BRUTE FORCE": "Migrate Key Exchange to ML-KEM (Kyber) and Signatures to ML-DSA (Dilithium). Apply rate limits and MFA.",
    "PORT SCAN": "Migrate Key Exchange to ML-KEM and Encryption to AES-256. Review exposed ports and firewall rules.",
    "DOS/DDOS": "Migrate Key Exchange, Encryption, and Hash components to quantum-resistant standards. Consider upstream filtering.",
    "WEB ATTACK": "Migrate TLS Key Exchange/Signatures to Hybrid PQC (X25519+ML-KEM). Inspect HTTP requests and validate input.",
    "INFILTRATION": "Migrate Key Exchange and Signatures to ML-KEM / ML-DSA and Encryption to AES-256. Segment the network and review internal access.",
    "BOT": "Migrate Key Exchange, Encryption, and Hash to quantum-resistant standards. Block command-and-control traffic and isolate infected hosts.",
}
# Cryptographic Database representing default legacy components
DEFAULT_PROFILE = {
    "Key Exchange": "RSA-2048",
    "Signature": "ECC P-256",
    "Encryption": "AES-128",
    "Hash": "SHA-1",
}

CRYPTO = {
    "Key Exchange": {
        "RSA-2048": ("Shor's Algorithm", 95, "Vulnerable to a sufficiently capable quantum computer via Shor's algorithm."),
        "ML-KEM (Kyber)": ("None known", 5, "Post-quantum key encapsulation mechanism (PQC standard)."),
    },
    "Signature": {
        "ECC P-256": ("Shor's Algorithm", 95, "ECDSA signatures can be forged using a quantum computer."),
        "ML-DSA (Dilithium)": ("None known", 5, "Post-quantum digital signature standard."),
    },
    "Encryption": {
        "AES-128": ("Grover's Algorithm", 55, "Effective key length reduced to 64 bits via Grover's search."),
        "AES-256": ("Grover's Algorithm", 15, "Provides strong quantum resistance against Grover's attack."),
    },
    "Hash": {
        "SHA-1": ("Grover's Algorithm", 80, "Weak collision resistance; vulnerable to quantum preimage acceleration."),
        "SHA-3-256": ("Grover's Algorithm", 15, "High quantum resistance margin."),
    },
}

COMPS = list(CRYPTO)
# --------------------------------------------------
# DETERMINISTIC DEMO SAMPLE SEQUENCE (fallback if dataset file is missing)
# --------------------------------------------------
DEMO_SEQUENCE = [
    {"Threat": "NORMAL", "pps": 120.0, "bps": 45000.0, "conns": 12, "failed": 0, "ip": "192.168.1.105", "conf": 0.99},
    {"Threat": "NORMAL", "pps": 135.0, "bps": 48000.0, "conns": 14, "failed": 0, "ip": "192.168.1.108", "conf": 0.98},
    {"Threat": "PORT SCAN", "pps": 850.0, "bps": 120000.0, "conns": 140, "failed": 1, "ip": "172.16.0.45", "conf": 0.94},
    {"Threat": "NORMAL", "pps": 140.0, "bps": 46000.0, "conns": 15, "failed": 0, "ip": "192.168.1.105", "conf": 0.97},
    {"Threat": "BRUTE FORCE", "pps": 320.0, "bps": 85000.0, "conns": 45, "failed": 28, "ip": "10.0.4.12", "conf": 0.91},
    {"Threat": "NORMAL", "pps": 130.0, "bps": 44000.0, "conns": 11, "failed": 0, "ip": "192.168.1.112", "conf": 0.99},
    {"Threat": "WEB ATTACK", "pps": 410.0, "bps": 210000.0, "conns": 60, "failed": 4, "ip": "198.51.100.77", "conf": 0.89},
    {"Threat": "NORMAL", "pps": 125.0, "bps": 47000.0, "conns": 13, "failed": 0, "ip": "192.168.1.105", "conf": 0.98},
    {"Threat": "DOS/DDOS", "pps": 4500.0, "bps": 3500000.0, "conns": 520, "failed": 2, "ip": "203.0.113.195", "conf": 0.96},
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

# --------------------------------------------------
# MODEL / ENCODER / DATASET LOADERS
# --------------------------------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_encoder():
    if not ENCODER_PATH.exists():
        return None
    return joblib.load(ENCODER_PATH)

@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None

    data = pd.read_csv(DATA_PATH, low_memory=False)
    data.columns = [str(c).strip() for c in data.columns]  # CIC headers often have leading spaces

    # Preprocessing — must match what you did before training
    num_cols = data.select_dtypes(include="number").columns
    data[num_cols] = data[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

    label_col = next((c for c in data.columns if c.lower() == "label"), None)
    if label_col is None:
        return None
    if label_col != "Label":
        data = data.rename(columns={label_col: "Label"})

    # Build a demo stream: shuffled mix of benign and attack rows
    groups = []
    labels_upper = data["Label"].astype(str).str.strip().str.upper()
    for name, grp in data.groupby(labels_upper):
        n = STREAM_BENIGN if name == "BENIGN" else STREAM_PER_ATTACK
        groups.append(grp.sample(min(n, len(grp)), random_state=42))
    return pd.concat(groups).sample(frac=1, random_state=42).reset_index(drop=True)

def load_features(model):
    # Safest: the exact columns and order the model was trained with
    if model is not None and hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    imp = pd.read_csv(FEATURE_PATH).sort_values("Importance", ascending=False)
    return imp["Feature"].head(TOP_N).tolist()

# --------------------------------------------------
# DATASET ADAPTER & CLASSIFIER
# --------------------------------------------------
def demo_traffic(step_index):
    data = load_dataset()

    # Fallback to the fake sequence if the dataset file is not found
    if data is None or data.empty:
        sample = DEMO_SEQUENCE[step_index % len(DEMO_SEQUENCE)]
        return {
            "Flow Packets/s": sample["pps"],
            "Flow Bytes/s": sample["bps"],
            "Active Connections": sample["conns"],
            "Failed Logins": sample["failed"],
            "Source IP": sample["ip"],
            "_demo_threat": sample["Threat"],
            "_demo_conf": sample["conf"],
            "_raw_row": None,
        }

    # Pull rows one by one, wrapping around at the end of the stream
    row = data.iloc[step_index % len(data)]
    return {
        "Flow Packets/s": float(row.get("Flow Packets/s", 0)),
        "Flow Bytes/s": float(row.get("Flow Bytes/s", 0)),
        "Active Connections": int(row.get(CONN_COL, 0)),
        "Failed Logins": int(row.get(FAILED_COL, 0)),
        "Source IP": str(row.get("Source IP", "N/A")),  # most CIC ML CSVs have no IP column
        "_demo_threat": normalize_label(row["Label"]),  # ground truth, shown as "Actual"
        "_demo_conf": 1.0,
        "_raw_row": row,
    }

def demo_classify(flow):
    model = load_model()
    row = flow.get("_raw_row")

    # No model or no dataset row: fall back to the ground-truth label
    if model is None or row is None:
        return flow["_demo_threat"], flow["_demo_conf"]

    try:
        feats = load_features(model)
        X = pd.DataFrame([row[feats].astype(float).values], columns=feats)

        pred = model.predict(X)[0]
        encoder = load_encoder()
        if encoder is not None:
            pred = encoder.inverse_transform([pred])[0]

        conf = float(model.predict_proba(X).max())
        ss.model_error = None
        return normalize_label(pred), conf

    except Exception as e:
        ss.model_error = f"Model prediction failed, showing dataset labels instead: {e}"
        return flow["_demo_threat"], flow["_demo_conf"]

# --------------------------------------------------
# QUANTUM RISK DATABASE LOOKUP
# --------------------------------------------------
def quantum_at(attack):
    rows = []
    affected_components = TOUCHES.get(attack) or []

    for component in COMPS:
        # Default legacy algorithm for this component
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

    affected_scores = [row["Risk Score"] for row in rows if row["Affected by Attack"] == "✅"]
    max_risk = max(affected_scores, default=0)
    return pd.DataFrame(rows), max_risk

# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------
ss = st.session_state

if "initialized" not in ss:
    ss.initialized = True
    ss.hist = []
    ss.alerts = []
    ss.last = "NORMAL"
    ss.snap = None
    ss.ip = "Unknown"
    ss.seq_step = 0
    ss.alert_paused = False
    ss.model_error = None

# --------------------------------------------------
# DASHBOARD SIDEBAR & HEADER
# --------------------------------------------------
st.title("🛡️ Quantum-Aware Security Monitor")

with st.sidebar:
    st.header("Monitoring Controls")

    paused = st.toggle("Pause monitoring", False)

    show_quantum_risk = st.toggle(
        "Enable quantum risk assessment",
        value=False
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
    st.caption("Model: " + ("✅ loaded" if load_model() is not None else "⚠️ not found (using dataset labels)"))
    st.caption("Data: " + ("✅ CIC stream loaded" if load_dataset() is not None else "⚠️ not found (using demo sequence)"))

# --------------------------------------------------
# LIVE DEMO MONITOR LOOP
# --------------------------------------------------
def live_demo():
    if not paused and not ss.alert_paused:
        flow = demo_traffic(ss.seq_step)
        ss.seq_step += 1

        label, confidence = demo_classify(flow)
        now = datetime.now()

        pps = float(flow["Flow Packets/s"])
        bps = float(flow["Flow Bytes/s"])
        conns = int(flow["Active Connections"])
        failed = int(flow["Failed Logins"])
        source_ip = str(flow["Source IP"])
        ss.ip = source_ip

        confidence_text = f"{confidence:.0%}" if confidence is not None else "Unavailable"

        ss.hist = (
            ss.hist
            + [{
                "Time": now,
                "Threat": label,
                "Actual": flow["_demo_threat"],
                "Confidence": confidence,
                "Packets/s": pps,
                "Throughput (bytes/s)": bps,
                "Connections": conns,
                "Failed logins": failed,
            }]
        )[-60:]

        if label != "NORMAL" and label != ss.last:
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

            overall_level = (
                "CRITICAL" if overall_score >= 75
                else "HIGH" if overall_score >= 55
                else "MEDIUM" if overall_score >= 30
                else "LOW"
            ) if overall_score is not None else "UNAVAILABLE"

            alert = {
                "Time": now.strftime("%H:%M:%S"),
                "Threat": label,
                "Confidence": confidence_text,
                "Target Service": SERVICE.get(label, "Unknown service"),
                "Source": source_ip,
                "Threat Score": threat_score,
                "Quantum Risk": (quantum_score if show_quantum_risk else "Disabled"),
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

            # Trigger auto-pause on attack detection for inspection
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

    # Status / Pause Notification Banners & Bypass Control
    if paused:
        st.info("**Monitoring Paused Manually** — Displaying current dashboard state.")
    elif ss.alert_paused:
        col_banner, col_btn = st.columns([3, 1])
        with col_banner:
            if show_quantum_risk:
                st.error(
                    f"**INCIDENT PAUSE**: **{label}** attack detected on **{ss.snap['service']}** (Source: {ss.ip}). "
                    "Monitoring is frozen to review cryptographic vulnerability and PQC recommendations."
                )
            else:
                st.error(
                    f"**INCIDENT PAUSE**: **{label}** attack detected on **{ss.snap['service']}** (Source: {ss.ip}). "
                    "Monitoring is frozen for review."
                )
        with col_btn:
            if st.button("🔓 Bypass & Resume", type="primary", use_container_width=True):
                ss.alert_paused = False
                st.rerun()

    # Metric Cards
    k = st.columns(5)
    k[0].metric("Detection Status", label)
    k[1].metric("Packets/s", f"{latest['Packets/s']:.1f}")
    k[2].metric("Throughput", f"{latest['Throughput (bytes/s)'] / 1000:.1f} KB/s")
    k[3].metric("Failed Logins", int(latest["Failed logins"]))
    k[4].metric("Active Connections", int(latest["Connections"]))

    if label == "NORMAL":
        st.success("Traffic classified as normal by the Random Forest model.")

    # Graph Rendering
    def make_line(column, title):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["Time"], y=df[column], mode="lines", name=column))

        anomalies = df[df["Threat"] != "NORMAL"]
        if not anomalies.empty:
            fig.add_trace(go.Scatter(
                x=anomalies["Time"],
                y=anomalies[column],
                mode="markers",
                name="Predicted anomaly",
                marker=dict(color="red", size=8),
            ))

        fig.update_layout(
            title=title,
            height=240,
            margin=dict(l=10, r=10, t=35, b=10),
            modebar_remove=["toImage", "zoom2d", "pan2d", "autoScale2d", "resetScale2d"],
        )
        return fig
    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(make_line("Packets/s", "Packets per second"), use_container_width=True)
    c2.plotly_chart(make_line("Connections", "Active connections"), use_container_width=True)
    c3.plotly_chart(make_line("Failed logins", "Failed logins"), use_container_width=True)

    # --------------------------------------------------
    # QUANTUM RISK & PQC MIGRATION PANEL (toggle-controlled)
    # --------------------------------------------------
    if show_quantum_risk:
        st.subheader("Service Cryptography & Quantum Risk Assessment")
        snapshot = ss.snap

        # Calculate quantum risk if the alert was created
        # while the feature was disabled.
        if snapshot is not None and snapshot["qdf"] is None:
            snapshot["qdf"], snapshot["q"] = quantum_at(snapshot["label"])

        if snapshot is None:
            st.info("No intrusion alert recorded yet.")

        else:
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)

            col_m1.metric("Attacked Service", snapshot["service"])
            col_m1.write("Target service affected by the predicted attack.")

            col_m2.metric(
                "Threat Score",
                snapshot["ts"] if snapshot["ts"] is not None else "N/A"
            )

            col_m3.metric("Max Quantum Risk", snapshot["q"])

            col_m4.metric("Overall Severity", snapshot["ol"])

            st.markdown(
                "##### Cryptographic Inventory & Vulnerability Analysis"
            )

            st.dataframe(
                snapshot["qdf"],
                hide_index=True,
                use_container_width=True
            )

            st.warning(
                f"**PQC Migration Recommendation:** "
                f"{RECS.get(snapshot['label'], 'Review the affected cryptographic components.')}"
            )
    # --------------------------------------------------
    # ALERT HISTORY & PREDICTION LOGS (always visible)
    # --------------------------------------------------
    a, b = st.columns([3, 2])

    a.subheader("🚩 Alert History")
    if ss.alerts:
        a.dataframe(pd.DataFrame(ss.alerts), hide_index=True, use_container_width=True, height=220)
    else:
        a.info("No alerts recorded.")

    b.subheader("Recent Predictions Log")
    b.dataframe(df.tail(10).iloc[::-1], hide_index=True, use_container_width=True, height=220)

# Main Execution Control
if not paused and not ss.alert_paused:
    st.fragment(run_every=2.0)(live_demo)()
else:
    live_demo()