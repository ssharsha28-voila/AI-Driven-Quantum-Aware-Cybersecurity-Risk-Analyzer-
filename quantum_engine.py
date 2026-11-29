"""
Quantum Risk Engine + Quantum Risk Assessment page (category-based).

Independent of Random Forest attack detection.

Input : cryptographic inventory
        {component: {key_exchange, signature, encryption, hash}}
Output: per-component and overall quantum risk RATINGS, threat explanation
        and PQC migration recommendations.

How it decides (no numeric scores):
  1. Every algorithm is placed in a vulnerability TIER from 1 to 5.
  2. Tier 4-5 algorithms count as "high-risk".
  3. A component is rated from the share of its algorithms that are high-risk.
  4. The overall rating applies the same rule across the components.

app.py uses:
    init_quantum_state()      once at start
    refresh_inventory()       every run (reloads file if changed, recomputes)
    render_quantum_page()     when the Quantum Risk Assessment page is open
    icon(), RATING_ORDER      small display / comparison helpers
"""
from copy import deepcopy
from pathlib import Path
import json
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ss = st.session_state

# Laptop 1 can drop its cryptographic configuration here.
# The app re-reads it automatically whenever the file changes.
INVENTORY_PATH = Path(__file__).resolve().parent / "crypto_inventory.json"


# ==================================================
# RATINGS AND TIERS
# ==================================================
RATING_ORDER = ["LOW", "MODERATE", "HIGH", "CRITICAL"]

TIER_LABELS = {
    1: "Minimal",
    2: "Low",
    3: "Moderate",
    4: "High",
    5: "Severe",
}

TIER_COLORS = {
    1: "#2e9e5b",
    2: "#9bc53d",
    3: "#f2c94c",
    4: "#f2994a",
    5: "#d64545",
}

HIGH_RISK_TIER = 4  # tier 4 and 5 count as "high-risk"


def icon(value):
    return {
        "CRITICAL": "🔴",
        "HIGH": "🟠",
        "MODERATE": "🟡",
        "LOW": "🟢",
        "NORMAL": "🟢",
    }.get(value, "⚪")


# ==================================================
# INVENTORY
# ==================================================
SLOTS = ["key_exchange", "signature", "encryption", "hash"]

SLOT_LABELS = {
    "key_exchange": "Key Exchange",
    "signature": "Signature",
    "encryption": "Encryption",
    "hash": "Hash",
}

# Illustrative sample. Real values should come from the simulated
# system's configuration or inventory (crypto_inventory.json / editor).
SAMPLE_INVENTORY = {
    "Authentication": {
        "key_exchange": "RSA-2048",
        "signature": "ECDSA P-256",
        "encryption": "AES-128",
        "hash": "SHA-1",
    },
    "Secure Communication": {
        "key_exchange": "ECDH P-256",
        "signature": "RSA-2048",
        "encryption": "AES-256",
        "hash": "SHA-256",
    },
    "Data Storage": {
        "key_exchange": None,
        "signature": None,
        "encryption": "AES-128",
        "hash": "SHA-256",
    },
}


def validate_inventory(raw):
    """Validate and normalise an inventory dict."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            "Inventory must be a non-empty JSON object keyed by component name."
        )

    clean = {}
    for component, cfg in raw.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"'{component}' must be a JSON object.")

        unknown = set(cfg) - set(SLOTS)
        if unknown:
            raise ValueError(
                f"'{component}' has unknown fields: {sorted(unknown)}. "
                f"Allowed: {SLOTS}."
            )

        clean[str(component)] = {}
        for slot in SLOTS:
            value = cfg.get(slot)
            text = str(value).strip() if value is not None else ""
            clean[str(component)][slot] = text or None

    return clean


# ==================================================
# ALGORITHM KNOWLEDGE
#
# Tier 5 Severe   : broken by Shor's algorithm (RSA, ECC, DH, DSA)
#                   or already broken classically (DES, RC4)
# Tier 4 High     : deprecated / classically weak (SHA-1, MD5, 3DES)
# Tier 3 Moderate : margin reduced by Grover (AES-128) or unrecognised
# Tier 2 Low      : adequate margin, review for long-term use
#                   (AES-192, SHA-224/256)
# Tier 1 Minimal  : strong margin or post-quantum
#                   (AES-256, ChaCha20, SHA-384/512, SHA-3, ML-KEM, ML-DSA)
#
# kind: shor | grover | classical | pq | ok | unknown
# fix : None | pk | aes256 | hash | sha2 | review
# ==================================================
_PK_PATTERN = (
    r"RSA|ECDH|ECDSA|ECC|EDDSA|ED25519|ED448|X25519|X448|FFDHE|DHE|"
    r"SECP|P256|P384|P521|CURVE|^DH|^DSA"
)
_PQ_PATTERN = (
    r"MLKEM|KYBER|MLDSA|DILITHIUM|SLHDSA|SPHINCS|FALCON|FNDSA|XMSS|HQC|FRODO"
)


def _entry(kind, family, threat, tier, note, fix=None):
    return {
        "kind": kind,
        "family": family,
        "threat": threat,
        "tier": tier,
        "note": note,
        "fix": fix,
    }


def classify_algorithm(name):
    """Map an algorithm name to its quantum-threat tier."""
    n = re.sub(r"[^A-Z0-9]", "", str(name).upper())

    has_pq = re.search(_PQ_PATTERN, n)
    has_pk = re.search(_PK_PATTERN, n)

    # Post-quantum (or hybrid classical + PQ)
    if has_pq and has_pk:
        return _entry(
            "pq", "Hybrid", "None known (hybrid)", 1,
            "Hybrid classical + post-quantum scheme; the PQ part protects "
            "against quantum attack.",
        )
    if has_pq:
        return _entry(
            "pq", "Post-quantum", "None known", 1,
            "NIST post-quantum standard / candidate algorithm.",
        )

    # Classical public-key
    if has_pk:
        return _entry(
            "shor", "Public-key", "Shor's algorithm", 5,
            "Broken by a sufficiently capable quantum computer running "
            "Shor's algorithm.",
            fix="pk",
        )

    # Symmetric encryption
    m = re.search(r"AES(128|192|256)", n)
    if m:
        bits = m.group(1)
        if bits == "128":
            return _entry(
                "grover", "AES", "Grover's algorithm", 3,
                "Grover's algorithm can reduce the effective brute-force "
                "security of AES-128.",
                fix="aes256",
            )
        if bits == "192":
            return _entry(
                "grover", "AES", "Grover's algorithm", 2,
                "Reasonable margin against Grover; AES-256 gives more.",
            )
        return _entry(
            "ok", "AES", "Grover's algorithm (limited)", 1,
            "AES-256 is not broken by Shor; Grover only halves effective "
            "key strength, leaving a large margin.",
        )

    if n.startswith("CHACHA20"):
        return _entry(
            "ok", "ChaCha20", "Grover's algorithm (limited)", 1,
            "256-bit key keeps a large margin against Grover.",
        )

    if n in ("3DES", "TRIPLEDES", "TDES", "DES3") or n.startswith("3DES"):
        return _entry(
            "classical", "3DES", "Classical weakness", 4,
            "Deprecated cipher with known classical weaknesses.",
            fix="aes256",
        )
    if n in ("DES", "RC4"):
        return _entry(
            "classical", n, "Classical weakness", 5,
            "Broken cipher; retire regardless of quantum computing.",
            fix="aes256",
        )

    # Hashes
    if n.startswith("MD5"):
        return _entry(
            "classical", "MD5", "Classical weakness", 4,
            "MD5 is classically broken for collision resistance.",
            fix="hash",
        )
    if re.match(r"SHA1(?!\d)", n):
        return _entry(
            "classical", "SHA-1", "Classical weakness + quantum search", 4,
            "SHA-1 has known classical collision attacks and should not be "
            "used for collision-resistant security.",
            fix="hash",
        )

    m = re.search(r"SHA3(224|256|384|512)", n)
    if m:
        return _entry(
            "ok", "SHA-3", "Grover-style search (limited)", 1,
            "Modern hash with a strong security margin.",
        )

    m = re.search(r"SHA2?(224|256|384|512)", n)
    if m:
        if m.group(1) in ("384", "512"):
            return _entry(
                "ok", "SHA-2", "Grover-style search (limited)", 1,
                "Large output size gives a strong margin.",
            )
        return _entry(
            "ok", "SHA-2", "Grover-style search (limited)", 2,
            "Acceptable today; review hash use for long-term integrity needs.",
            fix="sha2",
        )

    return _entry(
        "unknown", "Unknown", "Unassessed", 3,
        "Algorithm not recognised by the engine; manual review required.",
        fix="review",
    )


# ==================================================
# RATING RULES
# ==================================================
def rate_component(tiers):
    """
    CRITICAL : more than 50% of the algorithms are high-risk (tier 4-5)
    HIGH     : at least one high-risk algorithm (but 50% or fewer)
    MODERATE : no high-risk algorithm, but at least one tier-3 algorithm
    LOW      : everything is tier 1-2
    """
    total = len(tiers)
    high = sum(t >= HIGH_RISK_TIER for t in tiers)

    if total and high * 2 > total:
        return "CRITICAL"
    if high >= 1:
        return "HIGH"
    if any(t == 3 for t in tiers):
        return "MODERATE"
    return "LOW"


def rate_overall(ratings):
    """Same idea, applied to the component ratings."""
    total = len(ratings)
    critical = sum(r == "CRITICAL" for r in ratings)

    if total and critical * 2 > total:
        return "CRITICAL"
    if any(r in ("HIGH", "CRITICAL") for r in ratings):
        return "HIGH"
    if any(r == "MODERATE" for r in ratings):
        return "MODERATE"
    return "LOW"


def component_status(rating):
    return {
        "CRITICAL": "Quantum vulnerable",
        "HIGH": "Quantum vulnerable",
        "MODERATE": "Review required",
        "LOW": "Quantum resistant",
    }[rating]


# ==================================================
# TEXT GENERATION
# ==================================================
def _join(names):
    names = list(dict.fromkeys(names))
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + ", and " + names[-1]


def build_threat_text(items):
    """items: list of (slot, algorithm_name, entry)."""
    parts = []

    shor = [name for _, name, e in items if e["kind"] == "shor"]
    if shor:
        parts.append(
            f"Shor's algorithm threatens {_join(shor)} public-key cryptography."
        )

    grover = [
        name for _, name, e in items
        if e["kind"] == "grover" and e["tier"] >= 3
    ]
    if grover:
        parts.append(
            "Grover's algorithm can reduce the effective brute-force security "
            f"of symmetric encryption ({_join(grover)})."
        )

    classical = [name for _, name, e in items if e["kind"] == "classical"]
    if classical:
        verb = "is" if len(set(classical)) == 1 else "are"
        parts.append(
            f"{_join(classical)} {verb} classically weak and should be "
            "retired regardless of quantum computing."
        )

    unknown = [name for _, name, e in items if e["kind"] == "unknown"]
    if unknown:
        parts.append(
            f"{_join(unknown)} not recognised; manual review required."
        )

    if not parts:
        parts.append(
            "No known quantum attack breaks the configured algorithms."
        )

    return " ".join(parts)


def build_migration_text(items):
    """Generate PQC migration advice from the algorithms actually configured."""
    parts = []

    ke_bad = any(s == "key_exchange" and e["fix"] == "pk" for s, _, e in items)
    sig_bad = any(s == "signature" and e["fix"] == "pk" for s, _, e in items)
    other_pk = [
        n for s, n, e in items
        if e["fix"] == "pk" and s not in ("key_exchange", "signature")
    ]

    if ke_bad and sig_bad:
        parts.append("ML-KEM (hybrid with X25519 during transition) + ML-DSA")
    elif ke_bad:
        parts.append(
            "ML-KEM for key establishment (hybrid with X25519 during transition)"
        )
    elif sig_bad:
        parts.append("ML-DSA for signatures")

    if other_pk:
        parts.append(
            f"Review {_join(other_pk)} (public-key algorithm in an unexpected field)"
        )

    aes = [n for _, n, e in items if e["fix"] == "aes256"]
    if aes:
        parts.append(f"Move {_join(aes)} to AES-256")

    weak_hash = [n for _, n, e in items if e["fix"] == "hash"]
    if weak_hash:
        parts.append(f"Replace {_join(weak_hash)} with SHA-3-256 or SHA-384/512")

    if any(e["fix"] == "sha2" for _, _, e in items):
        parts.append("review hash use separately")

    review = [n for _, n, e in items if e["fix"] == "review"]
    if review:
        parts.append(f"Manually review {_join(review)}")

    if not parts:
        return "No migration required now; keep tracking PQC standards."

    text = "; ".join(parts)
    return text[0].upper() + text[1:]


# ==================================================
# ASSESSMENT
# ==================================================
def assess_inventory(inventory):
    """Full quantum assessment. Recomputed whenever the inventory changes."""
    components = {}

    for component, cfg in inventory.items():
        items = []
        for slot in SLOTS:
            name = cfg.get(slot)
            if name:
                items.append((slot, name, classify_algorithm(name)))

        if not items:
            components[component] = {
                "algorithms": [],
                "profile": "No cryptography configured",
                "tiers": [],
                "high_count": 0,
                "total": 0,
                "rating": "LOW",
                "status": "No cryptography configured",
                "threat": "Nothing to assess.",
                "migration": "None.",
                "details": pd.DataFrame(),
            }
            continue

        tiers = [e["tier"] for _, _, e in items]
        rating = rate_component(tiers)

        details = pd.DataFrame([
            {
                "Field": SLOT_LABELS[slot],
                "Algorithm": name,
                "Quantum Threat Vector": e["threat"],
                "Tier": f"{e['tier']} – {TIER_LABELS[e['tier']]}",
                "High-risk": "Yes" if e["tier"] >= HIGH_RISK_TIER else "",
                "Details": e["note"],
            }
            for slot, name, e in items
        ])

        components[component] = {
            "algorithms": [name for _, name, _ in items],
            "profile": " · ".join(name for _, name, _ in items),
            "tiers": tiers,
            "high_count": sum(t >= HIGH_RISK_TIER for t in tiers),
            "total": len(tiers),
            "rating": rating,
            "status": component_status(rating),
            "threat": build_threat_text(items),
            "migration": build_migration_text(items),
            "details": details,
        }

    rated = [c["rating"] for c in components.values() if c["algorithms"]]
    overall = rate_overall(rated)

    return {
        "components": components,
        "overall_level": overall,
    }


# ==================================================
# SESSION STATE + INVENTORY INPUT
# ==================================================
def init_quantum_state():
    if "inventory" not in ss:
        ss.inventory = deepcopy(SAMPLE_INVENTORY)
        ss.inventory_source = "sample"
        ss.inventory_error = None
        ss.inventory_editor = json.dumps(SAMPLE_INVENTORY, indent=2)
        ss.inv_mtime = None
        ss.quantum = assess_inventory(ss.inventory)


def _apply_inventory_text():
    try:
        ss.inventory = validate_inventory(json.loads(ss.inventory_editor))
        ss.inventory_source = "page editor"
        ss.inventory_error = None
    except Exception as error:
        ss.inventory_error = f"Invalid inventory: {error}"


def _reset_inventory():
    ss.inventory = deepcopy(SAMPLE_INVENTORY)
    ss.inventory_source = "sample"
    ss.inventory_error = None
    ss.inventory_editor = json.dumps(SAMPLE_INVENTORY, indent=2)


def refresh_inventory():
    """Reload crypto_inventory.json if it changed, then recompute."""
    if INVENTORY_PATH.exists():
        mtime = INVENTORY_PATH.stat().st_mtime

        if ss.inv_mtime != mtime:
            ss.inv_mtime = mtime
            try:
                raw = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
                ss.inventory = validate_inventory(raw)
                ss.inventory_source = INVENTORY_PATH.name
                ss.inventory_error = None
                ss.inventory_editor = json.dumps(ss.inventory, indent=2)
            except Exception as error:
                ss.inventory_error = (
                    f"Could not load {INVENTORY_PATH.name}: {error}"
                )

    # Always recalculate from the current inventory.
    ss.quantum = assess_inventory(ss.inventory)


# ==================================================
# QUANTUM RISK ASSESSMENT PAGE
# ==================================================
def _panel():
    refresh_inventory()
    q = ss.quantum
    comps = q["components"]

    serious = sum(c["rating"] in ("HIGH", "CRITICAL") for c in comps.values())

    top = st.columns(3)
    top[0].metric(
        "Overall quantum risk",
        f"{icon(q['overall_level'])} {q['overall_level']}",
    )
    top[1].metric("Components rated High or Critical", f"{serious} of {len(comps)}")
    top[2].metric("Components assessed", len(comps))

    # Stacked bar: how many algorithms per tier, per component
    names = list(comps)
    fig = go.Figure()
    for tier in range(1, 6):
        fig.add_trace(go.Bar(
            name=f"Tier {tier} – {TIER_LABELS[tier]}",
            x=names,
            y=[c["tiers"].count(tier) for c in comps.values()],
            marker_color=TIER_COLORS[tier],
        ))
    fig.update_layout(
        barmode="stack",
        title="Algorithms per vulnerability tier",
        yaxis=dict(title="Algorithms", dtick=1),
        height=280,
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", y=-0.25),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cryptographic Risk Assessment")

    for name, comp in comps.items():
        with st.container(border=True):
            left, right = st.columns([4, 1])

            left.markdown(f"#### {name}")
            left.markdown(
                f"{icon(comp['rating'])} **{comp['rating']}** — {comp['status']}"
            )
            left.markdown(f"`{comp['profile']}`")
            left.markdown(f"**Threat:** {comp['threat']}")
            left.markdown(f"**Migration:** {comp['migration']}")

            right.metric(
                "High-risk algorithms",
                f"{comp['high_count']} of {comp['total']}",
            )

            if not comp["details"].empty:
                with st.expander("Algorithm details"):
                    st.dataframe(
                        comp["details"],
                        hide_index=True,
                        use_container_width=True,
                    )

    if ss.inventory_source == "sample":
        st.caption(
            "Illustrative dashboard using sample configurations, "
            "not live measurements."
        )
    else:
        st.caption(
            f"Assessment based on inventory from {ss.inventory_source}; "
            "this is a configuration review, not a live network scan."
        )


def render_quantum_page():
    st.header("🔐 Quantum Risk Assessment")
    st.caption(
        "Runs independently of the attack detector. Recalculates whenever "
        "the cryptographic inventory changes."
    )

    with st.expander(
        f"Cryptographic inventory (source: {ss.inventory_source})"
    ):
        st.caption(
            f"Place a `{INVENTORY_PATH.name}` next to app.py to feed the "
            "engine automatically, or edit the JSON here."
        )
        st.text_area(
            "Inventory JSON",
            key="inventory_editor",
            height=300,
        )
        b1, b2, _ = st.columns([1, 1, 4])
        b1.button("Apply", on_click=_apply_inventory_text, type="primary")
        b2.button("Use sample", on_click=_reset_inventory)

    if ss.inventory_error:
        st.error(ss.inventory_error)

    with st.expander("How ratings are decided"):
        st.markdown(
            "**Algorithm tiers (1 = safest, 5 = worst)**\n"
            "- **5 Severe:** broken by Shor's algorithm (RSA, ECC, DH, DSA) "
            "or already broken classically (DES, RC4)\n"
            "- **4 High:** deprecated or classically weak (SHA-1, MD5, 3DES)\n"
            "- **3 Moderate:** margin reduced by Grover (AES-128) or "
            "algorithm not recognised\n"
            "- **2 Low:** adequate margin, review for long-term use "
            "(AES-192, SHA-224/256)\n"
            "- **1 Minimal:** strong margin or post-quantum (AES-256, "
            "SHA-384/512, SHA-3, ML-KEM, ML-DSA, hybrids)\n\n"
            "Tier 4-5 algorithms count as **high-risk**.\n\n"
            "**Component rating**\n"
            "- **CRITICAL:** more than 50% of its algorithms are high-risk\n"
            "- **HIGH:** at least one high-risk algorithm (50% or fewer)\n"
            "- **MODERATE:** no high-risk algorithm, but at least one tier 3\n"
            "- **LOW:** everything is tier 1-2\n\n"
            "**Overall rating** uses the same rule across components: "
            "CRITICAL if more than half the components are Critical, "
            "HIGH if any component is High or Critical, MODERATE if any is "
            "Moderate, otherwise LOW.\n\n"
            "These tiers and thresholds are engineering judgements, "
            "not an official standard."
        )

    st.fragment(run_every=3.0)(_panel)()