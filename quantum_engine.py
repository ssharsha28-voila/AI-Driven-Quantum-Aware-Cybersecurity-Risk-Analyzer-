"""
Quantum Risk Engine + Quantum Risk Assessment page (attack-driven).

Independent of Random Forest attack detection, but driven by its output:
the detected attack decides WHICH component is assessed.

Config file (same folder): crypto_inventory.json
    {
      "attack_map": {attack: component name},
      "components": {component: {key_exchange, signature, encryption, hash}}
    }

How it decides (no numeric scores):
  1. Every algorithm is placed in a vulnerability TIER from 1 to 5.
  2. Tier 4-5 algorithms count as "high-risk".
  3. A component is rated from the share of its algorithms that are high-risk.

app.py uses:
    init_quantum_state()      once at start
    refresh_inventory()       every run (reloads file if changed, recomputes)
    assess_attack(label)      assessment of the component hit by an attack
    render_quantum_page(attack)  Quantum Risk Assessment page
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

# Edit this file to change the cryptography of each component or the
# attack -> component mapping. It is re-read automatically when it changes.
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
# DEFAULT CONFIG (used only if crypto_inventory.json is missing/invalid)
# ==================================================
SLOTS = ["key_exchange", "signature", "encryption", "hash"]

SLOT_LABELS = {
    "key_exchange": "Key Exchange",
    "signature": "Signature",
    "encryption": "Encryption",
    "hash": "Hash",
}

DEFAULT_ATTACK_MAP = {
    "BRUTE FORCE": "Authentication Server",
    "PORT SCAN": "Network Perimeter / Firewall",
    "DOS/DDOS": "Network Service Endpoint",
    "WEB ATTACK": "Web Application Firewall / Gateway",
    "INFILTRATION": "Internal Network / Endpoint",
    "BOT": "Outbound Proxy / DNS Gateway",
}

DEFAULT_INVENTORY = {
    "Authentication Server": {
        "key_exchange": "RSA-2048",
        "signature": "ECDSA P-256",
        "encryption": "AES-128",
        "hash": "SHA-1",
    },
    "Network Perimeter / Firewall": {
        "key_exchange": "DH-2048",
        "signature": "RSA-2048",
        "encryption": "AES-256",
        "hash": "SHA-256",
    },
    "Network Service Endpoint": {
        "key_exchange": "ECDH P-256",
        "signature": "ECDSA P-256",
        "encryption": "AES-256",
        "hash": "SHA-384",
    },
    "Web Application Firewall / Gateway": {
        "key_exchange": "ECDH P-256",
        "signature": "RSA-2048",
        "encryption": "AES-128",
        "hash": "SHA-256",
    },
    "Internal Network / Endpoint": {
        "key_exchange": "ECDH P-384",
        "signature": "ECDSA P-384",
        "encryption": "AES-256",
        "hash": "SHA-384",
    },
    "Outbound Proxy / DNS Gateway": {
        "key_exchange": "X25519",
        "signature": "Ed25519",
        "encryption": "ChaCha20-Poly1305",
        "hash": "SHA-256",
    },
}


# ==================================================
# CONFIG VALIDATION
# ==================================================
def validate_inventory(raw):
    """Validate and normalise the components dict."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            "'components' must be a non-empty JSON object keyed by component name."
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


def validate_config(raw):
    """
    Validate the whole file. Returns (inventory, attack_map).
    Also accepts the older flat format (components only); the default
    attack map is then used.
    """
    if not isinstance(raw, dict) or not raw:
        raise ValueError("File must be a non-empty JSON object.")

    if "components" in raw:
        components_raw = raw["components"]
        map_raw = raw.get("attack_map", DEFAULT_ATTACK_MAP)
    else:
        components_raw = {k: v for k, v in raw.items() if not k.startswith("_")}
        map_raw = DEFAULT_ATTACK_MAP

    inventory = validate_inventory(components_raw)

    if not isinstance(map_raw, dict):
        raise ValueError("'attack_map' must be a JSON object.")

    attack_map = {}
    for attack, component in map_raw.items():
        component = str(component).strip()
        if component not in inventory:
            raise ValueError(
                f"attack_map: '{attack}' points to '{component}', which is "
                "not defined in 'components'."
            )
        attack_map[str(attack).strip().upper()] = component

    return inventory, attack_map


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
    """Assess every component. Recomputed whenever the file changes."""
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

    return {"components": components}


def assess_attack(attack):
    """
    Quantum assessment of the component affected by a detected attack.
    Returns a dict (component, attack, rating, threat, migration, ...)
    or None if the attack has no mapped component.
    """
    key = str(attack).strip().upper()
    component = ss.attack_map.get(key)
    if component is None:
        return None

    result = ss.quantum["components"].get(component)
    if result is None:
        return None

    return {"attack": key, "component": component, **result}


# ==================================================
# SESSION STATE + FILE INPUT
# ==================================================
def init_quantum_state():
    if "inventory" not in ss:
        ss.inventory = deepcopy(DEFAULT_INVENTORY)
        ss.attack_map = deepcopy(DEFAULT_ATTACK_MAP)
        ss.inventory_source = "built-in defaults"
        ss.inventory_error = None
        ss.inv_mtime = None
        ss.quantum = assess_inventory(ss.inventory)


def refresh_inventory():
    """Reload crypto_inventory.json if it changed, then recompute."""
    if INVENTORY_PATH.exists():
        mtime = INVENTORY_PATH.stat().st_mtime

        if ss.inv_mtime != mtime:
            ss.inv_mtime = mtime
            try:
                raw = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
                inventory, attack_map = validate_config(raw)
                ss.inventory = inventory
                ss.attack_map = attack_map
                ss.inventory_source = INVENTORY_PATH.name
                ss.inventory_error = None
            except Exception as error:
                # Keep the last good configuration and report the problem.
                ss.inventory_error = (
                    f"Could not load {INVENTORY_PATH.name}: {error}"
                )

    # Always recalculate from the current inventory.
    ss.quantum = assess_inventory(ss.inventory)


# ==================================================
# QUANTUM RISK ASSESSMENT PAGE (depends on the detected attack)
# ==================================================
def _panel(attack):
    refresh_inventory()

    impact = assess_attack(attack) if attack else None

    if ss.inventory_error:
        st.error(ss.inventory_error)

    if impact is None:
        if attack:
            st.warning(
                f"No component is mapped to '{attack}' in "
                f"{INVENTORY_PATH.name}."
            )
        else:
            st.info(
                "No attack detected yet. The quantum assessment of the "
                "affected component appears here once an attack is detected."
            )
        return

    rating = impact["rating"]

    st.subheader(f"Affected component: {impact['component']}")

    top = st.columns(3)
    top[0].metric("Detected attack", impact["attack"])
    top[1].metric("Quantum risk", f"{icon(rating)} {rating}")
    top[2].metric(
        "High-risk algorithms",
        f"{impact['high_count']} of {impact['total']}",
    )

    with st.container(border=True):
        st.markdown(f"{icon(rating)} **{rating}** — {impact['status']}")
        st.markdown(f"`{impact['profile']}`")
        st.markdown(f"**Threat:** {impact['threat']}")
        st.markdown(f"**Migration:** {impact['migration']}")

    if not impact["details"].empty:
        with st.expander("Algorithm details", expanded=True):
            st.dataframe(
                impact["details"],
                hide_index=True,
                use_container_width=True,
            )

    st.caption(
        f"Configuration read from {ss.inventory_source}; this is a "
        "configuration review, not a live network scan."
    )


def render_quantum_page(attack=None):
    st.header("🔐 Quantum Risk Assessment")
    st.caption(
        "Shows the quantum risk of the component affected by the most "
        f"recent attack. Edit {INVENTORY_PATH.name} to change the "
        "cryptography; changes are picked up automatically."
    )

    st.fragment(run_every=3.0)(_panel)(attack)