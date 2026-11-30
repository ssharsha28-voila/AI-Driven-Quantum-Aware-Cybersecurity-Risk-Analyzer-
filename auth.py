"""
Simple login gate for the Streamlit dashboard (demo-grade).

Usage in app.py:
    from auth import require_login, logout_button
    require_login()      # right after st.set_page_config(...)
    logout_button()      # inside the sidebar

Create users from a terminal (no default accounts are shipped):
    python auth.py add alice admin
    python auth.py add bob analyst

Passwords are stored only as salted PBKDF2 hashes in users.json.
Keep users.json out of version control.
"""
from pathlib import Path
import hashlib
import hmac
import json
import os
import time

import streamlit as st

ss = st.session_state

USERS_PATH = Path(__file__).resolve().parent / "users.json"

ITERATIONS = 200_000
MAX_ATTEMPTS = 5          # failed tries per account before lockout
LOCKOUT_SECONDS = 60
MIN_PASSWORD_LENGTH = 10
ROLES = ("admin", "analyst")


# ==================================================
# PASSWORD HASHING
# ==================================================
def hash_password(password, salt=None):
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, ITERATIONS
    )
    return f"{ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password, stored):
    try:
        iterations, salt_hex, digest_hex = stored.split("$")
        candidate = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations),
        )
    except (ValueError, AttributeError):
        return False

    return hmac.compare_digest(candidate.hex(), digest_hex)


# Used so unknown usernames cost the same time as wrong passwords.
_DUMMY_HASH = hash_password("not-a-real-password")


# ==================================================
# USER STORE
# ==================================================
def _read_users():
    if not USERS_PATH.exists():
        return {}

    try:
        data = json.loads(USERS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}

    return data if isinstance(data, dict) else {}


# ==================================================
# LOGIN PAGE STYLING + ANIMATED BACKGROUND
# Pure CSS (no JavaScript, no extra packages):
#   * tilted glossy rings spinning in 3D
#   * a DNA double helix made of animated rungs
#   * drifting glow particles over a faint grid
# ==================================================
LOGIN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; color: #f3eeee; }
.stApp {
    background:
        radial-gradient(900px 520px at 80% -10%, rgba(232,52,28,.26), transparent 60%),
        radial-gradient(700px 420px at -10% 110%, rgba(232,52,28,.14), transparent 60%),
        #070304;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
section[data-testid="stSidebar"] { display: none; }

/* page content sits above the animation */
.block-container { position: relative; z-index: 2; padding-top: 5rem; max-width: 1200px; }

/* ---------- animated background ---------- */
.qbg {
    position: fixed; inset: 0; z-index: 0; overflow: hidden; pointer-events: none;
    perspective: 1100px;
}

/* Falling hexadecimal byte columns: kept behind the foreground animation. */
.qbg .hex-rain {
    position: absolute; inset: -110% 0 0; z-index: 0; overflow: hidden;
    display: flex; justify-content: space-around; pointer-events: none;
    opacity: .48;
    -webkit-mask-image: linear-gradient(to bottom, transparent 0%, #000 15%, #000 82%, transparent 100%);
    mask-image: linear-gradient(to bottom, transparent 0%, #000 15%, #000 82%, transparent 100%);
}
.qbg .hex-column {
    flex: 0 0 2.5%;
    color: rgba(232, 52, 28, .72);
    font: 500 11px/1.9 'JetBrains Mono', monospace;
    letter-spacing: .12em;
    white-space: pre;
    overflow-wrap: anywhere;
    text-shadow: 0 0 8px rgba(232, 52, 28, .55);
    opacity: var(--opacity);
    transform: translateY(-15%);
    animation: hex-fall var(--duration) linear infinite;
    animation-delay: var(--delay);
}
@keyframes hex-fall {
    from { transform: translateY(-12%); }
    to   { transform: translateY(115%); }
}

.qbg .grid {
    position: absolute; inset: 0; z-index: 1;
    background-image:
        linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
    background-size: 64px 64px;
    -webkit-mask: radial-gradient(ellipse at center, #000 30%, transparent 75%);
    mask: radial-gradient(ellipse at center, #000 30%, transparent 75%);
}

/* rings */
.qbg .float {
    position: absolute; z-index: 2; width: var(--s); height: var(--s);
    left: var(--x); top: var(--y);
    transform-style: preserve-3d;
    animation: bob var(--fd) ease-in-out infinite alternate;
}
.qbg .ring {
    width: 100%; height: 100%; border-radius: 50%;
    background: conic-gradient(#2a0403, #e8341c, #ff8a6e, #e8341c, #3a0705, #120201, #3a0705, #e8341c, #2a0403);
    -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - var(--t)), #000 calc(100% - var(--t) + 1px));
    mask: radial-gradient(farthest-side, transparent calc(100% - var(--t)), #000 calc(100% - var(--t) + 1px));
    filter: drop-shadow(0 0 22px rgba(232,52,28,.55));
    opacity: var(--o);
    animation: spin var(--d) linear infinite;
}
@keyframes spin {
    from { transform: rotateX(var(--rx)) rotateY(var(--ry)) rotateZ(0deg); }
    to   { transform: rotateX(var(--rx)) rotateY(var(--ry)) rotateZ(360deg); }
}
@keyframes bob {
    from { transform: translate3d(0, -18px, 0); }
    to   { transform: translate3d(0, 18px, 0); }
}


/* particles */
.qbg .p {
    position: absolute; z-index: 2; bottom: -10px; left: var(--x);
    width: var(--z); height: var(--z); border-radius: 50%;
    background: #ff6a4d; box-shadow: 0 0 10px #e8341c;
    opacity: 0;
    animation: rise var(--d) linear infinite; animation-delay: var(--dl);
}
@keyframes rise {
    0%   { transform: translateY(0) scale(.6); opacity: 0; }
    15%  { opacity: .9; }
    100% { transform: translateY(-110vh) scale(1.2); opacity: 0; }
}

@media (prefers-reduced-motion: reduce) {
    .qbg .ring, .qbg .float, .qbg .p, .qbg .hex-column { animation: none !important; }
}

/* ---------- login card ---------- */
.login-eyebrow {
    font-family: 'JetBrains Mono', monospace; font-size: .68rem; letter-spacing: .22em;
    text-transform: uppercase; color: #8b8486; display: flex; align-items: center; gap: .6rem;
}
.login-dot {
    width: 8px; height: 8px; border-radius: 50%; background: #e8341c;
    box-shadow: 0 0 10px #e8341c; animation: blink 1.6s infinite;
}
@keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: .35; } }
.login-title {
    font-family: 'JetBrains Mono', monospace; font-weight: 700; text-transform: uppercase;
    font-size: 2.3rem; line-height: 1.08; margin: .8rem 0 .5rem 0; letter-spacing: -0.01em;
}
.login-title span { color: #e8341c; }
.login-sub { color: #8b8486; font-size: .9rem; margin-bottom: 1.4rem; }

div[data-testid="stForm"] {
    position: relative;
    background: rgba(16, 10, 11, .72);
    -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,.09);
    border-radius: 2px; padding: 1.6rem 1.5rem;
    box-shadow: 0 20px 60px rgba(0,0,0,.55), 0 0 40px rgba(232,52,28,.08);
}
div[data-testid="stForm"]::before, div[data-testid="stForm"]::after {
    content: ""; position: absolute; width: 14px; height: 14px; border: 1px solid #e8341c;
}
div[data-testid="stForm"]::before { top: -1px; left: -1px; border-right: 0; border-bottom: 0; }
div[data-testid="stForm"]::after  { bottom: -1px; right: -1px; border-left: 0; border-top: 0; }

div[data-testid="stTextInput"] label p {
    font-family: 'JetBrains Mono', monospace; font-size: .68rem !important;
    text-transform: uppercase; letter-spacing: .16em; color: #8b8486;
}
div[data-testid="stTextInput"] input {
    background: #0b0607; border-radius: 2px; color: #f3eeee;
    font-family: 'JetBrains Mono', monospace; font-size: .9rem;
}
div[data-baseweb="input"], div[data-baseweb="base-input"] {
    background: #0b0607 !important; border-radius: 2px !important;
    border-color: rgba(255,255,255,.1) !important;
}
div[data-baseweb="input"]:focus-within { border-color: #e8341c !important; box-shadow: 0 0 0 1px #e8341c; }

.stButton > button, div[data-testid="stFormSubmitButton"] button {
    font-family: 'JetBrains Mono', monospace; font-size: .78rem; text-transform: uppercase;
    letter-spacing: .1em; border-radius: 2px; padding: .65rem 1rem; transition: all .15s ease;
}
div[data-testid="stFormSubmitButton"] button[kind="primary"],
div[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] {
    background: #e8341c; border: 1px solid #e8341c; color: #fff; font-weight: 700; width: 100%;
}
div[data-testid="stFormSubmitButton"] button[kind="primary"]:hover,
div[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]:hover {
    background: #ff4a30; box-shadow: 0 0 26px rgba(232,52,28,.5);
}
div[data-testid="stAlert"] {
    border-radius: 2px; border: 1px solid rgba(255,255,255,.08); background: #160d0e;
    font-family: 'JetBrains Mono', monospace; font-size: .8rem;
}
</style>
"""


def _login_background_html():
    """Build the animated background markup (hex rain, rings, particles)."""
    rings = [
        # size, left, top, thickness, spin s, float s, rotateX, rotateY, opacity
        ("460px", "-8%",  "52%", "46px", "26s", "7s",  "68deg", "12deg",  ".95"),
        ("300px", "58%",  "-6%", "30px", "20s", "6s",  "62deg", "-18deg", ".85"),
        ("220px", "36%",  "68%", "22px", "17s", "8s",  "72deg", "24deg",  ".75"),
        ("160px", "12%",  "8%",  "16px", "14s", "5s",  "58deg", "-30deg", ".7"),
        ("380px", "78%",  "60%", "34px", "30s", "9s",  "66deg", "-10deg", ".8"),
    ]
    parts = ['<div class="qbg"><div class="hex-rain">']

    # Each column contains a different stream of hexadecimal bytes.
    hex_rows = [
        "A7 0F 3C 9D  E2 61  B8 04",
        "4D C1 88 2A  7F 03  D6 9B",
        "F0 2E 71 A4  0C D8  53 9F",
        "19 B6 0A E3  C7 42  8D 51",
        "6B 90 2F D1  34 A8  0E C5",
    ]
    for i in range(30):
        stream = "<br>".join(hex_rows[(i + row) % len(hex_rows)] for row in range(15))
        opacity = 0.22 + (i % 5) * 0.09
        duration = 13 + (i * 7) % 17
        delay = -((i * 3) % 19)
        parts.append(
            f'<div class="hex-column" style="--opacity:{opacity};'
            f'--duration:{duration}s;--delay:{delay}s">{stream}</div>'
        )
    parts.append('</div><div class="grid"></div>')

    for s, x, y, t, d, fd, rx, ry, o in rings:
        parts.append(
            f'<div class="float" style="--s:{s};--x:{x};--y:{y};--fd:{fd}">'
            f'<div class="ring" style="--t:{t};--d:{d};--rx:{rx};--ry:{ry};--o:{o}"></div>'
            f'</div>'
        )


    for i in range(22):
        left = (i * 37) % 100
        size = 2 + (i % 4)
        dur = 9 + (i * 7) % 10
        delay = -((i * 5) % 14)
        parts.append(
            f'<div class="p" style="--x:{left}%;--z:{size}px;--d:{dur}s;--dl:{delay}s"></div>'
        )

    parts.append('</div>')
    return "".join(parts)


def _render_login_header():
    st.markdown(LOGIN_CSS, unsafe_allow_html=True)
    st.markdown(_login_background_html(), unsafe_allow_html=True)


# ==================================================
# LOGIN LOGIC
# ==================================================
@st.cache_resource
def _tracker():
    """Failed-attempt counters shared by all sessions in this process."""
    return {}


def _attempt(username, password, users):
    name = username.strip().lower()
    known = name in users

    # Unknown names share one counter so the tracker cannot grow forever.
    record = _tracker().setdefault(
        name if known else "__unknown__",
        {"fails": 0, "locked_until": 0.0},
    )

    now = time.time()
    if record["locked_until"] > now:
        wait = int(record["locked_until"] - now) + 1
        return None, f"Too many failed attempts. Try again in {wait}s."

    stored = users[name].get("password_hash", "") if known else _DUMMY_HASH
    password_ok = verify_password(password, stored)

    if known and password_ok:
        record["fails"] = 0
        role = users[name].get("role", "analyst")
        return {"name": name, "role": role}, ""

    record["fails"] += 1
    if record["fails"] >= MAX_ATTEMPTS:
        record["fails"] = 0
        record["locked_until"] = now + LOCKOUT_SECONDS

    # Same message whether the username or the password was wrong.
    return None, "Invalid username or password."


def require_login():
    """Show the login page and stop the app until someone signs in."""
    if ss.get("auth_user"):
        return ss.auth_user

    _render_login_header()

    users = _read_users()

    left, middle, _right = st.columns([1.1, 1, 0.9])

    with left:
        st.markdown(
            '<div class="login-eyebrow"><span class="login-dot"></span>'
            'Secure access</div>'
            '<div class="login-title">Quantum-aware<br>'
            '<span>security monitor</span></div>'
            '<div class="login-sub">Real-time threat detection and '
            'post-quantum risk assessment. Sign in to continue.</div>',
            unsafe_allow_html=True,
        )

    with middle:
        if not users:
            st.error(
                "No user accounts exist yet. Create one in a terminal with "
                "`python auth.py add <username> admin`, then reload this page."
            )
            st.stop()

        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", type="primary")

        if submitted:
            user, message = _attempt(username, password, users)

            if user:
                ss.auth_user = user
                st.rerun()
            else:
                st.error(message)

    st.stop()


def _logout():
    # Clear everything so the next person never sees earlier alerts.
    for key in list(ss.keys()):
        del ss[key]


def logout_button():
    user = ss.get("auth_user")

    if not user:
        return

    st.caption(f"Signed in as **{user['name']}** ({user['role']})")
    st.button("Log out", on_click=_logout, use_container_width=True)


# ==================================================
# COMMAND LINE: python auth.py add <username> [role]
# ==================================================
def _cli():
    import getpass
    import sys

    if len(sys.argv) < 3 or sys.argv[1] != "add":
        print("Usage: python auth.py add <username> [admin|analyst]")
        return

    name = sys.argv[2].strip().lower()
    role = sys.argv[3] if len(sys.argv) > 3 else "analyst"

    if role not in ROLES:
        print(f"Role must be one of: {', '.join(ROLES)}")
        return

    password = getpass.getpass("Password: ")

    if password != getpass.getpass("Confirm password: "):
        print("Passwords do not match.")
        return

    if len(password) < MIN_PASSWORD_LENGTH:
        print(f"Use at least {MIN_PASSWORD_LENGTH} characters.")
        return

    users = _read_users()
    users[name] = {"password_hash": hash_password(password), "role": role}
    USERS_PATH.write_text(json.dumps(users, indent=2), encoding="utf-8")
    print(f"Saved user '{name}' ({role}) to {USERS_PATH.name}")


if __name__ == "__main__":
    _cli()