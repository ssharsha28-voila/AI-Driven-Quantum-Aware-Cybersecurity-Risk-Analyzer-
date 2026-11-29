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

    st.title("🛡️ Quantum-Aware Security Monitor")
    st.subheader("Sign in")

    users = _read_users()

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