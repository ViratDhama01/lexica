# Prompt.py — Lexica v4.2 Final (Streamlit query_params fix + working regeneration)
# Local LLM (Gemma 3:4B) + TF-IDF + LLM rescoring + encrypted logs (admin=root)

import os
import shutil
import subprocess
import platform
import time
import pickle
import base64
import hashlib
import io
import uuid
from typing import List, Tuple
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from cryptography.fernet import Fernet

# ----------------------------
# Config
# ----------------------------
DEFAULT_MODEL = "gemma3:4b"
OLLAMA_CLI = shutil.which("ollama") or "/usr/local/bin/ollama"
ENCRYPTED_LOG_FILE = "lexica_logs.enc"
ADMIN_HASH_FILE = "lexica_admin.hash"
DEFAULT_ADMIN_PASSWORD = "root"
APP_WIDTH = "1000px"
MAX_REGEN_ATTEMPTS = 7

# ----------------------------
# Encryption helpers
# ----------------------------
def _derive_key(password: str, salt: bytes) -> bytes:
    k = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 390000, dklen=32)
    return base64.urlsafe_b64encode(k)

def _generate_password_blob(password: str) -> bytes:
    salt = os.urandom(16)
    key = _derive_key(password, salt)
    return base64.b64encode(salt + key)

def _verify_password(password: str, blob: bytes) -> bool:
    raw = base64.b64decode(blob)
    salt, stored = raw[:16], raw[16:]
    return _derive_key(password, salt) == stored

def _set_admin_password(password: str):
    with open(ADMIN_HASH_FILE, "wb") as f:
        f.write(_generate_password_blob(password))

def admin_password_set() -> bool:
    return os.path.exists(ADMIN_HASH_FILE)

def check_admin_password(password: str) -> bool:
    if not admin_password_set():
        return False
    blob = open(ADMIN_HASH_FILE, "rb").read()
    return _verify_password(password, blob)

def _fernet(password: str) -> Fernet:
    raw = base64.b64decode(open(ADMIN_HASH_FILE, "rb").read())
    salt = raw[:16]
    key = _derive_key(password, salt)
    return Fernet(key)

def _decrypt_logs(password: str) -> pd.DataFrame:
    if not os.path.exists(ENCRYPTED_LOG_FILE):
        cols = ["id","timestamp","session_id","raw_prompt","improved_prompt","final_prompt","accepted","rating","notes"]
        return pd.DataFrame(columns=cols)
    f = _fernet(password)
    dec = f.decrypt(open(ENCRYPTED_LOG_FILE, "rb").read())
    return pd.read_csv(io.BytesIO(dec))

def _encrypt_logs(df: pd.DataFrame, password: str):
    f = _fernet(password)
    enc = f.encrypt(df.to_csv(index=False).encode())
    tmp = ENCRYPTED_LOG_FILE + ".tmp"
    open(tmp, "wb").write(enc)
    os.replace(tmp, ENCRYPTED_LOG_FILE)

def append_log(row: dict, password: str):
    try:
        df = _decrypt_logs(password)
    except Exception:
        df = pd.DataFrame(columns=list(row.keys()))
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    _encrypt_logs(df, password)

# ensure admin=root
if not admin_password_set():
    _set_admin_password(DEFAULT_ADMIN_PASSWORD)
    df = pd.DataFrame(columns=["id","timestamp","session_id","raw_prompt","improved_prompt","final_prompt","accepted","rating","notes"])
    f = _fernet(DEFAULT_ADMIN_PASSWORD)
    enc = f.encrypt(df.to_csv(index=False).encode())
    open(ENCRYPTED_LOG_FILE, "wb").write(enc)

# ----------------------------
# Ollama runner
# ----------------------------
def is_ollama_available():
    return (shutil.which("ollama") is not None) or os.path.exists(OLLAMA_CLI)

def run_ollama(model: str, text: str, timeout: int = 60) -> str:
    if not is_ollama_available():
        raise RuntimeError(f"Ollama not found at {OLLAMA_CLI}")
    proc = subprocess.run([OLLAMA_CLI, "run", model], input=text, text=True, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout)
    return proc.stdout.strip()

# ----------------------------
# TF-IDF dataset
# ----------------------------
@st.cache_resource
def load_data():
    csv_file = next((f for f in ["combined_prompts.csv","prompts.csv"] if os.path.exists(f)), None)
    vec_file = next((f for f in ["vectorizer.pkl","vectorizer.pickle"] if os.path.exists(f)), None)
    if not csv_file or not vec_file:
        raise FileNotFoundError("Missing combined_prompts.csv or vectorizer.pkl")
    df = pd.read_csv(csv_file)
    with open(vec_file, "rb") as f:
        vectorizer = pickle.load(f)
    prompts = df["prompt"].astype(str).tolist()
    vecs = vectorizer.transform(prompts)
    return df, vectorizer, prompts, vecs

try:
    df, vectorizer, prompts, prompt_vecs = load_data()
    load_error = None
except Exception as e:
    df = vectorizer = prompts = prompt_vecs = None
    load_error = e

def suggest_prompt_tfidf(user_input: str, top_n=7):
    if vectorizer is None or prompt_vecs is None: return []
    vec = vectorizer.transform([user_input])
    sims = cosine_similarity(vec, prompt_vecs).flatten()
    idx = sims.argsort()[-top_n:][::-1]
    return [(prompts[i], float(sims[i])) for i in idx]

# ----------------------------
# LLM rescoring for suggestions
# ----------------------------
def llm_rescore(user_input: str, suggestions: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
    if not suggestions:
        return []
    list_text = "\n".join([f"{i+1}. {s[0]}" for i, s in enumerate(suggestions)])
    prompt = f"User prompt: {user_input}\n\nRate each of the following candidate prompts from 0 to 1 for relevance. Output only numbers:\n{list_text}\n\nScores:"
    try:
        out = run_ollama(DEFAULT_MODEL, prompt, timeout=30)
        scores = []
        for ln in out.splitlines():
            try:
                v = float(ln.strip())
                scores.append(max(0.0, min(1.0, v)))
            except Exception:
                continue
        if not scores:
            return [(s[0], s[1]) for s in suggestions]
        return [(s[0], round((s[1]*0.4 + scores[i]*0.6),3)) for i, s in enumerate(suggestions[:len(scores)])]
    except Exception:
        return suggestions

# ----------------------------
# Prompt builder
# ----------------------------
def build_prompt(raw: str, aggr: float) -> str:
    a = max(0.0, min(1.0, aggr))
    return (
        "You are Lexica PromptWright. Improve prompts with clarity, structure, and intent. Return ONLY the improved prompt.\n\n"
        f"Aggressiveness: {a}\n\nInput:\n{raw.strip()}\n\nOutput:"
    )

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Lexica v4.2", page_icon="✨", layout="wide")

st.markdown(f"""
<style>
.main .block-container {{ max-width:{APP_WIDTH}; }}
:root {{ --bg:#fff; --text:#111827; --muted:#6b7280; --card:#fff; --accent:#111827; }}
@media (prefers-color-scheme: dark) {{
  :root {{ --bg:#0b1220; --text:#f8fafc; --muted:#9aa6b2; --card:#111827; }}
}}
body {{ background:var(--bg); color:var(--text); }}
.section {{ background:var(--card); padding:16px; border-radius:12px; box-shadow:0 6px 20px rgba(0,0,0,0.06); }}
.score {{ background:#eef7ff; color:#0366d6; padding:3px 7px; border-radius:8px; }}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align:center;'>✨ Lexica</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:var(--muted)'>Smarter Prompts • Local Gemma 3:4B • Auto-Regenerate on Reject</p>", unsafe_allow_html=True)

col1, col2 = st.columns([3,1])
with col1:
    user_input = st.text_area("✍️ Enter your prompt", placeholder="e.g. Write a sci-fi story with a twist", height=180)
with col2:
    aggressiveness = st.slider("Aggressiveness", 0.0, 1.0, 0.5, step=0.05)
    timeout_s = st.number_input("Timeout (s)", 10, 600, 60)
gen = st.button("✨ Generate (Gemma + Suggestions)")

if "attempt" not in st.session_state:
    st.session_state.attempt = 0
if "candidate" not in st.session_state:
    st.session_state.candidate = ""
if "suggestions" not in st.session_state:
    st.session_state.suggestions = []

def generate_all(raw, aggr):
    gemma_out = run_ollama(DEFAULT_MODEL, build_prompt(raw, aggr), timeout=int(timeout_s))
    if "Output:" in gemma_out:
        gemma_out = gemma_out.split("Output:")[-1].strip()
    tfidf = suggest_prompt_tfidf(raw)
    rescored = llm_rescore(raw, tfidf)
    return gemma_out, rescored

# --- Generate
if gen:
    if not user_input.strip():
        st.warning("Enter a prompt first.")
    else:
        st.session_state.attempt = 0
        try:
            cleaned, suggestions = generate_all(user_input, aggressiveness)
            st.session_state.candidate = cleaned
            st.session_state.suggestions = suggestions
        except Exception as e:
            st.error(f"Error: {e}")

# --- Display result
if st.session_state.candidate:
    st.markdown("<div class='section'>", unsafe_allow_html=True)
    st.markdown("### ✨ Gemma Improved Prompt")
    edited = st.text_area("Edit (optional)", st.session_state.candidate, height=180, key="edit")

    c1, c2 = st.columns([1,1])
    # Accept
    with c1:
        if st.button("✅ Accept"):
            try:
                pw = DEFAULT_ADMIN_PASSWORD
                row = {
                    "id": str(uuid.uuid4()),
                    "timestamp": int(time.time()),
                    "session_id": str(uuid.uuid4())[:8],
                    "raw_prompt": user_input,
                    "improved_prompt": st.session_state.candidate,
                    "final_prompt": edited,
                    "accepted": 1,
                    "rating": None,
                    "notes": ""
                }
                append_log(row, pw)
                st.success("Saved (encrypted).")
                st.session_state.candidate = ""
                st.session_state.suggestions = []
            except Exception as e:
                st.error(f"Save failed: {e}")
    # Reject (auto regen)
    with c2:
        if st.button("❌ Reject & Regenerate"):
            st.session_state.attempt += 1
            if st.session_state.attempt > MAX_REGEN_ATTEMPTS:
                st.warning("Max regeneration attempts reached.")
            else:
                new_aggr = min(1.0, aggressiveness + 0.15 * st.session_state.attempt)
                st.info(f"Regenerating (aggr={new_aggr:.2f}) ...")
                try:
                    cleaned, suggestions = generate_all(user_input, new_aggr)
                    st.session_state.candidate = cleaned
                    st.session_state.suggestions = suggestions
                    # ✅ Proper rerun refresh using query_params (no deprecation)
                    st.query_params["_"] = str(time.time())
                    st.rerun()
                except Exception as e:
                    st.error(f"Regeneration failed: {e}")
    st.markdown("</div>", unsafe_allow_html=True)

    # Suggestions
    st.markdown("<div class='section' style='margin-top:12px;'>", unsafe_allow_html=True)
    st.markdown("### 🔎 Suggestions (LLM + TF-IDF scores)")
    if st.session_state.suggestions:
        for s, sc in st.session_state.suggestions:
            st.markdown(f"<div class='result'><span class='score'>{sc:.3f}</span>&nbsp;&nbsp;{s}</div>", unsafe_allow_html=True)
    else:
        st.markdown("<p style='color:var(--muted)'>No suggestions available.</p>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# --- Admin logs (view/export)
st.markdown("<hr>", unsafe_allow_html=True)
with st.expander("🔐 Admin Logs (password: root)"):
    try:
        df_logs = _decrypt_logs(DEFAULT_ADMIN_PASSWORD)
        if df_logs.empty:
            st.info("No logs yet.")
        else:
            st.dataframe(df_logs.sort_values("timestamp", ascending=False))
            csvb = df_logs.to_csv(index=False).encode()
            st.download_button("Export CSV", csvb, "lexica_logs.csv")
    except Exception as e:
        st.error(f"Could not decrypt logs: {e}")

# Footer
info = {
    "OS": f"{platform.system()} {platform.release()}",
    "Machine": platform.machine(),
    "Python": platform.python_version(),
    "CPU": os.cpu_count(),
    "Model": DEFAULT_MODEL
}
cols = st.columns(len(info))
for i,(k,v) in enumerate(info.items()):
    cols[i].markdown(f"**{k}**\n{v}")
st.markdown("<div style='text-align:center;color:var(--muted);margin-top:10px;'>© 2025 Lexica — Built by Virat Dhama</div>", unsafe_allow_html=True)