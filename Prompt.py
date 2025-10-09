# ---------------------------
# Replacement block: safe Ollama + fallback behavior
# Paste this in your Prompt.py replacing previous run_ollama / llm_rescore functions.
# ---------------------------
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from math import ceil

def is_ollama_available() -> bool:
    # keep existing check logic but robust
    return (shutil.which("ollama") is not None) or (os.path.exists(OLLAMA_CLI) and os.access(OLLAMA_CLI, os.X_OK))

def _local_rule_rewrite(raw_prompt: str, aggressiveness: float) -> str:
    """
    Deterministic local fallback that 'improves' prompts using templates and heuristics.
    It's not a real LLM, but makes the UI usable in deployments without Ollama.
    """
    text = raw_prompt.strip()
    # simple heuristics: detect intent tokens
    lower = text.lower()
    parts = []

    # If user asks to "write" or "create" a long text: add structure
    if re.search(r'\b(write|compose|create|draft|make)\b', lower):
        # determine length hint if present
        m = re.search(r'(\b\d{1,4}\s*(?:word|words|min|minute|minutes)\b)', lower)
        length = m.group(1) if m else "a medium-length"
        parts.append(f"Write {length} {'' if 'script' in lower else 'piece'} that includes a clear hook, structure (intro, body, conclusion), and a call to action.")
    # For "logo", "design", "image" prompts: add style specs
    if re.search(r'\b(logo|design|image|illustration|icon)\b', lower):
        parts.append("Specify style (minimal / flat / realistic), color palette, aspect ratio, and intended use (favicon, banner).")
    # For "code" prompts:
    if re.search(r'\b(code|script|function|implement|python|javascript)\b', lower):
        parts.append("Include language, dependencies, example input/output, and constraints (performance, memory).")
    # For "video", "script", "youtube":
    if re.search(r'\b(video|youtube|yt|script)\b', lower):
        parts.append("Include duration, hook, timestamps, B-roll suggestions, tone, and CTA.")
    # If none matched, produce a general improvement
    if not parts:
        parts.append("Clarify the goal, desired length, tone, and any constraints. Provide 3–5 bullet point details.")

    # Aggressiveness modifies how opinionated rewrite is
    if aggressiveness >= 0.75:
        tone_note = "Be direct and prescriptive; add specific examples and exact formatting."
    elif aggressiveness >= 0.4:
        tone_note = "Be helpful and specific; add structure and examples."
    else:
        tone_note = "Be conservative: keep original intent but clarify and structure."

    # Compose a clean 'improved prompt'
    improved = f"{text}\n\nImproved prompt: {parts[0]} {(' '.join(parts[1:]) + ' ') if len(parts) > 1 else ''}{tone_note}"
    # Truncate if too long
    if len(improved) > 1200:
        improved = improved[:1200].rsplit(' ', 1)[0] + "..."
    return improved

def run_ollama_or_fallback(model: str, prompt_text: str, aggressiveness: float = 0.5, timeout: int = 60) -> str:
    """
    Try to run Ollama if available; otherwise return a local-rule-based rewrite.
    Use 'aggressiveness' to change local behavior when Ollama not present.
    """
    if is_ollama_available():
        try:
            cli = shutil.which("ollama") or OLLAMA_CLI
            proc = subprocess.run([cli, "run", model], input=prompt_text, text=True, capture_output=True, timeout=timeout)
            if proc.returncode != 0:
                # fall back to rule-based if CLI fails
                return _local_rule_rewrite(prompt_text, aggressiveness)
            out = proc.stdout.strip() or proc.stderr.strip()
            return out
        except Exception:
            return _local_rule_rewrite(prompt_text, aggressiveness)
    else:
        # Ollama not present (Cloud) — use local heuristic improve
        return _local_rule_rewrite(prompt_text, aggressiveness)

def llm_rescore_or_fallback(user_input: str, suggestions: List[Tuple[str, float]], timeout: int = 15) -> List[Tuple[str, float]]:
    """
    If Ollama present, try to ask it to rescore candidate suggestions.
    Otherwise, normalize TF-IDF scores as fallback.
    Returns list of (text, score) where score is in [0,1].
    """
    if not suggestions:
        return []
    if is_ollama_available():
        # Build a light rating prompt — similar to your LLM rating function
        items_text = "\n".join([f"{i+1}. {s[0]}" for i, s in enumerate(suggestions)])
        rating_prompt = (
            "You are an assistant that rates relevance from 0 (not relevant) to 1 (perfectly relevant).\n"
            f"User prompt: {user_input}\nCandidates:\n{items_text}\n\nReturn only newline-separated numbers between 0 and 1."
        )
        try:
            out = run_ollama_or_fallback(DEFAULT_MODEL, rating_prompt, aggressiveness=0.5, timeout=timeout)
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            parsed = []
            for ln in lines[: len(suggestions) ]:
                # extract float from line
                found = None
                for token in ln.replace(")", " ").replace(":", " ").split():
                    try:
                        v = float(token)
                        if 0.0 <= v <= 1.0:
                            found = v
                            break
                    except Exception:
                        continue
                parsed.append(found)
            # combine parsed scores with tfidf fallback
            tfidf_vals = [s[1] for s in suggestions]
            min_t, max_t = min(tfidf_vals), max(tfidf_vals)
            def norm_tf(x):
                return 0.0 if max_t == min_t else (x - min_t) / (max_t - min_t)
            combined = []
            for i, s in enumerate(suggestions):
                tf = norm_tf(s[1])
                lm = parsed[i] if i < len(parsed) and parsed[i] is not None else tf
                score = round(0.55 * lm + 0.45 * tf, 3)
                combined.append((s[0], score))
            combined.sort(key=lambda x: x[1], reverse=True)
            return combined
        except Exception:
            # fallback to normed tfidf
            pass

    # fallback when Ollama absent or fails — normalize tfidf
    tfidf_vals = [s[1] for s in suggestions]
    min_t, max_t = min(tfidf_vals), max(tfidf_vals)
    def norm_tf(x):
        return 0.0 if max_t == min_t else (x - min_t) / (max_t - min_t)
    combined = [(s[0], round(norm_tf(s[1]), 3)) for s in suggestions]
    combined.sort(key=lambda x: x[1], reverse=True)
    return combined

# ---------------------------
# Usage notes in the main flow:
# - Replace calls to run_ollama_simple(...) with run_ollama_or_fallback(..., aggressiveness)
# - Replace llm_rescore(...) calls with llm_rescore_or_fallback(...)
# Example:
#   cleaned = run_ollama_or_fallback(DEFAULT_MODEL, improver_prompt, aggressiveness=aggr, timeout=60)
#   suggestions = suggest_prompt_tfidf(raw)
#   suggestions = llm_rescore_or_fallback(raw, suggestions)
# ---------------------------
