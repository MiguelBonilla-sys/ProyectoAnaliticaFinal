"""
AI-powered invoice extractor.
Backend priority: Ollama (local) → HuggingFace Inference API (cloud).
Returns None on failure so caller falls back to regex.
"""
import json
import re
import time
import warnings

from .config import (
    HF_API_TOKEN, HF_GENERATIVE_MODEL,
    OLLAMA_BASE_URL, OLLAMA_MODEL,
)

_SYSTEM_PROMPT = """\
You are a data extraction assistant. Extract invoice data from SuperStore invoice text.

Return ONLY a JSON object with these exact keys (use null for missing values):
  row_id          — integer invoice number after "#"
  order_id        — string (e.g. "CA-2012-123456"), null if absent
  order_date      — ISO date string "YYYY-MM-DD" (convert "Mar 06 2012" → "2012-03-06")
  ship_mode       — one of "First Class","Second Class","Standard Class","Same Day", or null
  postal_code     — 5-digit string ZIP code or null
  city            — string city name or null
  state           — string state/province or null
  country         — string country name or null
  product_name    — string full product name
  sub_category    — first part before comma in category line (e.g. "Chairs")
  category        — second part (e.g. "Furniture")
  product_id      — product code string (e.g. "FUR-CH-4421")
  quantity        — integer
  unit_cost       — float (Rate column)
  subtotal        — float (Subtotal line)
  discount_pct    — float percentage only (e.g. 20 for "20%"), 0.0 if no discount
  discount_amount — float dollar amount of discount, 0.0 if none
  shipping_fee    — float, 0.0 if absent
  total           — float (Total line)
  balance_due     — float (Balance Due line)

Rules:
- Return ONLY the JSON object. No markdown fences, no explanation.
- Use null (not empty string) for truly missing fields.
- Numeric fields must be numbers, not strings.\
"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


# ── JSON parsing ───────────────────────────────────────────────────────────────

def _parse_response(raw: str) -> dict | None:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\n?", "", raw)
        raw = re.sub(r"\n?```\s*$", "", raw)
    m = _JSON_RE.search(raw)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return None


def _validate(rec: dict) -> bool:
    try:
        if rec.get("row_id") is not None:
            int(rec["row_id"])
        if rec.get("total") is not None:
            float(rec["total"])
        if rec.get("product_name") is None and rec.get("subtotal") is None:
            return False
        return True
    except (ValueError, TypeError):
        return False


# ── Ollama backend ─────────────────────────────────────────────────────────────

def _ollama_available() -> bool:
    if not OLLAMA_MODEL:
        return False
    try:
        import urllib.request
        urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        return True
    except Exception:
        return False


def _call_ollama(text: str) -> str | None:
    import urllib.request
    import urllib.error

    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Extract invoice data from this text:\n\n{text}"},
        ],
        "stream": False,
        "options": {"temperature": 0},
    }).encode()

    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())["message"]["content"]


# ── HuggingFace backend ────────────────────────────────────────────────────────

_hf_client = None


def _get_hf_client():
    global _hf_client
    if _hf_client is None and HF_API_TOKEN:
        from huggingface_hub import InferenceClient
        _hf_client = InferenceClient(token=HF_API_TOKEN, model=HF_GENERATIVE_MODEL)
    return _hf_client


def _call_hf(text: str) -> str | None:
    client = _get_hf_client()
    if client is None:
        return None
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": f"Extract invoice data from this text:\n\n{text}"},
    ]
    resp = client.chat_completion(messages=messages, max_tokens=800, temperature=0.01)
    return resp.choices[0].message.content or None


# ── Main entry point ───────────────────────────────────────────────────────────

def extract_one_ai(text: str, source_file: str, filename_customer: str) -> dict | None:
    use_ollama = _ollama_available()

    backends = []
    if use_ollama:
        backends.append(("ollama", _call_ollama))
    if HF_API_TOKEN:
        backends.append(("hf", _call_hf))

    if not backends:
        return None

    for backend_name, call_fn in backends:
        last_exc = None
        for attempt, wait in enumerate([0, 1, 3]):
            if wait:
                time.sleep(wait)
            try:
                raw = call_fn(text)
                if not raw:
                    break
                rec = _parse_response(raw)
                if rec is None:
                    warnings.warn(f"[extract_ai:{backend_name}] JSON parse failed for {source_file}")
                    break
                if not _validate(rec):
                    warnings.warn(f"[extract_ai:{backend_name}] Validation failed for {source_file}")
                    break
                rec["customer_name"] = filename_customer
                rec["source_file"] = source_file
                rec["error"] = None
                rec["_ai_backend"] = backend_name
                return rec
            except Exception as e:
                last_exc = e
                warnings.warn(f"[extract_ai:{backend_name}] Attempt {attempt + 1} failed for {source_file}: {e}")
                is_http = "HTTP" in type(e).__name__ or "Http" in type(e).__name__ or "URLError" in type(e).__name__
                if not is_http:
                    break

        if last_exc:
            warnings.warn(f"[extract_ai:{backend_name}] All attempts failed for {source_file}: {last_exc}")

    return None
