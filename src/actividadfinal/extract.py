"""
PDF text layout (pdfplumber extract_text):

    SuperStore INVOICE
    # 36258
    Date: Mar 06 2012
    Bill To: Ship To:
    Ship Mode: First Class
    Aaron Bergman 98103, Seattle,
    Washington, United
    Balance Due: $50.10
    States
    Item Quantity Rate Amount
    Global Push Button Manager's Chair, Indigo 1 $48.71 $48.71
    Chairs, Furniture, FUR-CH-4421
    ...

Address formats found:
  US (simple)   : "Aaron Bergman 98103, Seattle,\nWashington, United\nBalance Due: ...\nStates"
  US (city wrap): "Andy Gerbode 33710, Saint\nPetersburg, Florida,\nBalance Due: ...\nUnited States"
  International : "Mark Van Huff Singapore,\nSingapore, Singapore"
                  "Brooke Gillingham Celaya, Guanajuato,\nMexico"
Strategy: space-join all address fragment lines → then split on commas.
Customer name always extracted from filename (100 % reliable).
"""
import re
import os
import warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd
import pdfplumber
from .config import RAW_PARQUET, USE_AI_EXTRACTION, HF_API_TOKEN, AI_EXTRACTION_WORKERS


_ROWID_PAT   = re.compile(r"#\s*(\d+)")
_DATE_PAT    = re.compile(r"Date:\s*(\w{3}\s+\d{1,2}\s+\d{4})")
_MODE_PAT    = re.compile(r"Ship Mode:\s*(First Class|Second Class|Standard Class|Same Day)")
_BAL_PAT     = re.compile(r"Balance Due:\s*\$?([\d,]+\.\d{2})")
_SUBTOT_PAT  = re.compile(r"Subtotal:\s*\$?([\d,]+\.\d{2})")
_DISC_PAT    = re.compile(r"Discount\s*\(([\d.]+)%\):\s*\$?([\d,]+\.\d{2})")
_SHIP_PAT    = re.compile(r"Shipping:\s*\$?([\d,]+\.\d{2})")
_TOTAL_PAT   = re.compile(r"(?:^|\n)Total:\s*\$?([\d,]+\.\d{2})")
_ORDERID_PAT = re.compile(r"Order ID\s*:\s*(.+)")
_POSTAL_PAT  = re.compile(r"\b(\d{5})\b")
# Item line: "Product Name qty $rate $amount" (qty is a standalone integer)
_ITEM_PAT    = re.compile(r"^(.+?)\s+(\d+)\s+\$([\d,]+\.\d{2})\s+\$([\d,]+\.\d{2})\s*$")
# Category line: "Sub-Cat, Cat, PROD-ID"
_CAT_PAT     = re.compile(r"^([^,]+),\s*([^,]+),\s*([A-Z]{2,4}-[A-Z]{2}-\S+)\s*$")

_STOP_KEYWORDS = ("Item Quantity", "Subtotal:", "Notes:", "Order ID", "Thanks for your")


def _parse_num(s: str) -> float:
    return float(s.replace(",", ""))


def _extract_address(lines: list[str], customer_name: str) -> tuple:
    """Return (postal_code, city, state, country) by space-joining address fragments."""
    if not customer_name:
        return None, None, None, None

    parts = customer_name.split()
    first_name = parts[0] if parts else None
    last_name = parts[-1] if len(parts) > 1 else None

    start_idx = None
    for i, ln in enumerate(lines):
        ln_clean = ln.strip()
        if ln_clean.startswith(customer_name):
            start_idx = i
            break

    if start_idx is None:
        for i, ln in enumerate(lines):
            ln_clean = ln.strip()
            if first_name in ln_clean and i + 1 < len(lines):
                next_clean = lines[i + 1].strip()
                if last_name in next_clean:
                    start_idx = i
                    break

    if start_idx is None:
        return None, None, None, None

    first_line_text = lines[start_idx].strip()
    postal_in_first = _POSTAL_PAT.search(first_line_text)

    has_split_names = False
    if start_idx + 1 < len(lines) and last_name and last_name in lines[start_idx + 1].strip():
        has_split_names = True

    postal = None
    if postal_in_first:
        postal = postal_in_first.group(1)
        after_postal = first_line_text[postal_in_first.end():].strip().lstrip(",").strip()
        fragments = [after_postal] if after_postal else []
    else:
        fragments = []

    for ln in lines[start_idx + 1:]:
        stripped = ln.strip()
        if any(kw in stripped for kw in _STOP_KEYWORDS):
            break
        if "Balance Due:" in stripped:
            continue
        if has_split_names and last_name and last_name in stripped:
            break
        if stripped:
            fragments.append(stripped)

    addr = " ".join(fragments).strip().rstrip(",")

    # If postal was found in first line, use after_postal for city/state
    if postal and postal_in_first:
        after = first_line_text[postal_in_first.end():].strip().lstrip(",").strip()
        after = re.sub(r",?\s*United States\s*$", "", after).strip()
        after = re.sub(r",?\s*United\s*$", "", after).strip()
        after = re.sub(r",?\s*States\s*$", "", after).strip()
        parts = [p.strip().rstrip(",").strip() for p in after.split(",") if p.strip().rstrip(",").strip()]
        city    = parts[0] if parts else None
        state   = parts[1] if len(parts) > 1 else None
        country = "United States"
        return postal, city, state, country

    # Otherwise search in addr
    if postal is None:
        m_postal = _POSTAL_PAT.search(addr)
        if m_postal:
            postal = m_postal.group(1)
            m_match = m_postal
        else:
            m_match = None
    else:
        m_match = _POSTAL_PAT.search(addr)

    if postal and m_match:
        after = addr[m_match.end():].strip().lstrip(",").strip()
        after = re.sub(r",?\s*United States\s*$", "", after).strip()
        after = re.sub(r",?\s*United\s*$", "", after).strip()
        after = re.sub(r",?\s*States\s*$", "", after).strip()
        parts = [p.strip().rstrip(",").strip() for p in after.split(",") if p.strip().rstrip(",").strip()]
        city    = parts[0] if parts else None
        state   = parts[1] if len(parts) > 1 else None
        country = "United States"
        return postal, city, state, country
    else:
        # International: split by commas, last part = country
        parts = [p.strip().rstrip(",").strip() for p in addr.split(",") if p.strip()]
        country = parts[-1] if parts else None
        city    = parts[0]  if parts else None
        state   = parts[1]  if len(parts) > 2 else None
        return None, city, state, country


def _extract_one_regex(path: Path) -> dict:
    """Regex-based extraction (original logic). Always returns a dict."""
    rec: dict = {"source_file": path.name, "error": None}

    stem = path.stem
    parts = stem.split("_", 2)
    filename_customer = parts[1] if len(parts) >= 2 else None

    try:
        with pdfplumber.open(path) as pdf:
            text = pdf.pages[0].extract_text() or ""
    except Exception as e:
        rec["error"] = str(e)
        return rec

    lines = text.split("\n")

    m = _ROWID_PAT.search(text)
    rec["row_id"] = int(m.group(1)) if m else None

    m = _DATE_PAT.search(text)
    if m:
        from datetime import datetime
        rec["order_date"] = datetime.strptime(m.group(1).strip(), "%b %d %Y").date().isoformat()
    else:
        rec["order_date"] = None

    m = _MODE_PAT.search(text)
    rec["ship_mode"] = m.group(1) if m else None

    m = _BAL_PAT.search(text)
    rec["balance_due"] = _parse_num(m.group(1)) if m else None

    m = _SUBTOT_PAT.search(text)
    rec["subtotal"] = _parse_num(m.group(1)) if m else None

    m = _DISC_PAT.search(text)
    if m:
        rec["discount_pct"]    = float(m.group(1))
        rec["discount_amount"] = _parse_num(m.group(2))
    else:
        rec["discount_pct"]    = 0.0
        rec["discount_amount"] = 0.0

    m = _SHIP_PAT.search(text)
    rec["shipping_fee"] = _parse_num(m.group(1)) if m else None

    m = _TOTAL_PAT.search(text)
    rec["total"] = _parse_num(m.group(1)) if m else None

    m = _ORDERID_PAT.search(text)
    rec["order_id"] = m.group(1).strip() if m else None

    rec["customer_name"] = filename_customer
    postal, city, state, country = _extract_address(lines, filename_customer or "")
    rec["postal_code"] = postal
    rec["city"]        = city
    rec["state"]       = state
    rec["country"]     = country

    rec.update(product_name=None, sub_category=None, category=None,
               product_id=None, quantity=None, unit_cost=None)
    try:
        header_idx = next(
            i for i, ln in enumerate(lines) if "Item" in ln and "Quantity" in ln and "Rate" in ln
        )
        for i in range(header_idx + 1, min(header_idx + 6, len(lines))):
            m = _ITEM_PAT.match(lines[i].strip())
            if m:
                rec["product_name"] = m.group(1).strip()
                rec["quantity"]     = int(m.group(2))
                rec["unit_cost"]    = _parse_num(m.group(3))
                for j in range(i + 1, min(i + 4, len(lines))):
                    mc = _CAT_PAT.match(lines[j].strip())
                    if mc:
                        rec["sub_category"] = mc.group(1).strip()
                        rec["category"]     = mc.group(2).strip()
                        rec["product_id"]   = mc.group(3).strip()
                        break
                break
    except StopIteration:
        pass

    return rec


def extract_one(path: Path) -> dict:
    """Extract invoice data. Tries AI first, falls back to regex."""
    stem = path.stem
    parts = stem.split("_", 2)
    filename_customer = parts[1] if len(parts) >= 2 else None

    if USE_AI_EXTRACTION and HF_API_TOKEN:
        try:
            with pdfplumber.open(path) as pdf:
                text = pdf.pages[0].extract_text() or ""
        except Exception as e:
            rec = {"source_file": path.name, "error": str(e), "_extracted_by": "regex"}
            return rec

        from .extract_ai import extract_one_ai
        rec = extract_one_ai(text, path.name, filename_customer or "")
        if rec is not None:
            rec["_extracted_by"] = "ai"
            return rec
        warnings.warn(f"[extract] AI failed for {path.name}, falling back to regex")

    rec = _extract_one_regex(path)
    rec["_extracted_by"] = "regex"
    return rec


def _warmup_ollama() -> None:
    """Load model into memory before spawning threads (cold start can take 30-60s)."""
    try:
        from .extract_ai import _ollama_available, _call_ollama
        if not _ollama_available():
            return
        print("[extract] Warming up Ollama model (first load)...")
        _call_ollama("Say OK")
        print("[extract] Ollama ready.")
    except Exception as e:
        warnings.warn(f"[extract] Ollama warmup failed: {e}")


def run_extraction(paths: list[Path], workers: int | None = None) -> pd.DataFrame:
    workers = workers or min(AI_EXTRACTION_WORKERS, os.cpu_count() or 4)
    results, errors, ai_count, regex_count = [], 0, 0, 0

    if USE_AI_EXTRACTION:
        _warmup_ollama()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(extract_one, p): p for p in paths}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting"):
            rec = fut.result()
            if rec.get("error"):
                errors += 1
                print(f"  WARN {rec['source_file']}: {rec['error']}")
            if rec.get("_extracted_by") == "ai":
                ai_count += 1
            else:
                regex_count += 1
            results.append(rec)

    df = pd.DataFrame(results)
    RAW_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_PARQUET, index=False)
    print(
        f"[extract] {len(df)} rows — AI: {ai_count}, regex: {regex_count}, errors: {errors}"
        f" -> {RAW_PARQUET.name}"
    )
    return df
