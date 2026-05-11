import math
import pandas as pd
from .config import FINAL_PARQUET, SUPABASE_URL, SUPABASE_SERVICE_KEY

BATCH_SIZE = 500
TABLE = "invoices"


def _to_records(df: pd.DataFrame) -> list[dict]:
    df = df.copy()
    # Convert pandas NA / NaT to None for JSON serialization
    df = df.where(pd.notna(df), other=None)
    # Convert date to ISO string
    if "order_date" in df.columns:
        df["order_date"] = df["order_date"].astype(str).replace("NaT", None)
    # Drop internal columns
    drop = [c for c in ["valid", "error"] if c in df.columns]
    df = df.drop(columns=drop)
    # Cast Int64 -> native int
    for col in df.select_dtypes(include="Int64").columns:
        df[col] = df[col].astype(object).where(df[col].notna(), None)
    records = df.to_dict(orient="records")
    # Replace any remaining float NaN (not caught by pandas where) with None
    return [
        {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in rec.items()}
        for rec in records
    ]


def run_load(df: pd.DataFrame | None = None) -> None:
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        raise EnvironmentError("Set SUPABASE_URL and SUPABASE_SERVICE_KEY in .env before loading.")

    if df is None:
        df = pd.read_parquet(FINAL_PARQUET)

    from supabase import create_client
    client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)

    print(f"[load] Truncating table '{TABLE}'...")
    client.table(TABLE).delete().neq("row_id", -999999).execute()

    records = _to_records(df)
    batches = math.ceil(len(records) / BATCH_SIZE)
    print(f"[load] Inserting {len(records)} rows in {batches} batches of {BATCH_SIZE}...")

    total_inserted = 0
    for i in range(batches):
        batch = records[i * BATCH_SIZE: (i + 1) * BATCH_SIZE]
        resp = client.table(TABLE).insert(batch).execute()
        total_inserted += len(batch)
        print(f"  Batch {i+1}/{batches} — {total_inserted}/{len(records)} rows", end="\r")

    print(f"\n[load] Done. {total_inserted} rows inserted into '{TABLE}'.")
