import pandas as pd
from .config import RAW_PARQUET, CLEAN_PARQUET

NUMERIC_COLS = ["unit_cost", "subtotal", "discount_amount", "shipping_fee", "total", "balance_due"]
INT_COLS = ["row_id", "quantity"]


def run_transform(df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df = pd.read_parquet(RAW_PARQUET)

    # Drop rows with extraction error or missing row_id
    before = len(df)
    df = df[df["error"].isna() & df["row_id"].notna()].copy()
    print(f"[transform] Dropped {before - len(df)} failed rows. Remaining: {len(df)}")

    # Types
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in INT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    # Clean string fields
    str_cols = ["ship_mode", "customer_name", "city", "state", "country",
                "product_name", "sub_category", "category", "product_id", "order_id"]
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().replace("None", pd.NA).replace("nan", pd.NA)

    # Validate: total ≈ subtotal - discount + shipping (tolerance $0.05)
    expected = df["subtotal"] - df["discount_amount"].fillna(0) + df["shipping_fee"].fillna(0)
    df["valid"] = (df["total"] - expected).abs() < 0.05

    invalid = (~df["valid"]).sum()
    pct = invalid / len(df) * 100
    print(f"[transform] Valid: {len(df) - invalid}/{len(df)} ({100-pct:.1f}%). Invalid: {invalid} ({pct:.1f}%)")

    # Drop the error column (no longer needed)
    df = df.drop(columns=["error"], errors="ignore")

    df.to_parquet(CLEAN_PARQUET, index=False)
    print(f"[transform] Saved -> {CLEAN_PARQUET.name}")
    return df
