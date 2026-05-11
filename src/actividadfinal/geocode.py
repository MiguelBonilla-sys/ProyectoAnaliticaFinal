import time
import pandas as pd
import requests
from pathlib import Path
from .config import FINAL_PARQUET


NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"


def _geocode(city: str, state: str, country: str, retries: int = 3) -> str | None:
    params = {
        "q": f"{city}, {state}, {country}",
        "format": "json",
        "addressdetails": 1,
        "limit": 1,
    }
    headers = {"User-Agent": "AnaliticaProject/1.0"}
    for attempt in range(retries):
        try:
            resp = requests.get(NOMINATIM_URL, params=params, headers=headers, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                if data:
                    return data[0].get("address", {}).get("postcode")
        except Exception:
            pass
        time.sleep(1)
    return None


def run_geocode(df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df = pd.read_parquet(FINAL_PARQUET)

    missing = df[df["postal_code"].isna()]
    if missing.empty:
        print("[geocode] No hay registros sin postcode")
        return df

    unique_locations = missing[["city", "state", "country"]].drop_duplicates()
    print(f"[geocode] {len(unique_locations)} ubicaciones únicas a geocodificar...")

    cache = {}
    for idx, (_, row) in enumerate(unique_locations.iterrows()):
        key = (row["city"], row["state"], row["country"])
        if key in cache:
            continue
        postcode = _geocode(row["city"], row["state"], row["country"])
        cache[key] = postcode
        print(f"  [{idx+1}/{len(unique_locations)}] {row['city']}, {row['state']}, {row['country']} -> {postcode or 'N/A'}")
        time.sleep(1.1)

    df["postal_code"] = df.apply(
        lambda r: cache.get((r["city"], r["state"], r["country"]), r["postal_code"])
        if pd.isna(r["postal_code"]) else r["postal_code"],
        axis=1
    )

    filled = df["postal_code"].notna().sum()
    print(f"[geocode] Listo. {filled}/{len(df)} registros con postcode ({filled/len(df)*100:.1f}%)")
    return df


if __name__ == "__main__":
    df = run_geocode()
    df.to_parquet(FINAL_PARQUET, index=False)
    print(f"[geocode] Guardado en {FINAL_PARQUET.name}")