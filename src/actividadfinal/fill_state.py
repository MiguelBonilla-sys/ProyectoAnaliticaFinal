import time
import pandas as pd
import requests
from supabase import create_client
import os
from dotenv import load_dotenv

load_dotenv()

client = create_client(os.getenv('SUPABASE_URL'), os.getenv('SUPABASE_SERVICE_KEY'))


def get_state_nominatim(city: str, country: str) -> str | None:
    """Get state from city + country using Nominatim"""
    if not city:
        return None

    try:
        query = f"{city}, {country}"
        url = "https://nominatim.openstreetmap.org/search"
        params = {
            "q": query,
            "format": "json",
            "addressdetails": 1,
            "limit": 1
        }
        headers = {"User-Agent": "AnaliticaProject/1.0"}
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            if data:
                return data[0].get("address", {}).get("state")
    except Exception:
        pass

    return None


def get_state_geocoded(city: str, country: str) -> str | None:
    """Get state from city + country using Geocoded.me"""
    if not city:
        return None

    country_map = {
        'United States': 'US',
        'United Kingdom': 'GB',
        'Canada': 'CA',
        'Germany': 'DE',
        'France': 'FR',
        'Italy': 'IT',
        'Spain': 'ES',
        'Australia': 'AU',
    }

    country_code = country_map.get(country)
    if not country_code:
        return None

    try:
        url = f"https://api.geocoded.me/v1/country/{country_code}/city/{city}"
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            if data and isinstance(data, list) and len(data) > 0:
                return data[0].get('state')
    except Exception:
        pass

    return None


def run_fill_state():
    """Get records without state and try to fill them"""
    print("[fill_state] Obteniendo registros sin state...")

    todos = client.table('invoices').select('row_id,city,state,country').execute()
    df = pd.DataFrame(todos.data)

    sin_state = df[df['state'].isna()]
    print(f"[fill_state] {len(sin_state)} registros sin state")

    if sin_state.empty:
        print("[fill_state] No hay registros sin state")
        return

    # Get unique city/country combinations
    unique_locations = sin_state[['city', 'country']].drop_duplicates()
    print(f"[fill_state] {len(unique_locations)} ubicaciones únicas a buscar...")

    cache = {}

    for idx, (_, row) in enumerate(unique_locations.iterrows()):
        city = row['city']
        country = row['country']

        if not city:
            continue

        key = (city, country)
        if key in cache:
            continue

        state = None

        # Try Nominatim first
        state = get_state_nominatim(city, country)

        # Try Geocoded if Nominatim failed
        if not state:
            state = get_state_geocoded(city, country)

        cache[key] = state

        if idx % 10 == 0:
            print(f"  Progress: {idx+1}/{len(unique_locations)}")

        # Rate limiting
        time.sleep(1.1)

    # Update records
    print(f"[fill_state] Actualizando {len(sin_state)} registros...")

    updated = 0
    for _, row in sin_state.iterrows():
        state = cache.get((row['city'], row['country']))
        if state:
            client.table('invoices').update({'state': state}).eq('row_id', row['row_id']).execute()
            updated += 1

    print(f"[fill_state] Actualizados: {updated}/{len(sin_state)}")

    # Final count
    con_state = client.table('invoices').select('*').neq('state', '').execute()
    print(f"[fill_state] Total con state: {len(con_state.data)}")


if __name__ == "__main__":
    run_fill_state()