import time
import pandas as pd
import requests
from supabase import create_client
import os
from dotenv import load_dotenv

load_dotenv()

client = create_client(os.getenv('SUPABASE_URL'), os.getenv('SUPABASE_SERVICE_KEY'))


def get_postal_zippopotam(country: str, state: str, city: str) -> str | None:
    """Get postal code from city/state using Zippopotam.us"""
    if not country or not city:
        return None

    country_map = {
        'United States': 'us',
        'United Kingdom': 'gb',
        'Canada': 'ca',
        'Germany': 'de',
        'France': 'fr',
        'Italy': 'it',
        'Spain': 'es',
        'Australia': 'au',
        'Brazil': 'br',
        'Mexico': 'mx',
        'India': 'in',
        'China': 'cn',
        'Japan': 'jp',
    }

    country_code = country_map.get(country)
    if not country_code:
        return None

    try:
        # Try city -> postal
        url = f"https://api.zippopotam.us/{country_code}/{state}/{city}"
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            if data.get('places'):
                return data['places'][0].get('post code')
    except Exception:
        pass

    return None


def get_postal_nominatim(city: str, state: str, country: str) -> str | None:
    """Get postal code from city/state using Nominatim"""
    if not city:
        return None

    try:
        query = f"{city}, {state}, {country}" if state else f"{city}, {country}"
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
                return data[0].get("address", {}).get("postcode")
    except Exception:
        pass

    return None


def get_postal_geocoded(city: str, country: str) -> str | None:
    """Get postal from city using Geocoded.me"""
    if not city or not country:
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
                return data[0].get('postal')
    except Exception:
        pass

    return None


def run_geocode_free():
    """Get records without postal_code and try to fill them"""
    print("[geocode_free] Obteniendo registros sin postal_code...")

    todos = client.table('invoices').select('row_id,city,state,country,postal_code').execute()
    df = pd.DataFrame(todos.data)

    sin_postal = df[df['postal_code'].isna()]
    print(f"[geocode_free] {len(sin_postal)} registros sin postal_code")

    if sin_postal.empty:
        print("[geocode_free] No hay registros sin postal_code")
        return

    # Get unique city/state/country combinations
    unique_locations = sin_postal[['city', 'state', 'country']].drop_duplicates()
    print(f"[geocode_free] {len(unique_locations)} ubicaciones únicas a buscar...")

    # Cache for results
    cache = {}

    for idx, (_, row) in enumerate(unique_locations.iterrows()):
        city = row['city']
        state = row['state']
        country = row['country']

        if not city:
            continue

        key = (city, state, country)
        if key in cache:
            continue

        postal = None

        # Try Zippopotam first
        if country:
            postal = get_postal_zippopotam(country, state or '', city)
            if postal:
                print(f"  [{idx+1}/{len(unique_locations)}] Zippopotam: {city}, {state}, {country} -> {postal}")

        # Try Nominatim if Zippopotam failed
        if not postal:
            postal = get_postal_nominatim(city, state, country)
            if postal:
                print(f"  [{idx+1}/{len(unique_locations)}] Nominatim: {city}, {state}, {country} -> {postal}")

        # Try Geocoded.me as last resort
        if not postal:
            postal = get_postal_geocoded(city, country)
            if postal:
                print(f"  [{idx+1}/{len(unique_locations)}] Geocoded: {city}, {state}, {country} -> {postal}")

        cache[key] = postal

        # Rate limiting
        time.sleep(1.1)

    # Update records
    print(f"[geocode_free] Actualizando {len(sin_postal)} registros...")

    updated = 0
    for _, row in sin_postal.iterrows():
        postal = cache.get((row['city'], row['state'], row['country']))
        if postal:
            client.table('invoices').update({'postal_code': postal}).eq('row_id', row['row_id']).execute()
            updated += 1

    print(f"[geocode_free] Actualizados: {updated}/{len(sin_postal)}")

    # Final count
    total = client.table('invoices').select('*', count='exact').execute()
    con_postal = client.table('invoices').select('*').neq('postal_code', '').execute()
    print(f"[geocode_free] Total en DB: {total.count}, con postal: {len(con_postal.data)}")


if __name__ == "__main__":
    run_geocode_free()