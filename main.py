import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="actividadfinal",
        description="Pipeline ETL + ML para analítica de facturas PDF",
    )
    parser.add_argument("--sample",       action="store_true", help="Seleccionar 600 PDFs aleatoriamente")
    parser.add_argument("--extract",      action="store_true", help="Extraer datos de los PDFs")
    parser.add_argument("--transform",    action="store_true", help="Limpiar y validar datos")
    parser.add_argument("--enrich",       action="store_true", help="Asignar product themes (HuggingFace)")
    parser.add_argument("--segment",      action="store_true", help="Segmentar clientes K-Means RFM")
    parser.add_argument("--load",         action="store_true", help="Cargar datos a Supabase")
    parser.add_argument("--geocode",      action="store_true", help="Geocodificar postcodes via Nominatim")
    parser.add_argument("--all",          action="store_true", help="Ejecutar pipeline completo")
    parser.add_argument("--smoke",        action="store_true", help="Smoke test: extraer 5 PDFs")
    parser.add_argument("--force-sample", action="store_true", help="Regenerar sample aunque ya exista")
    parser.add_argument("--no-ai",        action="store_true", help="Deshabilitar extracción IA (solo regex)")

    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        sys.exit(0)

    if args.no_ai:
        import os
        os.environ["USE_AI_EXTRACTION"] = "0"

    from src.actividadfinal.config import DATA_DIR
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        from src.actividadfinal.sampling import get_sample
        from src.actividadfinal.extract import extract_one, _warmup_ollama
        import json
        if not args.no_ai:
            _warmup_ollama()
        paths = get_sample()[:5]
        print("\n=== SMOKE TEST: 5 PDFs ===")
        for p in paths:
            rec = extract_one(p)
            extracted_by = rec.pop("_extracted_by", "regex")
            print(f"[{extracted_by.upper()}] {p.name}")
            print(json.dumps({k: str(v) for k, v in (rec or {}).items()}, indent=2, ensure_ascii=False))
            print("---")
        return

    run_sample    = args.all or args.sample
    run_extract   = args.all or args.extract
    run_transform = args.all or args.transform
    run_enrich    = args.all or args.enrich
    run_segment   = args.all or args.segment
    run_load      = args.all or args.load
    run_geocode   = args.geocode

    df = None

    if run_sample:
        from src.actividadfinal.sampling import get_sample
        get_sample(force=args.force_sample)

    if run_extract:
        from src.actividadfinal.sampling import get_sample
        from src.actividadfinal.extract import run_extraction
        paths = get_sample()
        df = run_extraction(paths)

    if run_transform:
        from src.actividadfinal.transform import run_transform as _transform
        df = _transform(df)

    if run_enrich:
        from src.actividadfinal.enrich import run_enrich
        from src.actividadfinal.config import CLEAN_PARQUET
        import pandas as pd
        if df is None:
            df = pd.read_parquet(CLEAN_PARQUET)
        df = run_enrich(df)

    if run_segment:
        from src.actividadfinal.segment import run_segment
        from src.actividadfinal.config import CLEAN_PARQUET, FINAL_PARQUET
        import pandas as pd
        if df is None:
            df = pd.read_parquet(CLEAN_PARQUET)
        df = run_segment(df)
        df.to_parquet(FINAL_PARQUET, index=False)
        print(f"[main] Final dataset saved -> {FINAL_PARQUET.name} ({len(df)} rows)")
        print("\n=== PREVIEW (5 rows) ===")
        cols = ["row_id", "order_date", "customer_name", "product_name", "category",
                "total", "customer_segment", "product_theme"]
        print(df[[c for c in cols if c in df.columns]].head().to_string())

    if run_load:
        from src.actividadfinal.load import run_load
        from src.actividadfinal.config import FINAL_PARQUET
        import pandas as pd
        if df is None:
            df = pd.read_parquet(FINAL_PARQUET)
        run_load(df)

    if run_geocode:
        from src.actividadfinal.geocode import run_geocode
        from src.actividadfinal.config import FINAL_PARQUET
        import pandas as pd
        if df is None:
            df = pd.read_parquet(FINAL_PARQUET)
        df = run_geocode(df)
        df.to_parquet(FINAL_PARQUET, index=False)
        print(f"[main] Dataset con postcodes actualizado -> {FINAL_PARQUET.name}")


if __name__ == "__main__":
    main()
