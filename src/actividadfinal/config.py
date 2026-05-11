import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
FACTURAS_DIR = ROOT / "Facturas para proyectode analítica"
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"

SAMPLE_SIZE = int(os.getenv("SAMPLE_SIZE", "600"))
SAMPLE_SEED = int(os.getenv("SAMPLE_SEED", "42"))

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")

RAW_PARQUET = DATA_DIR / "raw_extracted.parquet"
CLEAN_PARQUET = DATA_DIR / "cleaned.parquet"
FINAL_PARQUET = DATA_DIR / "final.parquet"
SAMPLE_LIST = DATA_DIR / "sample_seed.txt"

N_PRODUCT_THEMES = 10
N_CUSTOMER_SEGMENTS = 4
HF_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
