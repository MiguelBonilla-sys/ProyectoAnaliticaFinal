import random
from pathlib import Path
from .config import FACTURAS_DIR, SAMPLE_SIZE, SAMPLE_SEED, SAMPLE_LIST


def get_sample(force: bool = False) -> list[Path]:
    if SAMPLE_LIST.exists() and not force:
        paths = [Path(p.strip()) for p in SAMPLE_LIST.read_text(encoding="utf-8").splitlines() if p.strip()]
        print(f"[sampling] Loaded {len(paths)} paths from {SAMPLE_LIST.name}")
        return paths

    all_pdfs = sorted(FACTURAS_DIR.glob("*.pdf"))
    if len(all_pdfs) == 0:
        raise FileNotFoundError(f"No PDFs found in {FACTURAS_DIR}")

    random.seed(SAMPLE_SEED)
    chosen = random.sample(all_pdfs, min(SAMPLE_SIZE, len(all_pdfs)))

    SAMPLE_LIST.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_LIST.write_text("\n".join(str(p) for p in chosen), encoding="utf-8")
    print(f"[sampling] Sampled {len(chosen)} PDFs (seed={SAMPLE_SEED}). Saved to {SAMPLE_LIST.name}")
    return chosen
