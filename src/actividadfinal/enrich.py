import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from .config import CLEAN_PARQUET, N_PRODUCT_THEMES, HF_EMBEDDING_MODEL


def _label_cluster(cluster_products: list[str], top_n: int = 3) -> str:
    if not cluster_products:
        return "Other"
    vec = TfidfVectorizer(stop_words="english", max_features=50)
    try:
        tfidf = vec.fit_transform(cluster_products)
        scores = np.asarray(tfidf.sum(axis=0)).flatten()
        terms = vec.get_feature_names_out()
        top_terms = terms[np.argsort(scores)[::-1][:top_n]]
        return " / ".join(t.title() for t in top_terms)
    except Exception:
        return cluster_products[0][:30]


def run_enrich(df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df = pd.read_parquet(CLEAN_PARQUET)

    from sentence_transformers import SentenceTransformer
    print(f"[enrich] Loading HuggingFace model: {HF_EMBEDDING_MODEL}")
    model = SentenceTransformer(HF_EMBEDDING_MODEL)

    unique_products = df["product_name"].dropna().unique().tolist()
    print(f"[enrich] Encoding {len(unique_products)} unique product names...")
    embeddings = model.encode(unique_products, batch_size=64, show_progress_bar=True)

    km = KMeans(n_clusters=N_PRODUCT_THEMES, random_state=42, n_init=10)
    labels = km.fit_predict(embeddings)

    product_to_cluster = dict(zip(unique_products, labels))
    cluster_to_products: dict[int, list[str]] = {}
    for prod, cid in product_to_cluster.items():
        cluster_to_products.setdefault(cid, []).append(prod)

    cluster_to_label = {cid: _label_cluster(prods) for cid, prods in cluster_to_products.items()}
    print("[enrich] Product theme clusters:")
    for cid, label in sorted(cluster_to_label.items()):
        print(f"  [{cid}] {label} — {len(cluster_to_products[cid])} products")

    df["product_theme"] = df["product_name"].map(lambda x: cluster_to_label.get(product_to_cluster.get(x, -1), "Other"))
    print(f"[enrich] Done. Theme distribution:\n{df['product_theme'].value_counts().to_string()}")
    return df
