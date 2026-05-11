import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from .config import N_CUSTOMER_SEGMENTS


_SEGMENT_LABELS = {
    "high_rfm":   "High Value",
    "mid_freq":   "Loyal",
    "low_rec":    "At Risk",
    "new":        "New",
}


def _assign_label(row: pd.Series, centroids: np.ndarray, scaled: np.ndarray) -> str:
    # Heuristic: label by RFM percentile position of each centroid
    return "segment"


def run_segment(df: pd.DataFrame) -> pd.DataFrame:
    ref_date = df["order_date"].max()

    rfm = (
        df.groupby("customer_name")
        .agg(
            recency=("order_date", lambda x: (ref_date - x.max()).days),
            frequency=("row_id", "count"),
            monetary=("total", "sum"),
        )
        .reset_index()
    )

    scaler = StandardScaler()
    X = scaler.fit_transform(rfm[["recency", "frequency", "monetary"]])

    km = KMeans(n_clusters=N_CUSTOMER_SEGMENTS, random_state=42, n_init=10)
    rfm["cluster"] = km.fit_predict(X)

    # Label clusters: lowest recency + highest freq + highest monetary = High Value
    centers = pd.DataFrame(
        scaler.inverse_transform(km.cluster_centers_),
        columns=["recency", "frequency", "monetary"],
    )
    centers["cluster"] = range(N_CUSTOMER_SEGMENTS)

    ranked = centers.assign(
        score=lambda r: -r["recency"] + r["frequency"] * 10 + r["monetary"] / 100
    ).sort_values("score", ascending=False)

    rank_labels = ["High Value", "Loyal", "At Risk", "New"]
    label_map = {int(row["cluster"]): rank_labels[i] for i, (_, row) in enumerate(ranked.iterrows())}

    rfm["customer_segment"] = rfm["cluster"].map(label_map)

    print("[segment] Customer segment distribution:")
    print(rfm["customer_segment"].value_counts().to_string())
    print("\n[segment] RFM means per segment:")
    print(rfm.groupby("customer_segment")[["recency", "frequency", "monetary"]].mean().round(1).to_string())

    df = df.merge(rfm[["customer_name", "customer_segment"]], on="customer_name", how="left")
    return df
