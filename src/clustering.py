"""
clustering.py
-------------
K-means pre-clustering phase of the ISPF framework.

Implements:
  - Silhouette score sweep (K = 2..10) to find optimal K
  - Cluster assignment
  - Visualisation of silhouette scores (reproduces Fig. 1 of the paper)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def find_optimal_k(
    X: np.ndarray,
    k_range: range = range(2, 11),
    random_state: int = 42,
    save_path: str = None,
    min_cluster_size: int = 5,
) -> tuple[int, dict]:
    """
    Sweep K from k_range and compute silhouette scores.

    Clusters with fewer than `min_cluster_size` members are considered
    degenerate; those K values are skipped.

    Parameters
    ----------
    X : np.ndarray
        Standardised feature matrix (n_samples, n_features).
    k_range : range
        Range of K values to evaluate.
    random_state : int
        Random seed for reproducibility.
    save_path : str or None
        If provided, save the silhouette plot to this path.
    min_cluster_size : int
        Minimum acceptable cluster size. K values producing smaller
        clusters are excluded from consideration.

    Returns
    -------
    best_k : int
        K with the highest silhouette score among valid configurations.
    scores : dict
        Mapping {k: silhouette_score} for all evaluated K values.
    """
    scores = {}
    valid_scores = {}

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)

        sizes = [int((labels == c).sum()) for c in range(k)]
        if min(sizes) < min_cluster_size:
            print(f"  K={k:2d} | skipped (smallest cluster = {min(sizes)} < {min_cluster_size})")
            continue

        score = round(silhouette_score(X, labels), 4)
        scores[k] = score
        valid_scores[k] = score
        print(f"  K={k:2d} | silhouette = {score:.4f}  cluster sizes = {sizes}")

    if not valid_scores:
        # Fallback: use K=2 regardless
        print("[clustering] WARNING: no valid K found; defaulting to K=2.")
        km = KMeans(n_clusters=2, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        scores[2] = round(silhouette_score(X, labels), 4)
        valid_scores[2] = scores[2]

    best_k = max(valid_scores, key=valid_scores.get)
    print(f"\n[clustering] Optimal K = {best_k} (silhouette = {valid_scores[best_k]:.4f})")

    _plot_silhouette(scores, save_path)
    return best_k, scores


def _plot_silhouette(scores: dict, save_path: str = None):
    """Plot silhouette scores vs. number of clusters (replicates paper Fig. 1)."""
    ks = list(scores.keys())
    vals = list(scores.values())

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, vals, marker="o", color="#2c7bb6", linewidth=2, markersize=8)

    for k, v in zip(ks, vals):
        ax.annotate(
            f"{v:.2f}",
            xy=(k, v),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    ax.set_xlabel("Cluster Count", fontsize=12)
    ax.set_ylabel("Silhouette Score", fontsize=12)
    ax.set_title("Silhouette Scores for K-Means Clustering\nwith Varying Numbers of Clusters", fontsize=13)
    ax.set_xticks(ks)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[clustering] Silhouette plot saved → {save_path}")
    plt.show()
    plt.close()


def assign_clusters(
    X: np.ndarray,
    k: int,
    random_state: int = 42,
) -> tuple[np.ndarray, KMeans]:
    """
    Fit K-means with the given K and return cluster labels.

    Parameters
    ----------
    X : np.ndarray
        Standardised feature matrix.
    k : int
        Number of clusters.
    random_state : int

    Returns
    -------
    labels : np.ndarray  shape (n_samples,)
    kmeans : fitted KMeans object
    """
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)
    for c in range(k):
        print(f"  Cluster {c}: {(labels == c).sum()} patients")
    return labels, km


def add_cluster_feature(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    Append cluster label as an additional categorical feature (Strategy 1).

    Parameters
    ----------
    X : np.ndarray  (n_samples, n_features)
    labels : np.ndarray  (n_samples,)

    Returns
    -------
    np.ndarray  (n_samples, n_features + 1)
    """
    return np.hstack([X, labels.reshape(-1, 1)])
