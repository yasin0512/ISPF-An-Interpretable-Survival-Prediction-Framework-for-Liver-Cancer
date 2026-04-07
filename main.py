"""
main.py
-------
Entry point for the ISPF (Interpretable Survival Prediction Framework) pipeline.

Usage
-----
    python main.py --data <path_to_excel_or_csv> [--output_dir outputs]

Pipeline steps
--------------
  1. Load & preprocess data
  2. K-means pre-clustering  (silhouette sweep K=2..10)
  3. Integrate cluster labels as additional feature
  4. Train & evaluate models with 5-fold cross-validation
  5. Train on full dataset and generate visualisations

Reference
---------
  Lin, T.-J., Huang, T.-C., Jhang, S.-J., Chang, H.-C., & Chang, C.-Y.
  "ISPF: An Interpretable Survival Prediction Framework for Liver Cancer."
  CICET 2025.
"""

import argparse
import os
import sys

# Ensure src/ is on the path when running from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import load_data, preprocess
from clustering import find_optimal_k, assign_clusters, add_cluster_feature
from models import get_models, cross_val_evaluate, train_all, get_predictions
from evaluation import (
    print_results_table,
    plot_model_comparison,
    plot_predicted_vs_actual,
    plot_residuals,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="ISPF — Interpretable Survival Prediction Framework for Liver Cancer"
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to the clinical dataset (.xlsx or .csv).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory to save output plots. Default: outputs/",
    )
    parser.add_argument(
        "--k_min", type=int, default=2, help="Minimum K for silhouette sweep."
    )
    parser.add_argument(
        "--k_max", type=int, default=10, help="Maximum K for silhouette sweep."
    )
    parser.add_argument(
        "--cv_folds", type=int, default=5, help="Number of cross-validation folds."
    )
    parser.add_argument(
        "--no_cluster_feature",
        action="store_true",
        help="If set, do NOT append cluster label as a feature (train without cluster info).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 1: Load & Preprocess
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 1 — Data Loading & Preprocessing")
    print("=" * 60)
    raw_df = load_data(args.data)
    X, y, scaler, feature_names = preprocess(raw_df, scale=True)
    print(f"X shape: {X.shape}  |  y shape: {y.shape}")
    print(f"Survival months — mean: {y.mean():.1f}, std: {y.std():.1f}, "
          f"min: {y.min():.1f}, max: {y.max():.1f}")

    # ------------------------------------------------------------------
    # Step 2: Pre-Clustering
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 2 — K-Means Pre-Clustering")
    print("=" * 60)
    silhouette_path = os.path.join(args.output_dir, "silhouette_scores.png")
    best_k, scores = find_optimal_k(
        X,
        k_range=range(args.k_min, args.k_max + 1),
        save_path=silhouette_path,
    )
    cluster_labels, kmeans = assign_clusters(X, k=best_k)

    # ------------------------------------------------------------------
    # Step 3: Feature Integration (Strategy 1 — append cluster label)
    # ------------------------------------------------------------------
    if not args.no_cluster_feature:
        print("\n[main] Appending cluster label as additional feature.")
        X_with_cluster = add_cluster_feature(X, cluster_labels)
        extended_feature_names = feature_names + ["cluster_label"]
    else:
        X_with_cluster = X
        extended_feature_names = feature_names

    print(f"[main] Feature matrix shape after integration: {X_with_cluster.shape}")

    # ------------------------------------------------------------------
    # Step 4: Cross-Validated Evaluation
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"STEP 3 — Model Training & Evaluation ({args.cv_folds}-fold CV)")
    print("=" * 60)
    models = get_models()
    cv_results = cross_val_evaluate(X_with_cluster, y, models, n_splits=args.cv_folds)
    print_results_table(cv_results)

    comparison_path = os.path.join(args.output_dir, "model_comparison.png")
    plot_model_comparison(cv_results, save_path=comparison_path)

    # ------------------------------------------------------------------
    # Step 5: Train on full dataset & Visualise
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 4 — Full-Dataset Training & Visualisation")
    print("=" * 60)
    fitted = train_all(X_with_cluster, y, models)
    predictions = get_predictions(fitted, X_with_cluster)

    pva_path = os.path.join(args.output_dir, "predicted_vs_actual.png")
    plot_predicted_vs_actual(y, predictions, save_path=pva_path)

    residual_path = os.path.join(args.output_dir, "residuals.png")
    plot_residuals(y, predictions, save_path=residual_path)

    print("\n[main] Pipeline complete.")
    print(f"[main] All outputs saved to: {os.path.abspath(args.output_dir)}/")


if __name__ == "__main__":
    main()
