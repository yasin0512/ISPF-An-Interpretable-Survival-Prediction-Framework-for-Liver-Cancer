"""
evaluation.py
-------------
Evaluation metrics and visualisations for the ISPF framework.

Plots produced:
  1. Model comparison bar chart (MSE and R²)
  2. Predicted vs. Actual survival time scatter plots (one per model)
  3. Residual distribution plots
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_squared_error, r2_score


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    return {"MSE": round(mse, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}


def print_results_table(cv_results: dict):
    """Pretty-print cross-validation results."""
    print("\n" + "=" * 72)
    print(f"{'Model':<28} {'MSE (mean±std)':>22} {'R² (mean±std)':>20}")
    print("-" * 72)
    for name, m in cv_results.items():
        print(
            f"{name:<28} "
            f"{m['mse_mean']:8.2f} ± {m['mse_std']:5.2f}     "
            f"{m['r2_mean']:6.4f} ± {m['r2_std']:.4f}"
        )
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# Plot 1: Model comparison bar chart
# ---------------------------------------------------------------------------

def plot_model_comparison(cv_results: dict, save_path: str = None):
    """
    Side-by-side bar chart comparing MSE and R² across all models.
    """
    names    = list(cv_results.keys())
    mse_vals = [cv_results[n]["mse_mean"] for n in names]
    mse_errs = [cv_results[n]["mse_std"]  for n in names]
    r2_vals  = [cv_results[n]["r2_mean"]  for n in names]
    r2_errs  = [cv_results[n]["r2_std"]   for n in names]

    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # MSE
    ax = axes[0]
    bars = ax.bar(x, mse_vals, yerr=mse_errs, capsize=5,
                  color="#4575b4", alpha=0.85, width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Mean Squared Error (months²)", fontsize=11)
    ax.set_title("Model Comparison — MSE (5-fold CV)", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, mse_vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(mse_vals) * 0.01,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    # R²
    ax = axes[1]
    bars = ax.bar(x, r2_vals, yerr=r2_errs, capsize=5,
                  color="#d73027", alpha=0.85, width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("R² Score", fontsize=11)
    ax.set_title("Model Comparison — R² (5-fold CV)", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, r2_vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[evaluation] Model comparison plot saved → {save_path}")
    plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Plot 2: Predicted vs. Actual (one subplot per model)
# ---------------------------------------------------------------------------

def plot_predicted_vs_actual(
    y_true: np.ndarray,
    predictions: dict,
    save_path: str = None,
):
    """
    Scatter plots of predicted vs. actual survival months for each model.

    Parameters
    ----------
    y_true : np.ndarray
    predictions : dict  {model_name: y_pred}
    save_path : str or None
    """
    n = len(predictions)
    ncols = 3
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = axes.flatten()

    max_val = max(y_true.max(),
                  max(p.max() for p in predictions.values()))
    line_range = [0, max_val * 1.05]

    for idx, (name, y_pred) in enumerate(predictions.items()):
        ax = axes[idx]
        metrics = compute_metrics(y_true, y_pred)

        ax.scatter(y_true, y_pred, alpha=0.55, s=30, color="#2c7bb6",
                   edgecolors="white", linewidths=0.3)
        ax.plot(line_range, line_range, "r--", linewidth=1.5, label="Perfect fit")
        ax.set_xlabel("Actual Survival (months)", fontsize=10)
        ax.set_ylabel("Predicted Survival (months)", fontsize=10)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.text(0.05, 0.92,
                f"MSE={metrics['MSE']:.1f}  R²={metrics['R2']:.3f}",
                transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
        ax.legend(fontsize=8)
        ax.grid(linestyle="--", alpha=0.3)

    # Hide unused subplots
    for idx in range(len(predictions), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("ISPF — Predicted vs. Actual Survival Time", fontsize=14, y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[evaluation] Predicted vs. Actual plot saved → {save_path}")
    plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Plot 3: Residual distributions
# ---------------------------------------------------------------------------

def plot_residuals(
    y_true: np.ndarray,
    predictions: dict,
    save_path: str = None,
):
    """
    Residual distribution histograms for each model.
    """
    n = len(predictions)
    ncols = 3
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()

    for idx, (name, y_pred) in enumerate(predictions.items()):
        residuals = y_true - y_pred
        ax = axes[idx]
        ax.hist(residuals, bins=25, color="#4575b4", alpha=0.75, edgecolor="white")
        ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
        ax.set_xlabel("Residual (months)", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.text(0.68, 0.90,
                f"μ={np.mean(residuals):.2f}\nσ={np.std(residuals):.2f}",
                transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    for idx in range(len(predictions), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("ISPF — Residual Distributions", fontsize=14, y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[evaluation] Residual distribution plot saved → {save_path}")
    plt.show()
    plt.close()
