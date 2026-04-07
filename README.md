# ISPF: An Interpretable Survival Prediction Framework for Liver Cancer

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Official implementation of the paper:

> **ISPF: An Interpretable Survival Prediction Framework for Liver Cancer**  
> Tsung-Jung Lin, Tzu-Chia Huang, Syu-Jhih Jhang, Hsiang-Chuan Chang, Chih-Yung Chang  
> *The International Conference on Recent Advancements in Computing in AI, IoT and Computer Engineering Technology (CICET 2025)*

---

## Overview

ISPF is a three-stage machine learning framework designed to accurately and interpretably predict post-surgical survival duration for patients with hepatocellular carcinoma (HCC):

```
Raw Clinical Data
       │
       ▼
┌─────────────────────────┐
│  Stage 1: Preprocessing │  Missing value imputation · Z-score normalisation
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Stage 2: Pre-Clustering│  K-means · Silhouette score · Optimal K selection
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Stage 3: Model Training│  Ensemble learning · 5-fold CV · MSE / R² evaluation
└─────────────────────────┘
```

---

## Key Contributions

- **K-means pre-clustering** to identify latent patient subgroups, reducing intra-cohort heterogeneity
- **Cluster-label integration** as an additional feature for downstream regression models
- **Ensemble learning** with multiple model comparisons (Decision Tree, Random Forest, Gradient Boosting, XGBoost, MLP)
- **Interpretable output** — silhouette analysis, predicted vs. actual plots, residual distributions

---

## Repository Structure

```
ISPF/
├── main.py                  # Pipeline entry point
├── src/
│   ├── preprocessing.py     # Data loading, date conversion, Z-score normalisation
│   ├── clustering.py        # K-means sweep, silhouette scoring, cluster assignment
│   ├── models.py            # Model definitions and cross-validated evaluation
│   └── evaluation.py        # Metrics, comparison plots, visualisations
├── outputs/                 # Generated plots (created at runtime)
├── paper/
│   └── ISPF_CICET2025.pdf   # Published conference paper
├── requirements.txt
└── README.md
```

---

## Dataset

> ⚠️ **The clinical dataset is NOT included in this repository** due to patient privacy regulations.

The original dataset consists of hepatocellular carcinoma (HCC) surgical cases collected from **Taipei City Hospital, Ren-Ai Branch**, containing the following clinical variables:

| Feature | Description |
|---|---|
| `gender` | Patient sex (0 = male, 1 = female) |
| `age` | Age at diagnosis (years) |
| `histological_grade` | Pathological differentiation grade |
| `tumor_size` | Maximum tumor diameter (cm) |
| `vascular_invasion` | Lymphovascular invasion (binary) |
| `surgical_margin` | Surgical resection margin status |
| `alcohol_behavior` | Alcohol consumption history |
| `AFP` | Alpha-fetoprotein level (ng/mL) |
| `fibrosis_score` | Liver fibrosis degree |
| `child_pugh_class` | Child-Pugh classification |
| `creatinine` | Serum creatinine (mg/dL) |
| `bilirubin` | Serum bilirubin (mg/dL) |
| `INR` | International Normalised Ratio |
| `BMI` | Body mass index (kg/m²) |

**Target variable:** `survival_months` — calculated from the date of surgical resection to the date of last contact or death.

### Adapting to Your Own Dataset

1. Prepare a CSV or Excel file with the columns described above (or equivalent).
2. Update `COLUMN_MAPPING` in `src/preprocessing.py` to map your column names to the expected English names.
3. Adjust the date conversion logic in `preprocessing.py` if your dataset uses a different date format.

---

## Installation

```bash
git clone https://github.com/<your-username>/ISPF.git
cd ISPF
pip install -r requirements.txt
```

**Python 3.10+** is required.

---

## Usage

```bash
python main.py --data <path/to/dataset.xlsx> [OPTIONS]
```

### Options

| Argument | Default | Description |
|---|---|---|
| `--data` | *(required)* | Path to input dataset (`.xlsx` or `.csv`) |
| `--output_dir` | `outputs/` | Directory to save generated plots |
| `--k_min` | `2` | Minimum K for silhouette sweep |
| `--k_max` | `10` | Maximum K for silhouette sweep |
| `--cv_folds` | `5` | Number of cross-validation folds |
| `--no_cluster_feature` | `False` | Disable appending cluster label as a feature |

### Example

```bash
python main.py --data data/hcc_patients.xlsx --output_dir outputs --cv_folds 5
```

---

## Output Plots

| File | Description |
|---|---|
| `outputs/silhouette_scores.png` | Silhouette score vs. K (reproduces paper Fig. 1) |
| `outputs/model_comparison.png` | MSE and R² bar charts across all models |
| `outputs/predicted_vs_actual.png` | Scatter plots: predicted vs. actual survival months |
| `outputs/residuals.png` | Residual distribution histograms |

---

## Models

Five regression models are trained and compared:

| Model | Type |
|---|---|
| Decision Tree | Single model |
| Random Forest | Ensemble (bagging) |
| Gradient Boosting | Ensemble (boosting) |
| XGBoost | Ensemble (boosting) |
| Neural Network (MLP) | Deep learning |

All models are evaluated via **5-fold cross-validation** using **MSE** and **R²**.

---

## Paper

The published paper is available in [`paper/ISPF_CICET2025.pdf`](paper/ISPF_CICET2025.pdf).

**Citation:**
```bibtex
@inproceedings{lin2025ispf,
  title     = {ISPF: An Interpretable Survival Prediction Framework for Liver Cancer},
  author    = {Lin, Tsung-Jung and Huang, Tzu-Chia and Jhang, Syu-Jhih and
               Chang, Hsiang-Chuan and Chang, Chih-Yung},
  booktitle = {The International Conference on Recent Advancements in Computing
               in AI, IoT and Computer Engineering Technology (CICET 2025)},
  year      = {2025}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
