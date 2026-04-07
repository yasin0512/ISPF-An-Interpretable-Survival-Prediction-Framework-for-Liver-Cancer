"""
preprocessing.py
----------------
Data loading and preprocessing for the ISPF framework.

Expected input: A CSV or Excel file with clinical HCC patient records.
The dataset used in the original paper is NOT included in this repository
due to patient privacy. See README.md for the expected data schema.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Column name mapping: raw dataset columns → clean English names
# Adjust this mapping to match your actual dataset column names.
# ---------------------------------------------------------------------------
COLUMN_MAPPING = {
    "(1.5)性別":                         "gender",
    "(2.1)診斷年齡":                      "age",
    "(2.10.2)病理分級/分化":              "histological_grade",
    "(2.13)腫瘤大小":                     "tumor_size",
    "(2.13.2)淋巴管或血管侵犯":           "vascular_invasion",
    "(4.1.5)原發部位手術邊緣":            "surgical_margin",
    "(7.5)喝酒行為":                      "alcohol_behavior",
    "(8.1)癌症部位特定因子1AFP":          "AFP",
    "(8.2)癌症部位特定因子2Fibrosis":     "fibrosis_score",
    "(8.3)癌症部位特定因子3Child class":  "child_pugh_class",
    "(8.4)癌症部位特定因子4Creatinine":   "creatinine",
    "(8.5)癌症部位特定因子5Bilirubin":    "bilirubin",
    "(8.6)癌症部位特定因子6INR":          "INR",
    "BMI":                                "BMI",
}

# Date columns (ROC calendar format YYYMMDD integer)
SURGERY_DATE_COL   = "(4.1.1)首次手術日期"
LAST_CONTACT_COL   = "(5.3)最後聯絡或死亡日期"

FEATURE_COLS = list(COLUMN_MAPPING.values())
TARGET_COL   = "survival_months"


def _roc_to_date(roc_int: int) -> pd.Timestamp:
    """Convert ROC calendar integer (YYYMMDD) to pandas Timestamp."""
    s = str(int(roc_int))
    year  = int(s[:-4]) + 1911
    month = int(s[-4:-2])
    day   = int(s[-2:])
    return pd.Timestamp(year=year, month=month, day=day)


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the raw clinical dataset from an Excel or CSV file.

    Parameters
    ----------
    filepath : str
        Path to the input file (.xlsx or .csv).

    Returns
    -------
    pd.DataFrame
        Raw dataframe with all original columns.
    """
    if filepath.endswith(".csv"):
        df = pd.read_csv(filepath)
    else:
        df = pd.read_excel(filepath)
    return df


def compute_survival_months(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute survival_months from surgery date to last contact / death date.
    Drops rows where either date is invalid.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe containing ROC-format date columns.

    Returns
    -------
    pd.DataFrame
        Dataframe with a new 'survival_months' column.
    """
    df = df.copy()

    def safe_convert(val):
        try:
            return _roc_to_date(val)
        except Exception:
            return pd.NaT

    df["_surgery_date"]      = df[SURGERY_DATE_COL].apply(safe_convert)
    df["_last_contact_date"] = df[LAST_CONTACT_COL].apply(safe_convert)

    before = len(df)
    df = df.dropna(subset=["_surgery_date", "_last_contact_date"])
    dropped = before - len(df)
    if dropped > 0:
        print(f"[preprocessing] Dropped {dropped} rows with invalid dates.")

    df[TARGET_COL] = (
        (df["_last_contact_date"] - df["_surgery_date"]).dt.days / 30.44
    ).round(2)

    # Remove rows with non-positive survival time
    df = df[df[TARGET_COL] > 0]
    df = df.drop(columns=["_surgery_date", "_last_contact_date"])
    return df


def rename_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename raw Chinese column names to English feature names.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    return df.rename(columns=COLUMN_MAPPING)


def winsorize_iqr(df: pd.DataFrame, cols: list, factor: float = 3.0) -> pd.DataFrame:
    """
    Winsorize extreme values using IQR-based capping.
    Values beyond Q1 - factor*IQR and Q3 + factor*IQR are clipped.
    A factor of 3.0 only clips extreme outliers while preserving natural variance.

    Parameters
    ----------
    df : pd.DataFrame
    cols : list of column names to winsorize
    factor : float  multiplier for IQR bounds

    Returns
    -------
    pd.DataFrame with clipped values
    """
    df = df.copy()
    for col in cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - factor * iqr, q3 + factor * iqr
        clipped = df[col].clip(lo, hi)
        n_clipped = (df[col] != clipped).sum()
        if n_clipped > 0:
            print(f"  [winsorize] {col}: {n_clipped} value(s) clipped to [{lo:.3f}, {hi:.3f}]")
        df[col] = clipped
    return df


def preprocess(df: pd.DataFrame, scale: bool = True):
    """
    Full preprocessing pipeline:
      1. Compute survival months
      2. Rename columns
      3. Select feature columns and target
      4. Drop remaining missing values
      5. Optionally apply Z-score standardisation

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe (output of load_data).
    scale : bool
        If True, apply StandardScaler to feature columns.

    Returns
    -------
    X : np.ndarray   shape (n_samples, n_features)
    y : np.ndarray   shape (n_samples,)
    scaler : StandardScaler or None
    feature_names : list[str]
    """
    df = compute_survival_months(df)
    df = rename_features(df)

    missing_feats = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_feats:
        raise ValueError(
            f"Missing feature columns after renaming: {missing_feats}\n"
            "Please update COLUMN_MAPPING in preprocessing.py to match your dataset."
        )

    df = df[FEATURE_COLS + [TARGET_COL]].dropna()
    print(f"[preprocessing] Final dataset: {len(df)} samples, {len(FEATURE_COLS)} features.")

    # Winsorize continuous features before scaling to prevent outlier dominance
    continuous_cols = [c for c in FEATURE_COLS
                       if df[c].dtype in [float, "float64"] or df[c].nunique() > 10]
    print(f"[preprocessing] Winsorizing {len(continuous_cols)} continuous feature(s)...")
    df = winsorize_iqr(df, continuous_cols, factor=3.0)

    X = df[FEATURE_COLS].values.astype(float)
    y = df[TARGET_COL].values.astype(float)

    scaler = None
    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        print("[preprocessing] Z-score standardisation applied.")

    return X, y, scaler, FEATURE_COLS
