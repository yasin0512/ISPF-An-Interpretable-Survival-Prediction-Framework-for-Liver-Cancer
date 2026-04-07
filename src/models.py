"""
models.py
---------
Model training phase of the ISPF framework.

Models implemented (all regression, predicting survival months):
  1. Decision Tree Regressor
  2. Random Forest Regressor       (ensemble)
  3. Gradient Boosting Regressor   (ensemble)
  4. XGBoost Regressor             (ensemble)
  5. MLP Neural Network Regressor

Each model is trained and evaluated via 5-fold cross-validation.
"""

import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold, cross_validate
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

def get_models() -> dict:
    """Return a dictionary of model name → estimator instances."""
    return {
        "Decision Tree": DecisionTreeRegressor(
            max_depth=5,
            min_samples_leaf=5,
            random_state=42,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        ),
        "Neural Network (MLP)": MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=1000,
            learning_rate_init=0.001,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        ),
    }


# ---------------------------------------------------------------------------
# Cross-validated evaluation
# ---------------------------------------------------------------------------

def cross_val_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    models: dict = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    """
    Evaluate all models using K-fold cross-validation.

    Parameters
    ----------
    X : np.ndarray  (n_samples, n_features)
    y : np.ndarray  (n_samples,)
    models : dict   name → estimator  (defaults to get_models())
    n_splits : int  number of CV folds
    random_state : int

    Returns
    -------
    results : dict
        {model_name: {"mse_mean", "mse_std", "r2_mean", "r2_std"}}
    """
    if models is None:
        models = get_models()

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = {}

    for name, model in models.items():
        cv_out = cross_validate(
            model, X, y,
            cv=kf,
            scoring={"mse": "neg_mean_squared_error", "r2": "r2"},
            return_train_score=False,
        )
        mse_vals = -cv_out["test_mse"]
        r2_vals  =  cv_out["test_r2"]

        results[name] = {
            "mse_mean": float(np.mean(mse_vals)),
            "mse_std":  float(np.std(mse_vals)),
            "r2_mean":  float(np.mean(r2_vals)),
            "r2_std":   float(np.std(r2_vals)),
        }
        print(
            f"  {name:<28} "
            f"MSE={results[name]['mse_mean']:8.2f} ± {results[name]['mse_std']:5.2f}  "
            f"R²={results[name]['r2_mean']:6.4f} ± {results[name]['r2_std']:.4f}"
        )

    return results


# ---------------------------------------------------------------------------
# Full-dataset training (for prediction & visualisation)
# ---------------------------------------------------------------------------

def train_all(
    X: np.ndarray,
    y: np.ndarray,
    models: dict = None,
) -> dict:
    """
    Train all models on the full dataset and return fitted estimators.

    Parameters
    ----------
    X : np.ndarray
    y : np.ndarray
    models : dict

    Returns
    -------
    fitted : dict  {model_name: fitted_estimator}
    """
    if models is None:
        models = get_models()

    fitted = {}
    for name, model in models.items():
        model.fit(X, y)
        fitted[name] = model
    return fitted


def get_predictions(fitted: dict, X: np.ndarray) -> dict:
    """
    Generate predictions from all fitted models.

    Parameters
    ----------
    fitted : dict  {model_name: fitted_estimator}
    X : np.ndarray

    Returns
    -------
    preds : dict  {model_name: np.ndarray of predictions}
    """
    return {name: model.predict(X) for name, model in fitted.items()}
