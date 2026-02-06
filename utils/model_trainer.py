import pandas as pd
import numpy as np
import time
from typing import List, Dict

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
import lightgbm as lgb

def _get_regressor(name: str):
  models = {
    "XGBoost": XGBRegressor(n_estimators=100, max_depth=7, random_state=42, verbosity=0),
    "LightGBM": lgb.LGBMRegressor(n_estimators=100, max_depth=7, random_state=42, verbose=-1),
    "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=1.0),
    "SVR": SVR(kernel="rbf", C=1.0)
  }
  return models.get(name)

def _create_lag_features(df: pd.DataFrame, target_col: str, n_lags: int = 5):
  X = pd.DataFrame()
  for lag in range(1, n_lags + 1):
    X[f"lag_{lag}"] = df[target_col].shift(lag)
  y = df[target_col]
  X = X.iloc[n_lags:]
  y = y.iloc[n_lags:]
  return X, y

def train_and_evaluate_models(
    df: pd.DataFrame,
    algorithms: List[str],
    target_column: str,
    train_ratio: float = 0.7
) -> List[Dict]:
  """
  Train and evaluate selected algorithms on a univariate time-series.
  """

  X, y = _create_lag_features(df, target_column, n_lags=5)
  if len(X) < 50:
    return [{
      "algorithm": "N/A",
      "error": "Dataset too small after lag feature creation."
    }]

  split_idx = int(train_ratio * len(X))
  X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
  y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

  results = []

  for algo in algorithms:
    model = _get_regressor(algo)
    if model is None:
      results.append({
        "algorithm": algo,
        "error": "Algorithm not supported."
      })
      continue

    try:
      start = time.time()
      model.fit(X_train, y_train)
      train_time = time.time() - start

      y_pred_train = model.predict(X_train)
      y_pred_test = model.predict(X_test)

      metrics = {
        "train_r2": float(r2_score(y_train, y_pred_train)),
        "test_r2": float(r2_score(y_test, y_pred_test)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, y_pred_test))),
        "test_mae": float(mean_absolute_error(y_test, y_pred_test))
      }

      results.append({
        "algorithm": algo,
        "metrics": metrics,
        "train_time": round(train_time, 2),
        "predictions": {
          "actual": y_test.tolist()[:50],
          "predicted": y_pred_test.tolist()[:50]
        }
      })
    except Exception as e:
      results.append({
        "algorithm": algo,
        "error": str(e)
      })

  valid = [r for r in results if "metrics" in r]
  valid = sorted(valid, key=lambda x: x["metrics"]["test_r2"], reverse=True)
  return valid
