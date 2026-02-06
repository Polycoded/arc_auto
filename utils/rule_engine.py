def apply_domain_rules(meta_features: dict, task_type: str) -> dict:
  """
  Apply automotive domain rules for time-series algorithm recommendation.
  Returns: dict of algorithm scores (0-1-ish range, later normalized).
  """

  rule_scores = {
    "XGBoost": 0.0,
    "RandomForest": 0.0,
    "GradientBoosting": 0.0,
    "LightGBM": 0.0,
    "Ridge": 0.0,
    "Lasso": 0.0,
    "SVR": 0.0
  }

  autocorr_lag1 = meta_features.get("value__autocorrelation__lag_1", 0.0)
  trend_slope = meta_features.get("value__linear_trend__slope", 0.0)
  variance = meta_features.get("value__variance", 0.0)
  spectral_entropy = meta_features.get("value__fft_aggregated__spectral_entropy", 0.0)
  data_length = meta_features.get("value__length", 0.0)
  mean_val = meta_features.get("value__mean", 0.0)
  std_val = meta_features.get("value__standard_deviation", 1.0)

  cv = std_val / (abs(mean_val) + 1e-8)

  # Rule 1: Autocorrelation
  if autocorr_lag1 > 0.8:
    rule_scores["XGBoost"] += 1.0
    rule_scores["LightGBM"] += 0.95
    rule_scores["RandomForest"] += 0.85
    rule_scores["Ridge"] -= 0.2
  elif 0.5 < autocorr_lag1 <= 0.8:
    rule_scores["RandomForest"] += 0.7
    rule_scores["GradientBoosting"] += 0.75
  else:
    rule_scores["Ridge"] += 0.6
    rule_scores["Lasso"] += 0.5
    rule_scores["SVR"] += 0.4

  # Rule 2: Trend
  if abs(trend_slope) > 0.1:
    rule_scores["Ridge"] += 0.9
    rule_scores["Lasso"] += 0.8
    rule_scores["XGBoost"] -= 0.1
  elif abs(trend_slope) < 0.01:
    rule_scores["XGBoost"] += 0.5
    rule_scores["RandomForest"] += 0.5

  # Rule 3: Variance / noise
  if variance > 100 or cv > 0.5:
    rule_scores["XGBoost"] += 0.8
    rule_scores["RandomForest"] += 0.7
    rule_scores["LightGBM"] += 0.75
    rule_scores["SVR"] -= 0.4
  elif variance < 10:
    rule_scores["Ridge"] += 0.5
    rule_scores["Lasso"] += 0.5

  # Rule 4: Spectral complexity
  if spectral_entropy > 3.0:
    rule_scores["XGBoost"] += 0.9
    rule_scores["LightGBM"] += 0.85
    rule_scores["Ridge"] -= 0.3
  elif spectral_entropy < 1.5:
    rule_scores["Ridge"] += 0.6
    rule_scores["Lasso"] += 0.5

  # Rule 5: Dataset size
  if data_length < 200:
    rule_scores["Ridge"] += 0.8
    rule_scores["Lasso"] += 0.7
    rule_scores["XGBoost"] -= 0.4
    rule_scores["RandomForest"] -= 0.3
    rule_scores["SVR"] += 0.4
  elif 200 <= data_length < 1000:
    rule_scores["RandomForest"] += 0.5
    rule_scores["GradientBoosting"] += 0.5
  elif data_length >= 5000:
    rule_scores["LightGBM"] += 0.9
    rule_scores["XGBoost"] += 0.6
    rule_scores["SVR"] -= 0.5

  # Rule 6: Task type
  if task_type == "classification":
    rule_scores["GradientBoosting"] += 0.5
    rule_scores["RandomForest"] += 0.4
  else:
    rule_scores["Ridge"] += 0.3
    rule_scores["XGBoost"] += 0.4

  return rule_scores
