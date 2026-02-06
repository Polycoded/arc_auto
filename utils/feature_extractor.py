import pandas as pd
import json
from tsfresh import extract_features
from tsfresh.utilities.dataframe_functions import impute

def load_tsfresh_settings(config_path: str = "config/feature_settings.json"):
  with open(config_path, "r") as f:
    settings = json.load(f)
  return settings

def extract_meta_features(
    df: pd.DataFrame,
    target_column: str,
    timestamp_column: str = None
) -> dict:
  """
  Extract meta-features from a time-series column using tsfresh.
  - df: input dataframe
  - target_column: numeric column to analyze
  - timestamp_column: optional, else index is used as time
  """
  if timestamp_column and timestamp_column in df.columns:
    times = df[timestamp_column].values
  else:
    times = range(len(df))

  ts_df = pd.DataFrame({
    "id": 0,
    "time": times,
    "value": df[target_column].values
  })

  tsfresh_settings = load_tsfresh_settings()

  features = extract_features(
    ts_df,
    column_id="id",
    column_sort="time",
    column_value="value",
    default_fc_parameters=tsfresh_settings,
    disable_progressbar=True,
    n_jobs=1
  )

  impute(features)
  feature_dict = features.iloc[0].to_dict()
  return feature_dict
