import pandas as pd
from dataclasses import dataclass

@dataclass
class PreprocessingOptions:
  normalization: str | None = None  # "standard", "minmax", or None
  handle_outliers: bool = False
  outlier_method: str = "iqr"  # "iqr" or "zscore"
  smote: bool = False  # you can ignore for regression

def preprocess_timeseries(
    df: pd.DataFrame,
    target_column: str,
    preprocessing_options: PreprocessingOptions
) -> pd.DataFrame:
  """
  Simple preprocessing stub – currently just returns df.
  Extend later if needed.
  """
  # You can add scaling, outlier removal, etc. here.
  return df
