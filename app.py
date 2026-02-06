from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import pandas as pd
import json
import pickle
import os

from utils.feature_extractor import extract_meta_features
from utils.rule_engine import apply_domain_rules
from utils.hybrid_recommender import hybrid_recommendation
from utils.model_trainer import train_and_evaluate_models
from utils.preprocessing import preprocess_timeseries, PreprocessingOptions

app = FastAPI(title="ML Algorithm Recommender API")

app.add_middleware(
  CORSMiddleware,
  allow_origins=["*"],
  allow_methods=["*"],
  allow_headers=["*"],
)

def load_active_model():
  with open("config/model_config.json", "r") as f:
    config = json.load(f)
  model_path = os.path.join("models", config["active_model"])
  if not os.path.exists(model_path):
    raise RuntimeError(f"Model file not found: {model_path}")

  with open(model_path, "rb") as f:
    model_data = pickle.load(f)

  return {
    "config": config,
    "model": model_data["model"],
    "top_features": model_data["top_20_features"],
    "feature_ranking": model_data.get("feature_ranking")
  }

MODEL_STATE = load_active_model()

print(f"Loaded model: {MODEL_STATE['config']['active_model']}")
print(f"Version: {MODEL_STATE['config']['model_version']}")
print(f"CV accuracy: {MODEL_STATE['config']['cv_accuracy']:.1%}")
print(f"Top features: {len(MODEL_STATE['top_features'])}")

class TaskConfig(BaseModel):
  task_type: str  # "regression" or "classification"
  target_column: str
  timestamp_column: str | None = None
  train_test_split: float = 0.7

class TrainRequest(BaseModel):
  selected_algorithms: List[str]
  task_config: TaskConfig
  preprocessing: PreprocessingOptions

@app.get("/")
async def health_check():
  return {
    "status": "healthy",
    "service": "ML Algorithm Recommender",
    "model_loaded": True,
    "version": MODEL_STATE["config"]["model_version"]
  }

@app.post("/api/upload_dataset")
async def upload_dataset(file: UploadFile = File(...)):
  try:
    df = pd.read_csv(file.file)

    if len(df) < 50:
      raise HTTPException(400, "Dataset too small. Need at least 50 rows.")

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if len(numeric_cols) == 0:
      raise HTTPException(400, "No numeric columns found.")

    column_info = []
    for col in df.columns:
      column_info.append({
        "name": col,
        "type": str(df[col].dtype),
        "missing": int(df[col].isna().sum()),
        "unique": int(df[col].nunique())
      })

    os.makedirs("temp", exist_ok=True)
    temp_path = os.path.join("temp", f"uploaded_{file.filename}")
    df.to_csv(temp_path, index=False)

    return {
      "status": "success",
      "filename": file.filename,
      "temp_path": temp_path,
      "rows": len(df),
      "columns": len(df.columns),
      "column_info": column_info,
      "numeric_columns": numeric_cols,
      "preview": df.head(10).to_dict("records")
    }
  except HTTPException:
    raise
  except Exception as e:
    raise HTTPException(500, f"Error processing file: {str(e)}")

@app.post("/api/analyze_and_recommend")
async def analyze_and_recommend(
  dataset_path: str,
  task_config: TaskConfig
):
  try:
    if not os.path.exists(dataset_path):
      raise HTTPException(400, f"Dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)

    meta_features = extract_meta_features(
      df=df,
      target_column=task_config.target_column,
      timestamp_column=task_config.timestamp_column
    )

    X_new = pd.DataFrame([meta_features])[MODEL_STATE["top_features"]]
    model = MODEL_STATE["model"]
    probs = model.predict_proba(X_new)[0]
    classes = model.classes_

    ml_scores = {algo: float(p) for algo, p in zip(classes, probs)}

    rule_scores = apply_domain_rules(
      meta_features=meta_features,
      task_type=task_config.task_type
    )

    recs = hybrid_recommendation(
      ml_scores=ml_scores,
      rule_scores=rule_scores,
      ml_weight=MODEL_STATE["config"]["ml_weight"],
      rule_weight=MODEL_STATE["config"]["rule_weight"],
      meta_features=meta_features
    )

    return {
      "status": "success",
      "meta_features": meta_features,
      "recommendations": recs,
      "model_info": {
        "version": MODEL_STATE["config"]["model_version"],
        "accuracy": MODEL_STATE["config"]["cv_accuracy"],
        "ml_weight": MODEL_STATE["config"]["ml_weight"],
        "rule_weight": MODEL_STATE["config"]["rule_weight"]
      }
    }
  except HTTPException:
    raise
  except Exception as e:
    raise HTTPException(500, f"Analysis error: {str(e)}")

@app.post("/api/train_models")
async def train_models(request: TrainRequest, dataset_path: str):
  try:
    if not os.path.exists(dataset_path):
      raise HTTPException(400, f"Dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)

    df_proc = preprocess_timeseries(
      df=df,
      target_column=request.task_config.target_column,
      preprocessing_options=request.preprocessing
    )

    results = train_and_evaluate_models(
      df=df_proc,
      algorithms=request.selected_algorithms,
      target_column=request.task_config.target_column,
      train_ratio=request.task_config.train_test_split
    )

    best_algo = results[0]["algorithm"] if results and "algorithm" in results[0] else None

    return {
      "status": "success",
      "results": results,
      "best_algorithm": best_algo,
      "training_completed": True
    }
  except HTTPException:
    raise
  except Exception as e:
    raise HTTPException(500, f"Training error: {str(e)}")

@app.get("/api/model_info")
async def get_model_info():
  cfg = MODEL_STATE["config"]
  return {
    "active_model": cfg["active_model"],
    "version": cfg["model_version"],
    "accuracy": cfg["cv_accuracy"],
    "training_samples": cfg["num_training_samples"],
    "training_date": cfg["training_date"],
    "top_features": MODEL_STATE["top_features"],
    "ml_weight": cfg["ml_weight"],
    "rule_weight": cfg["rule_weight"]
  }

@app.post("/api/admin/update_model")
async def update_model(new_model_filename: str):
  try:
    model_path = os.path.join("models", new_model_filename)
    if not os.path.exists(model_path):
      raise HTTPException(404, f"Model file not found: {new_model_filename}")

    with open(model_path, "rb") as f:
      new_data = pickle.load(f)

    cfg = MODEL_STATE["config"]
    cfg["active_model"] = new_model_filename
    cfg["model_version"] = "v2.0"
    cfg["top_features"] = new_data["top_20_features"]

    with open("config/model_config.json", "w") as f:
      json.dump(cfg, f, indent=2)

    MODEL_STATE["model"] = new_data["model"]
    MODEL_STATE["top_features"] = new_data["top_20_features"]
    MODEL_STATE["config"] = cfg

    return {
      "status": "success",
      "message": f"Model updated to {new_model_filename}",
      "new_version": "v2.0",
      "new_top_features": new_data["top_20_features"]
    }
  except HTTPException:
    raise
  except Exception as e:
    raise HTTPException(500, f"Model update failed: {str(e)}")

if __name__ == "__main__":
  import uvicorn
  uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
