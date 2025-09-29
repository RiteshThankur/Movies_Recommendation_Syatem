"""
Train a regression model pipeline and save the best model.

Usage:
python -m src.train_model --data-path data/processed/movie_features.csv --output models/best_model.pkl
"""

import argparse
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
from src.utils import load_model

# custom utilities
# fixed imports
from src.data_preprocessing import clean_basic
from src.feature_engineering import build_features
from src.utils import save_model, save_json


def prepare_data(path: str, target: str = "revenue"):
    """Load CSV, clean, and build features."""
    df = pd.read_csv(path)
    df = clean_basic(df)
    df = build_features(df)
    # select features automatically (exclude text/id columns)
    features = [c for c in df.columns if c not in ['id','title','overview','revenue','release_date']]
    X = df[features]
    y = df[target].fillna(0)
    return X, y, features

def train_and_evaluate(X: pd.DataFrame, y: pd.Series, out_path: str, random_state: int = 42):
    """Train XGBoost pipeline and save model + metrics."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            random_state=random_state,
            objective='reg:squarederror'
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    
    preds = pipeline.predict(X_test)
    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "mae": float(mean_absolute_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds))
    }
    
    # ensure output folder exists
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_model(pipeline, out_path)
    save_json(metrics, out_path.replace('.pkl', '_metrics.json'))
    
    print("✅ Metrics:", metrics)
    return pipeline, metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True, help="Path to processed CSV data")
    parser.add_argument("--output", default=r"C:\Users\rk871\Desktop\Movie_Success_Prediction\models\best_model.pkl", help="Path to save trained model")
    args = parser.parse_args()
    
    X, y, features = prepare_data(args.data_path)
    model, metrics = train_and_evaluate(X, y, args.output)
    print("✅ Saved model to", args.output)
