"""
Minimal Flask REST API to serve predictions.

POST /predict
JSON body example:
{
  "budget": 20000000,
  "runtime": 110,
  "release_year": 2024,
  "genres": ["Action","Comedy"]
}
"""
from flask import Flask, request, jsonify
from src.utils import load_model
import numpy as np
import pandas as pd

MODEL_PATH = "C:\Users\rk871\Desktop\Movie_Success_Prediction\models\best_model.pkl"

app = Flask(__name__)

try:
    model = load_model(MODEL_PATH)
except Exception:
    model = None

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "model not loaded. Train model first."}), 500
    payload = request.get_json()
    budget = payload.get("budget", 0)
    runtime = payload.get("runtime", 0)
    release_year = payload.get("release_year", 2000)
    genres = payload.get("genres", [])
    data = {}
    data['budget'] = budget
    data['log_budget'] = np.log1p(budget)
    data['runtime'] = runtime
    data['release_year'] = release_year
    for g in ["Action","Drama","Comedy","Romance","Thriller","Sci-Fi","Horror"]:
        data[f'genre_{g}'] = 1 if g in genres else 0
    data['lead_actor_1_freq'] = 0
    data['director_freq'] = 0
    X = pd.DataFrame([data])
    # align features
    model_features = model.feature_names_in_ if hasattr(model, "feature_names_in_") else X.columns
    for col in model_features:
        if col not in X.columns:
            X[col] = 0
    pred = model.predict(X[model_features])[0]
    return jsonify({"predicted_revenue": float(pred)})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8000)

import sys
import os

# Add parent folder to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import load_model
