# app/app.py
import os
import sys
import json
import subprocess
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np

# ----------------------------
# Project root discovery & path
# ----------------------------
HERE = os.path.dirname(os.path.abspath(__file__))

def find_project_root(start_path=HERE, marker_dirs=("src", "data")):
    """
    Walk upwards up to 6 levels to find a folder containing 'src' and 'data' (project root).
    Fallback returns two-level-up from this file.
    """
    p = start_path
    for _ in range(6):
        if all(os.path.exists(os.path.join(p, md)) for md in marker_dirs):
            return p
        p = os.path.dirname(p)
    # fallback
    return os.path.abspath(os.path.join(HERE, "..", ".."))

# -------------------- Fix for 'No module named src' --------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT) 

# import utilities (src must be on sys.path)
try:
    from src.utils import load_model, read_csv, save_json, save_model
except Exception as e:
    # If import fails, still run app but show helpful message later.
    load_model = None
    read_csv = None
    save_json = None
    save_model = None
    IMPORT_ERROR = str(e)
else:
    IMPORT_ERROR = None

# ----------------------------
# Model discovery helpers
# ----------------------------
def find_model_file():
    # Check env var first
    env_path = os.environ.get("BEST_MODEL_PATH") or os.environ.get("MODEL_PATH")
    candidates = []
    if env_path:
        candidates.append(env_path)
    # Common candidate locations relative to project root
    candidates += [
        os.path.join(PROJECT_ROOT, "models", "best_model.pkl"),
        os.path.join(PROJECT_ROOT, "..", "models", "best_model.pkl"),
        os.path.join(PROJECT_ROOT, "Movie_Success_Prediction", "models", "best_model.pkl"),
        os.path.join(HERE, "..", "models", "best_model.pkl"),
        os.path.join(os.path.expanduser("~"), "Desktop", "Movie_Success_Prediction", "models", "best_model.pkl"),
    ]
    for c in candidates:
        c = os.path.abspath(c)
        if os.path.exists(c):
            return c
    return None

def load_feature_columns(model_dir):
    """Try to load saved feature_columns.json from model folder; return list or None."""
    feat_file = os.path.join(model_dir, "feature_columns.json")
    if os.path.exists(feat_file):
        try:
            with open(feat_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="🎬 Movie Success Predictor", layout="wide")
st.title("🎬 Movie Success Predictor")
st.write("Enter movie metadata to predict expected box-office revenue.")

# Sidebar: info + developer name
with st.sidebar:
    st.header("ℹ️ Info")
    st.write("This app predicts box-office revenue using a trained model saved as `best_model.pkl`.")
    st.markdown("**Developer:**By Developer")
    st.markdown("---")
    st.write("Paths detected:")
    st.write(f"- Project root: `{PROJECT_ROOT}`")
    model_found = find_model_file()
    st.write(f"- Model file: `{model_found}`" if model_found else "- Model file: **not found**")
    st.markdown("---")
    st.write("If model is missing, train it using your training script or use the 'Train model' button (runs local training).")

# Input form (wide)
with st.form("movie_form", clear_on_submit=False):
    st.subheader("Movie Metadata")
    col1, col2, col3 = st.columns(3)
    with col1:
        budget = st.number_input("Budget (USD)", min_value=0, step=1000000, value=20_000_000)
        runtime = st.number_input("Runtime (minutes)", min_value=30, max_value=400, value=120)
        release_year = st.number_input("Release Year", min_value=1900, max_value=2100, value=2024)
        num_screens = st.number_input("Number of Screens", min_value=0, step=50, value=1000)
        marketing_spend = st.number_input("Marketing Spend (USD)", min_value=0, step=100000, value=5_000_000)

    with col2:
        genres = st.multiselect("Genres", ["Action","Drama","Comedy","Romance","Thriller","Sci-Fi","Horror","Animation","Adventure"], default=["Action"])
        language = st.selectbox("Language", ["en","hi","fr","es","other"])
        production_company = st.text_input("Production Company")
        franchise = st.selectbox("Part of Franchise?", ["No","Yes"])
        sequel = st.selectbox("Is Sequel?", ["No","Yes"])

    with col3:
        lead_actor_1 = st.text_input("Lead Actor (name)")
        director = st.text_input("Director (name)")
        vote_average = st.slider("Vote Average (0-10)", 0.0, 10.0, 7.0, step=0.1)
        vote_count = st.number_input("Vote Count", min_value=0, step=1, value=1000)
        popularity = st.number_input("Popularity Score", min_value=0.0, step=0.1, value=50.0)

    submit = st.form_submit_button("🔮 Predict")

# If import failed at top, show message
if IMPORT_ERROR:
    st.error(f"Import error: {IMPORT_ERROR}. Make sure `src` package exists and src/utils.py is available in project root.")
    st.stop()

# Model path selection
detected_model = find_model_file()
MODEL_PATH = detected_model or os.path.join(PROJECT_ROOT, "models", "best_model.pkl")
MODEL_DIR = os.path.dirname(MODEL_PATH)



# If user clicked Predict
if submit:
    # check model file exists
    if not os.path.exists(MODEL_PATH):
        st.error(f"Could not load model: Model file not found: {MODEL_PATH}. Train model first (use Train button or run training script).")
        st.stop()

    # load model
    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        st.error(f"Failed to load model from {MODEL_PATH}: {e}")
        st.stop()

    # Try load feature columns if saved
    feature_columns = load_feature_columns(MODEL_DIR)

    # build feature dict (all numeric)
    data = {
        "budget": float(budget),
        "log_budget": float(np.log1p(budget)),
        "runtime": float(runtime),
        "release_year": int(release_year),
        "num_screens": int(num_screens),
        "marketing_spend": float(marketing_spend),
        "vote_average": float(vote_average),
        "vote_count": int(vote_count),
        "popularity": float(popularity),
        "is_sequel": 1 if sequel == "Yes" else 0,
        "is_franchise": 1 if franchise == "Yes" else 0,
        "lead_actor_1_freq": 0,
        "director_freq": 0,
        "production_company_freq": 0,
        "language_freq": 0,
    }

    # one-hot encode genres (as expected during training)
    for g in ["Action","Drama","Comedy","Romance","Thriller","Sci-Fi","Horror","Animation","Adventure"]:
        data[f"genre_{g}"] = 1 if g in genres else 0

    # language one-hot example (if model trained with these)
    for lang in ["en","hi","fr","es","other"]:
        data[f"lang_{lang}"] = 1 if language == lang else 0

    # create dataframe
    X = pd.DataFrame([data])

    # Align features: prefer saved feature_columns if present
    if feature_columns:
        missing = [c for c in feature_columns if c not in X.columns]
        for c in missing:
            X[c] = 0
        X = X[feature_columns]
    else:
        # try to infer columns from pipeline if available
        model_cols = None
        try:
            # pipeline may have feature_names_in_ or final estimator may have
            if hasattr(model, "feature_names_in_"):
                model_cols = list(model.feature_names_in_)
            elif hasattr(model, "named_steps"):
                # try to extract from scaler or final estimator
                for step in model.named_steps.values():
                    if hasattr(step, "feature_names_in_"):
                        model_cols = list(step.feature_names_in_)
                        break
        except Exception:
            model_cols = None

        if model_cols:
            for c in model_cols:
                if c not in X.columns:
                    X[c] = 0
            X = X[model_cols]
        else:
            # fallback: ensure all numeric columns only and order stable
            X = X.select_dtypes(include=[np.number])
            X = X.reindex(sorted(X.columns), axis=1)

    # final safety: ensure no object dtype
    for col in X.columns:
        if X[col].dtype == object:
            try:
                X[col] = pd.to_numeric(X[col])
            except Exception:
                X[col] = 0

    # Predict
    try:
        preds = model.predict(X)
        predicted_revenue = float(preds[0])
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    st.success(f"💵 Predicted Revenue: **${predicted_revenue:,.0f}**")

    # Save prediction history to project root /prediction_history.csv
    history_file = os.path.join(PROJECT_ROOT, "prediction_history.csv")
    rec = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "budget": budget,
        "runtime": runtime,
        "release_year": release_year,
        "genres": "|".join(genres),
        "language": language,
        "production_company": production_company,
        "lead_actor_1": lead_actor_1,
        "director": director,
        "num_screens": num_screens,
        "marketing_spend": marketing_spend,
        "vote_average": vote_average,
        "vote_count": vote_count,
        "popularity": popularity,
        "is_sequel": sequel,
        "predicted_revenue": predicted_revenue
    }
    df_rec = pd.DataFrame([rec])
    if os.path.exists(history_file):
        df_rec.to_csv(history_file, mode='a', header=False, index=False)
    else:
        df_rec.to_csv(history_file, index=False)

# Show last 10 predictions
st.markdown("---")
st.subheader("📈 Recent predictions")
history_file = os.path.join(PROJECT_ROOT, "prediction_history.csv")
if os.path.exists(history_file):
    df_history = pd.read_csv(history_file)
    st.dataframe(df_history.tail(10))
    st.download_button("⬇️ Download history", df_history.to_csv(index=False), "prediction_history.csv")
else:
    st.info("No predictions yet (prediction_history.csv missing).")
