import os
import joblib
import json
from typing import Any, Dict
import pandas as pd

# -------------------- Model Utilities --------------------
def save_model(model: Any, path: str) -> None:
    """
    Save a trained model to disk using joblib.
    Creates directories if they don't exist.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)

def load_model(path: str) -> Any:
    """
    Load a model from disk.
    Raises FileNotFoundError if path does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)

# -------------------- JSON Utilities --------------------
def save_json(obj: Dict, path: str) -> None:
    """
    Save a dictionary to a JSON file.
    Creates directories if they don't exist.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def load_json(path: str) -> Dict:
    """
    Load a dictionary from a JSON file.
    Raises FileNotFoundError if path does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# -------------------- CSV Utilities --------------------
def read_csv(path: str, **kwargs) -> pd.DataFrame:
    """
    Load a CSV file into a Pandas DataFrame.
    Raises FileNotFoundError if path does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV file not found: {path}")
    return pd.read_csv(path, **kwargs)
