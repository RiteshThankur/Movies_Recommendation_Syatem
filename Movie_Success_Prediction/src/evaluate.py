"""
Evaluation helpers: produce plots and metrics comparing models.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import os

def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}

def plot_pred_vs_true(y_true, y_pred, out_path=None):
    plt.figure(figsize=(6,6))
    plt.scatter(y_true, y_pred, alpha=0.4)
    mx = max(max(y_true), max(y_pred))
    plt.plot([0, mx], [0, mx], '--')
    plt.xlabel("True Revenue")
    plt.ylabel("Predicted Revenue")
    plt.title("Predicted vs True")
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.savefig(out_path, bbox_inches="tight")
    else:
        plt.show()
