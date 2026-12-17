import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_models(y_true, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name, predicted in predictions.items():
        mse = mean_squared_error(y_true, predicted)
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_true, predicted),
            "MSE": mse,
            "RMSE": mse ** 0.5,
            "R2": r2_score(y_true, predicted),
        })
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
