from typing import Any

import numpy as np
import pandas as pd


def predict_grade(model_bundle: dict, values: dict[str, Any]) -> float:
    feature_columns = model_bundle["feature_columns"]
    row = {column: values.get(column, np.nan) for column in feature_columns}
    frame = pd.DataFrame([row], columns=feature_columns)
    prediction = float(model_bundle["best_model"].predict(frame)[0])
    return float(np.clip(prediction, 0.0, 20.0))


def predict_bulk(model_bundle: dict, df: pd.DataFrame) -> np.ndarray:
    columns = model_bundle["feature_columns"]
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Bulk CSV is missing required columns: {', '.join(missing)}")
    predictions = model_bundle["best_model"].predict(df[columns])
    return np.clip(predictions, 0.0, 20.0)
