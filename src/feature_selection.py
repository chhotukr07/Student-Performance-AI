import pandas as pd
import numpy as np


def correlation_with_target(df: pd.DataFrame, target: str = "G3") -> pd.DataFrame:
    numeric = df.select_dtypes(include=np.number)
    if target not in numeric:
        return pd.DataFrame(columns=["Feature", "Correlation"])
    correlations = numeric.corr()[target].drop(labels=[target], errors="ignore").sort_values()
    return pd.DataFrame({
        "Feature": correlations.index,
        "Correlation": correlations.values,
    }).sort_values("Correlation", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def model_feature_importance(bundle: dict) -> pd.DataFrame:
    model = bundle["best_model"].named_steps["model"]
    preprocessor = bundle["best_model"].named_steps["preprocessor"]
    importance = getattr(model, "feature_importances_", None)
    if importance is None:
        coefficients = getattr(model, "coef_", None)
        if coefficients is None:
            return pd.DataFrame(columns=["Feature", "Importance"])
        importance = np.abs(coefficients)
        if importance.ndim > 1:
            importance = importance.ravel()
    try:
        names = preprocessor.get_feature_names_out()
    except Exception:
        names = [f"Feature {index + 1}" for index in range(len(importance))]
    return pd.DataFrame({"Feature": names, "Importance": importance}).sort_values(
        "Importance", ascending=False
    ).reset_index(drop=True)
