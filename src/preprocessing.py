from typing import Iterable

import numpy as np
import pandas as pd


def dataset_summary(df: pd.DataFrame) -> dict:
    duplicate_count = int(df.duplicated().sum())
    missing = df.isna().sum()
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_cells": int(missing.sum()),
        "duplicate_rows": duplicate_count,
        "missing_by_column": missing[missing > 0].to_dict(),
    }


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates()
    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            df[column] = df[column].fillna(df[column].median())
        else:
            mode = df[column].mode(dropna=True)
            df[column] = df[column].fillna(mode.iloc[0] if not mode.empty else "Unknown")
    return df


def outlier_bounds(df: pd.DataFrame, column: str) -> tuple[float, float]:
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def get_prediction_features(df: pd.DataFrame, use_previous_grades: bool) -> list[str]:
    preferred = [
        "age", "sex", "studytime", "failures", "absences", "schoolsup",
        "famsup", "internet", "G1", "G2",
    ]
    if not use_previous_grades:
        preferred = [column for column in preferred if column not in {"G1", "G2"}]
    return [column for column in preferred if column in df.columns]


def performance_category(grade: float, ranges: tuple[float, float, float] = (10.0, 14.0, 16.0)) -> str:
    low, good, excellent = ranges
    if grade < low:
        return "Low Performance"
    if grade < good:
        return "Average Performance"
    if grade < excellent:
        return "Good Performance"
    return "Excellent Performance"
