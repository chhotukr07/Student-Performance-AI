from pathlib import Path
import pandas as pd


def format_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={
        "age": "Age", "sex": "Gender", "studytime": "Study Time",
        "failures": "Previous Failures", "absences": "Absences",
        "famsup": "Family Support", "internet": "Internet",
        "schoolsup": "School Support", "G1": "G1", "G2": "G2", "G3": "G3",
    })
