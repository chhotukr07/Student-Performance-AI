from pathlib import Path
from typing import Tuple

import pandas as pd


REQUIRED_UCI_COLUMNS = {"G1", "G2", "G3"}


def load_csv(file_source, subject: str = "uploaded") -> pd.DataFrame:
    """Load a CSV while supporting comma- and semicolon-separated UCI files."""
    try:
        sample = file_source.read(4096) if hasattr(file_source, "read") else None
        if sample is not None:
            if hasattr(file_source, "seek"):
                file_source.seek(0)
            if isinstance(sample, bytes):
                sample = sample.decode("utf-8", errors="replace")
            separator = ";" if sample.count(";") > sample.count(",") else ","
            if hasattr(file_source, "seek"):
                file_source.seek(0)
            df = pd.read_csv(file_source, sep=separator)
        elif isinstance(file_source, (str, Path)):
            df = pd.read_csv(file_source, sep=";")
            if len(df.columns) == 1:
                df = pd.read_csv(file_source, sep=",")
        else:
            df = pd.read_csv(file_source)
    except Exception as exc:
        raise ValueError(f"Could not read the CSV file: {exc}") from exc

    df.columns = [str(column).strip() for column in df.columns]
    df.attrs["subject"] = subject
    return df


def validate_dataset(df: pd.DataFrame) -> Tuple[bool, str]:
    if df is None or df.empty:
        return False, "The dataset is empty."
    missing = REQUIRED_UCI_COLUMNS.difference(df.columns)
    if missing:
        return False, f"Missing required UCI columns: {', '.join(sorted(missing))}"
    if df["G3"].isna().all():
        return False, "G3 contains no usable values."
    return True, "Dataset passed validation."
