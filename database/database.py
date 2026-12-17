import sqlite3
from pathlib import Path
from typing import Iterable


class PredictionDatabase:
    def __init__(self, db_path: str = "database/predictions.db"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_date TEXT NOT NULL,
                    student_info TEXT,
                    predicted_grade REAL,
                    performance_category TEXT,
                    risk_level TEXT
                )
            """)

    def add_prediction(self, date: str, student_info: str, grade: float, category: str, risk: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO predictions (prediction_date, student_info, predicted_grade, performance_category, risk_level) VALUES (?, ?, ?, ?, ?)",
                (date, student_info, float(grade), category, risk),
            )

    def get_predictions(self) -> list[tuple]:
        with self._connect() as connection:
            return connection.execute(
                "SELECT id, prediction_date, student_info, predicted_grade, performance_category, risk_level FROM predictions ORDER BY id DESC"
            ).fetchall()

    def delete_prediction(self, prediction_id: int) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))

    def clear_all(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM predictions")
