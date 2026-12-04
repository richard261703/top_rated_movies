from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "top_rated_movies.csv"

NUMERIC_FEATURES = ["popularity", "vote_count", "release_year"]
CATEGORICAL_FEATURES = ["original_language", "primary_genre"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "alta_calificacion"


def load_and_prepare_data(path: Path = DATA_PATH):
    df = pd.read_csv(path)

    required = {
        "vote_average", "popularity", "vote_count",
        "original_language", "genre_ids", "release_date"
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en el CSV: {sorted(missing)}")

    # Crear la etiqueta binaria. vote_average NO se usa como predictor.
    df[TARGET] = (pd.to_numeric(df["vote_average"], errors="coerce") >= 7.0).astype("Int64")

    # Extraer año y primer género del dataset.
    df["release_year"] = pd.to_datetime(
        df["release_date"], errors="coerce"
    ).dt.year
    df["primary_genre"] = (
        df["genre_ids"].fillna("").astype(str).str.extract(r"(\d+)")[0]
    )

    df = df.dropna(subset=[TARGET, *FEATURES]).copy()
    df[TARGET] = df[TARGET].astype(int)

    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    return X, y


def get_train_test_data(test_size=0.2, random_state=42):
    X, y = load_and_prepare_data()
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
