from pathlib import Path
import pandas as pd

DATA_PATH = Path("/opt/airflow/data/top_rated_movies.csv")
REQUIRED_COLUMNS = [
    "id",
    "title",
    "original_language",
    "release_date",
    "popularity",
    "vote_count",
    "vote_average",
]


def validate_data(data_path: Path = DATA_PATH) -> dict:
    if not data_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de datos en: {data_path}")

    df = pd.read_csv(data_path)
    if df.empty:
        raise ValueError("El dataset de películas está vacío.")

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Faltan columnas obligatorias: {missing_cols}")

    null_counts = df[REQUIRED_COLUMNS].isnull().sum()
    if null_counts.sum() > 0:
        raise ValueError(f"Se encontraron valores nulos:\n{null_counts[null_counts > 0]}")

    if (df["popularity"] < 0).any() or (df["vote_count"] < 0).any():
        raise ValueError("Existen valores negativos en popularity o vote_count.")

    if not df["vote_average"].between(0, 10).all():
        raise ValueError("Existen calificaciones vote_average fuera del rango [0, 10].")

    high_rated_ratio = float((df["vote_average"] >= 7.0).mean())
    summary = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "high_rated_ratio": round(high_rated_ratio, 4),
    }
    print(f"[VALIDATE] Validación exitosa: {summary}")
    return summary


if __name__ == "__main__":
    validate_data()
