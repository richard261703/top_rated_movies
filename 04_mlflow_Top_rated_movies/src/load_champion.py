import mlflow
import pandas as pd

TRACKING_URI = "http://127.0.0.1:5000"
MODEL_URI = "models:/TopRatedMoviesClassifier@champion"


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.pyfunc.load_model(MODEL_URI)

    # Ejemplo con las mismas columnas de entrada utilizadas durante el entrenamiento.
    sample = pd.DataFrame([{
        "popularity": 20.0,
        "vote_count": 1500,
        "release_year": 2019,
        "original_language": "en",
        "primary_genre": "18",
    }])

    prediction = model.predict(sample)
    print("Modelo Champion cargado correctamente.")
    print("Predicción (0 = no alta, 1 = alta):", prediction[0])


if __name__ == "__main__":
    main()
