import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "TopRatedMovies_Classification"
REGISTERED_MODEL_NAME = "TopRatedMoviesClassifier"


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError("No existe el experimento. Ejecuta primero el entrenamiento.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.roc_auc DESC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError("No hay runs para registrar.")

    winner = runs[0]
    run_id = winner.info.run_id
    model_uri = f"runs:/{run_id}/model"

    print("Registrando modelo ganador:")
    print("Run ID:", run_id)
    print("ROC-AUC:", winner.data.metrics["roc_auc"])

    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
    )

    # Esperar a que el registro termine de estar disponible.
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="champion",
        version=model_version.version,
    )

    print(f"Modelo registrado: {REGISTERED_MODEL_NAME}")
    print(f"Versión: {model_version.version}")
    print("Alias asignado: champion")


if __name__ == "__main__":
    main()
