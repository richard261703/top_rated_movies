import os
import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT_NAME = "TopRatedMovies_Airflow"
REGISTERED_MODEL_NAME = "TopRatedMoviesChampion"


def select_and_register_champion(metric_name: str = "roc_auc") -> dict:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(f"No se encontró el experimento '{EXPERIMENT_NAME}'.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{metric_name} DESC"],
        max_results=1,
    )

    if not runs:
        raise RuntimeError("No hay ejecuciones finalizadas para seleccionar campeón.")

    best_run = runs[0]
    best_run_id = best_run.info.run_id
    best_model_name = best_run.data.params.get("model_type", "unknown")
    best_score = best_run.data.metrics.get(metric_name)

    model_uri = f"runs:/{best_run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="champion",
        version=mv.version,
    )

    result = {
        "champion_model": best_model_name,
        "run_id": best_run_id,
        "metric": metric_name,
        "score": round(float(best_score), 4),
        "registered_version": mv.version,
    }
    print(f"[CHAMPION] Modelo seleccionado y registrado: {result}")
    return result


if __name__ == "__main__":
    select_and_register_champion()
