import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "TopRatedMovies_Classification"


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError("No existe el experimento. Ejecuta primero: python -m src.train")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.roc_auc DESC"],
        max_results=20,
    )
    if not runs:
        raise RuntimeError("El experimento todavía no contiene runs.")

    print("\nResultados ordenados por ROC-AUC (mayor a menor):")
    print(f"{'Modelo':25} {'Accuracy':>10} {'F1':>10} {'ROC-AUC':>10} {'Run ID'}")
    for run in runs:
        print(
            f"{run.data.params.get('modelo', run.info.run_name):25} "
            f"{run.data.metrics.get('accuracy', float('nan')):10.4f} "
            f"{run.data.metrics.get('f1', float('nan')):10.4f} "
            f"{run.data.metrics.get('roc_auc', float('nan')):10.4f} "
            f"{run.info.run_id}"
        )

    winner = runs[0]
    print("\nCandidato a Champion:")
    print("Modelo:", winner.data.params.get("modelo", winner.info.run_name))
    print("Run ID:", winner.info.run_id)
    print("ROC-AUC:", winner.data.metrics.get("roc_auc"))


if __name__ == "__main__":
    main()
