import os
from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT_NAME = "TopRatedMovies_Airflow"
REPORT_PATH = Path("/opt/airflow/data/final_report.txt")


def generate_report() -> str:
  mlflow.set_tracking_uri(TRACKING_URI)
  client = MlflowClient(tracking_uri=TRACKING_URI)

  experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
  runs = client.search_runs(
      experiment_ids=[experiment.experiment_id],
      filter_string="attributes.status = 'FINISHED'",
      order_by=["metrics.roc_auc DESC"],
  )

  lines = ["=== REPORTE FINAL DE ENTRENAMIENTO - TOP RATED MOVIES ===\n"]
  for r in runs:
    model = r.data.params.get("model_type", "N/A")
    roc_auc = r.data.metrics.get("roc_auc", 0.0)
    f1 = r.data.metrics.get("f1", 0.0)
    acc = r.data.metrics.get("accuracy", 0.0)
    lines.append(
        f"- Modelo: {model} | ROC-AUC: {roc_auc:.4f} | F1: {f1:.4f} |"
        f" Accuracy: {acc:.4f}"
    )

  report_text = "\n".join(lines)
  REPORT_PATH.write_text(report_text, encoding="utf-8")
  print(report_text)
  return str(REPORT_PATH)