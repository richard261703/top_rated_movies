from datetime import datetime, timedelta
from airflow import DAG # type: ignore
from airflow.operators.python import PythonOperator # type: ignore

from src.validate import validate_data
from src.train import train_models
from src.select_champion import select_and_register_champion
from src.report import generate_report

default_args = {
    "owner": "mlops_movies",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="top_rated_movies_training_pipeline",
    default_args=default_args,
    description="Pipeline MLOps de validación, entrenamiento en MLflow y selección de campeón para Top Rated Movies",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["movies", "mlflow", "training"],
) as dag:

    validate_task = PythonOperator(
        task_id="validate_dataset",
        python_callable=validate_data,
    )

    train_task = PythonOperator(
        task_id="train_models_mlflow",
        python_callable=train_models,
    )

    select_champion_task = PythonOperator(
        task_id="select_and_register_champion",
        python_callable=select_and_register_champion,
    
    )

    report_task = PythonOperator(
        task_id="generate_final_report",
        python_callable=generate_report,
    )

    validate_task >> train_task >> select_champion_task >> report_task
