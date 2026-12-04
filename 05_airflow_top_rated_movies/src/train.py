import os
from pathlib import Path
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score

DATA_PATH = Path("/opt/airflow/data/top_rated_movies.csv")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT_NAME = "TopRatedMovies_Airflow"


def prepare_features(df: pd.DataFrame):
    data = df.copy()
    data["release_year"] = pd.to_datetime(data["release_date"], errors="coerce").dt.year.fillna(2000).astype(int)
    data["release_month"] = pd.to_datetime(data["release_date"], errors="coerce").dt.month.fillna(1).astype(int)

    # Target consistente con la práctica anterior: vote_average >= 7.0
    y = (data["vote_average"] >= 7.0).astype(int)

    num_cols = ["popularity", "vote_count", "release_year", "release_month"]
    cat_cols = ["original_language"]
    X = data[num_cols + cat_cols]
    return X, y, num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols):
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )


def train_models(data_path: Path = DATA_PATH) -> list:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = pd.read_csv(data_path)
    X, y, num_cols, cat_cols = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic_Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {"C": 1.0, "max_iter": 1000},
        ),
        "Random_Forest": (
            RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
            {"n_estimators": 150, "max_depth": 8},
        ),
        "SVM_RBF": (
            SVC(C=1.0, kernel="rbf", probability=True, random_state=42),
            {"C": 1.0, "kernel": "rbf"},
        ),
    }

    run_ids = []
    for run_name, (clf, params) in models.items():
        with mlflow.start_run(run_name=run_name) as run:
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(num_cols, cat_cols)),
                    ("classifier", clf),
                ]
            )
            pipeline.fit(X_train, y_train)

            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "f1": float(f1_score(y_test, y_pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, y_prob)),
                "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            }

            mlflow.log_param("model_type", run_name)
            mlflow.log_param("target", "vote_average >= 7.0")
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            signature = infer_signature(X_test, y_pred)
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                signature=signature,
                input_example=X_train.head(3),
                serialization_format="cloudpickle",
            )

            print(f"[TRAIN] {run_name} -> Run ID: {run.info.run_id} | Metrics: {metrics}")
            run_ids.append(run.info.run_id)

    return run_ids


if __name__ == "__main__":
    train_models()
