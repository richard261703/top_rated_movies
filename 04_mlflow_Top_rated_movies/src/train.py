import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, precision_score,
    recall_score, classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from src.preprocess import (
    ROOT, NUMERIC_FEATURES, CATEGORICAL_FEATURES, get_train_test_data
)

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "TopRatedMovies_Classification"


def make_pipeline(classifier):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessing),
        ("model", classifier),
    ])


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
   
    X_train, X_test, y_train, y_test = get_train_test_data()
    models = {
        "Logistic_Regression": (
            LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced"),
            {"C": 1.0, "max_iter": 1000, "class_weight": "balanced"},
        ),
        "Random_Forest": (
            RandomForestClassifier(
                n_estimators=300, max_depth=None, random_state=42,
                class_weight="balanced", n_jobs=-1
            ),
            {"n_estimators": 300, "max_depth": "None", "class_weight": "balanced"},
        ),
        "SVM_RBF": (
            SVC(C=1.0, gamma="scale", kernel="rbf", probability=True,
                class_weight="balanced", random_state=42),
            {"C": 1.0, "gamma": "scale", "kernel": "rbf",
             "probability": True, "class_weight": "balanced"},
        ),
    }

    for run_name, (classifier, params) in models.items():
        pipeline = make_pipeline(classifier)
        with mlflow.start_run(run_name=run_name):
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            probabilities = pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": accuracy_score(y_test, predictions),
                "f1": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probabilities),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
            }

            
            mlflow.log_param("modelo", run_name)
            mlflow.log_param("target", "vote_average >= 7.0")
            mlflow.log_param("test_size", 0.2)
            mlflow.log_param("random_state", 42)
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            signature = infer_signature(X_test, pipeline.predict(X_test))
            input_example = X_train.head(3)
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                signature=signature,
                input_example=input_example,
                serialization_format="cloudpickle",
            )

            report = classification_report(
                y_test, predictions, target_names=["No alta", "Alta"],
                zero_division=0
            )
            confusion = confusion_matrix(y_test, predictions).tolist()
            report_path = ROOT / "models" / f"{run_name}_evaluation.txt"
            report_path.write_text(
                "Classification report\n" + report +
                "\nConfusion matrix\n" + json.dumps(confusion, indent=2),
                encoding="utf-8"
            )
            mlflow.log_artifact(str(report_path), artifact_path="evaluation")

            print(f"{run_name}: {metrics}")
            print(f"Run ID: {mlflow.active_run().info.run_id}")

    print("\nEntrenamiento finalizado. Revisa los tres runs en MLflow.")


if __name__ == "__main__":
    main()


    