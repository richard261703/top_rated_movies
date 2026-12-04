from pathlib import Path
import json
import warnings

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "telco_churn.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
TRACKING_DIR = ROOT / "mlruns"

def build_pipeline(model, numeric_features, categorical_features, scale_numeric=False):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features)
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])

def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    TRACKING_DIR.mkdir(exist_ok=True)

    mlflow.set_tracking_uri(TRACKING_DIR.resolve().as_uri())
    mlflow.set_experiment("telco-churn")

    df = pd.read_csv(DATA_PATH)
    target = "Churn"
    X = df.drop(columns=[target])
    y = df[target].astype(int)

    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    candidates = [
        ("LogisticRegression", LogisticRegression(C=1.0, max_iter=1000), True,
         {"C": 1.0, "max_iter": 1000}),
        ("RandomForest", RandomForestClassifier(n_estimators=250, max_depth=8, random_state=42,
                                                 class_weight="balanced"), False,
         {"n_estimators": 250, "max_depth": 8, "class_weight": "balanced"}),
        ("SVM", SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced",
                    random_state=42), True,
         {"C": 1.0, "kernel": "rbf", "probability": True, "class_weight": "balanced"})
    ]

    results = []
    for name, estimator, scale, params in candidates:
        pipeline = build_pipeline(estimator, numeric, categorical, scale_numeric=scale)
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tag("model_family", name)
            mlflow.log_param("dataset", "telco_churn.csv")
            mlflow.log_param("test_size", 0.25)
            mlflow.log_param("random_state", 42)
            mlflow.log_params(params)

            pipeline.fit(X_train, y_train)
            pred = pipeline.predict(X_test)
            proba = pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": float(accuracy_score(y_test, pred)),
                "precision": float(precision_score(y_test, pred, zero_division=0)),
                "recall": float(recall_score(y_test, pred, zero_division=0)),
                "f1": float(f1_score(y_test, pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, proba))
            }
            mlflow.log_metrics(metrics)
            report = classification_report(y_test, pred, output_dict=True, zero_division=0)
            report_path = REPORT_DIR / f"{name.lower()}_classification_report.json"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(report_path), artifact_path="reports")
            mlflow.sklearn.log_model(pipeline, artifact_path="model")

            results.append({
                "model": name, "run_id": run.info.run_id, **metrics
            })
            print(f"{name}: ROC-AUC={metrics['roc_auc']:.4f}, F1={metrics['f1']:.4f}")

    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    results_df.to_csv(REPORT_DIR / "comparison.csv", index=False)
    best = results_df.iloc[0]
    best_run_id = str(best["run_id"])
    champion = mlflow.sklearn.load_model(f"runs:/{best_run_id}/model")
    joblib.dump(champion, MODEL_DIR / "champion.joblib")
    metadata = {
        "champion_model": str(best["model"]),
        "run_id": best_run_id,
        "selection_metric": "roc_auc",
        "selection_value": float(best["roc_auc"]),
        "tracking_uri": str(TRACKING_DIR.resolve())
    }
    (MODEL_DIR / "champion_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("\nComparación guardada en reports/comparison.csv")
    print(f"Champion: {metadata['champion_model']} (ROC-AUC={metadata['selection_value']:.4f})")
    print("Modelo Champion guardado en models/champion.joblib")
    print("Abre MLflow UI para explorar los experimentos.")

if __name__ == "__main__":
    main()
