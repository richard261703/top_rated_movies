from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.schemas import MovieFeatures, PredictionResponse

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "champion.joblib"
TEMPLATES_DIR = BASE_DIR / "templates"

app = FastAPI(
    title="Top Rated Movies CI/CD API",
    description="API de inferencia con FastAPI, Docker y GitHub Actions para predecir si una película alcanza calificación Top Rated (vote_average >= 7.0).",
    version="1.0.0",
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

if not MODEL_PATH.exists():
    raise RuntimeError(f"No se encontró el modelo entrenado en: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "model_loaded": MODEL_PATH.name,
        "target": "vote_average >= 7.0",
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(movie: MovieFeatures):
    try:
        input_df = pd.DataFrame([movie.model_dump()])
        pred = int(model.predict(input_df)[0])
        prob = float(model.predict_proba(input_df)[0][1])
        label = "Top Rated (>= 7.0)" if pred == 1 else "Standard (< 7.0)"

        if prob < 0.30:
            risk_level = "Bajo"
        elif prob < 0.70:
            risk_level = "Medio"
        else:
            risk_level = "Alto"

        return PredictionResponse(
            prediction=pred,
            label=label,
            probability_top_rated=round(prob, 4),
            risk_level=risk_level,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error al realizar la predicción: {exc}")
