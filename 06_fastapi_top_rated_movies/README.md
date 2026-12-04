# Práctica 6 — Despliegue de Modelo con FastAPI (`Top_rated_movies`)

Este proyecto expone el modelo campeón (`models/champion.joblib`) entrenado sobre el dataset de películas **Top Rated Movies** (`vote_average >= 7.0`) mediante una API REST construida con **FastAPI** y una interfaz web HTML con **Jinja2**.

## Estructura del proyecto

```text
06_fastapi_top_rated_movies/
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── models/
│   └── champion.joblib
├── templates/
│   └── index.html
├── requirements.txt
└── README.md
```

## Ejecución local

1. Crea y activa un entorno virtual:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Instala las dependencias:
   ```powershell
   pip install -r requirements.txt
   ```
3. Inicia el servidor con Uvicorn:
   ```powershell
   uvicorn app.main:app --reload
   ```
4. Abre en tu navegador:
   * **Interfaz Web:** `http://127.0.0.1:8000/`
   * **Documentación Swagger:** `http://127.0.0.1:8000/docs`
   * **Health Check:** `http://127.0.0.1:8000/health`
