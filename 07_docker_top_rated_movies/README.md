# Práctica 7 — Contenerización con Docker (`Top_rated_movies`)

Este proyecto empaqueta la API de inferencia de **FastAPI** junto con el modelo entrenado (`models/champion.joblib`) para el dataset **Top Rated Movies** (`vote_average >= 7.0`) dentro de una imagen de **Docker**.

## Estructura del proyecto

```text
07_docker_top_rated_movies/
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── models/
│   └── champion.joblib
├── templates/
│   └── index.html
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── README.md
```

## Construcción y ejecución con Docker

1. Construir la imagen Docker:
   ```powershell
   docker build -t top-rated-movies-api:1.0 .
   ```
2. Ejecutar el contenedor exponiendo el puerto `8000`:
   ```powershell
   docker run -d --name movies-api -p 8000:8000 top-rated-movies-api:1.0
   ```
3. Verificar en el navegador:
   * **Interfaz Web:** `http://localhost:8000/`
   * **Documentación Swagger:** `http://localhost:8000/docs`
   * **Health Check:** `http://localhost:8000/health`
