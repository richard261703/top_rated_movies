# Práctica 8 — Pipeline CI/CD con GitHub Actions (`Top_rated_movies`)

Este proyecto integra pruebas automatizadas con **Pytest**, construcción de imagen **Docker** y validación continua mediante **GitHub Actions** para la API de clasificación de películas **Top Rated Movies** (`vote_average >= 7.0`).

Proyecto  Top_rated_movies con integración continua.
## Estructura del proyecto

```text
08_cicd_top_rated_movies/
├── .github/
│   └── workflows/
│       └── cicd.yml
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── models/
│   └── champion.joblib
├── templates/
│   └── index.html
├── tests/
│   ├── test_health.py
│   └── test_predict.py
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

## Ejecución local de pruebas

1. Instala las dependencias:
   ```powershell
   pip install -r requirements.txt
   ```
2. Ejecuta la suite de pruebas con Pytest:
   ```powershell
   pytest -v
   ```
