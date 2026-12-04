# Práctica MLflow — Top Rated Movies

Proyecto adaptado al dataset `top_rated_movies.csv` (10,000 películas).

## Adaptación del problema

El archivo original **no contiene la variable `Churn`** ni describe clientes Telco.
Por eso esta práctica convierte el problema en una clasificación binaria:

- `alta_calificacion = 1` si `vote_average >= 7.0`
- `alta_calificacion = 0` si `vote_average < 7.0`

`vote_average` se utiliza únicamente para construir la etiqueta y **se elimina de las variables predictoras** para evitar fuga de información.

Variables utilizadas:
- Numéricas: `popularity`, `vote_count`, `release_year`
- Categóricas: `original_language`, `primary_genre`

`primary_genre` se obtiene del primer identificador de `genre_ids`. Se excluyen títulos y sinopsis porque esta práctica se centra en el seguimiento de tres clasificadores tabulares.

## Estructura

```text
04_mlflow_movies/
├── data/top_rated_movies.csv
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── register_champion.py
│   └── load_champion.py
├── models/
├── requirements.txt
└── README.md
```

## 1. Preparar el entorno (PowerShell)

Abre esta carpeta en VS Code y ejecuta:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si PowerShell bloquea la activación, ejecuta en esa terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Comprueba:
```powershell
mlflow --version
```

## 2. Iniciar el servidor MLflow

Desde la carpeta raíz del proyecto, con el entorno activo, ejecuta:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

Deja esa terminal abierta. Abre otra terminal de VS Code, activa `.venv` también en ella y continúa.

Interfaz: http://127.0.0.1:5000

## 3. Entrenar y registrar los tres modelos

En la segunda terminal:

```powershell
python -m src.train
```

Se crea el experimento `TopRatedMovies_Classification` y tres runs:
- `Logistic_Regression`
- `Random_Forest`
- `SVM_RBF`

Cada run registra hiperparámetros, Accuracy, F1, ROC-AUC, Precision y Recall, además del pipeline entrenado y archivos de evaluación.

## 4. Evaluar los resultados

```powershell
python -m src.evaluate
```

Muestra los resultados de los runs de este experimento ordenados por ROC-AUC. También imprime el `run_id` del candidato ganador.

En la interfaz de MLflow, selecciona los tres runs y usa Compare para comparar sus métricas.

## 5. Registrar el Champion

```powershell
python -m src.register_champion
```

El script identifica el run con mayor ROC-AUC, registra su modelo como `TopRatedMoviesClassifier` y asigna el alias `champion` a la versión registrada. Imprime el run_id y la versión seleccionada.

## 6. Recuperar el Champion

```powershell
python -m src.load_champion
```

Carga `models:/TopRatedMoviesClassifier@champion` y realiza una predicción de ejemplo con las columnas de entrada correctas.

## Evidencias para el PDF

1. Interfaz web de MLflow abierta.
2. Experimento `TopRatedMovies_Classification`.
3. Los tres runs registrados.
4. Parámetros y métricas de cada run.
5. Comparación de los tres modelos.
6. Modelo `TopRatedMoviesClassifier` en Models.
7. Alias `champion` asignado.
8. Ejecución correcta de `python -m src.load_champion`.

## Nota sobre los resultados

Las métricas no se fijan en el proyecto: se calculan al ejecutar el entrenamiento y dependen de las versiones y del entorno. El mejor modelo se selecciona automáticamente por ROC-AUC en el conjunto de prueba. En un proyecto real convendría evaluar también calibración, validación cruzada y costos de falsos positivos/falsos negativos.
