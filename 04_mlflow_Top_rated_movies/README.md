# Práctica 4 — Seguimiento de experimentos con MLflow

## Objetivo
Comparar varios modelos de clasificación para predecir abandono de clientes (*churn*) y utilizar **MLflow Tracking** para registrar parámetros, métricas, artefactos y modelos. Al final, se selecciona un modelo Champion según ROC-AUC.

> **Nota didáctica:** `data/telco_churn.csv` es un conjunto sintético con estructura inspirada en Telco Customer Churn. Se incluye para que la práctica funcione sin descargar archivos de Kaggle ni depender de Internet. No representa clientes reales.

## Estructura

```text
04_mlflow_telco/
├── data/telco_churn.csv
├── models/                  # se crea el modelo Champion
├── reports/                 # comparación y reportes
├── src/
│   ├── train.py
│   └── predict.py
├── requirements.txt
└── README.md
```

## Requisitos
- Windows 10/11
- Python 3.10 o 3.11 recomendado
- Visual Studio Code
- Extensión Python de Microsoft para VS Code

## 1. Abrir el proyecto
1. Descomprime `04_mlflow_telco.zip`.
2. Abre Visual Studio Code.
3. Selecciona **File > Open Folder** y abre la carpeta `04_mlflow_telco`.
4. Abre una terminal desde **Terminal > New Terminal**.

## 2. Crear el entorno virtual (Windows CMD)

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si usas PowerShell, activa con:

```powershell
.\.venv\Scripts\Activate.ps1
```

En VS Code, selecciona el intérprete de Python ubicado en `.venv`.

## 3. Ejecutar los experimentos

Desde la carpeta raíz del proyecto:

```bat
python src\train.py
```

El script:
1. Carga el CSV y separa entrenamiento/prueba de forma estratificada.
2. Construye pipelines de preprocesamiento.
3. Entrena Regresión Logística, Random Forest y SVM.
4. Registra parámetros, métricas, reportes y modelos en MLflow.
5. Compara los resultados por ROC-AUC.
6. Carga el mejor modelo desde MLflow y lo guarda como `models/champion.joblib`.

La primera ejecución puede tardar un poco, especialmente por SVM.

## 4. Explorar MLflow UI

En una segunda terminal, activa el entorno virtual y ejecuta:

```bat
.venv\Scripts\activate.bat
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Abre en el navegador:

http://127.0.0.1:5000

En el experimento `telco-churn`, revisa:
- **Parameters:** configuración de cada algoritmo.
- **Metrics:** accuracy, precision, recall, F1 y ROC-AUC.
- **Artifacts:** reportes de clasificación y modelo serializado.
- **Runs:** comparación de ejecuciones.

Para detener la interfaz, vuelve a la terminal y presiona `Ctrl + C`.

## 5. Probar el modelo Champion

Después de ejecutar el entrenamiento:

```bat
python src\predict.py
```

El programa carga `models/champion.joblib` y predice para un cliente de ejemplo.

## Actividades para el estudiante

1. Ejecuta el entrenamiento y registra una captura de la vista de comparación de MLflow.
2. Cambia `C` de Regresión Logística de `1.0` a `0.1`. Vuelve a entrenar y compara ROC-AUC y F1.
3. Cambia `n_estimators` de Random Forest de `250` a `100` y luego a `400`. Compara resultados.
4. Cambia el parámetro `C` del SVM de `1.0` a `2.0`. Observa si mejora el desempeño.
5. Identifica qué modelo quedó como Champion y justifica la selección usando ROC-AUC.
6. Ejecuta `src/predict.py` y explica qué significa la probabilidad estimada.

**Importante:** cada ejecución crea nuevos *runs* en el mismo experimento. No borres `mlruns` entre ejecuciones si deseas conservar el historial.

## Entregables
- Captura de MLflow UI mostrando las ejecuciones.
- Archivo `reports/comparison.csv`.
- Archivo `models/champion_metadata.json`.
- Respuestas breves a las seis actividades.

## Conceptos clave
- **Experiment:** agrupación lógica de ejecuciones.
- **Run:** una ejecución de entrenamiento.
- **Parameters:** configuración utilizada por el modelo.
- **Metrics:** resultados cuantitativos.
- **Artifacts:** archivos asociados a una ejecución.
- **Tracking URI:** ubicación donde MLflow guarda el historial.
- **Champion:** modelo seleccionado como el mejor según el criterio definido.

## Solución de problemas

**`python` no se reconoce:** instala Python y habilita la opción *Add Python to PATH*.

**No se encuentra `mlflow`:** confirma que `.venv` esté activo y ejecuta `pip install -r requirements.txt`.

**El puerto 5000 está ocupado:** inicia la interfaz con `--port 5001` y abre `http://127.0.0.1:5001`.

**No aparece el experimento:** verifica que ejecutaste `python src\train.py` desde la carpeta raíz del proyecto y que existe `mlruns`.
