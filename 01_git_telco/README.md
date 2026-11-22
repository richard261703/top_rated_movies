# Telco Customer Churn — práctica de Git

**Nota sobre datos:** `data/telco_demo.csv` es un dataset **sintético**, con columnas inspiradas en Telco Customer Churn. No es una copia de Kaggle ni contiene datos de clientes reales. Se incluye para que la práctica funcione sin descargar nada. Para las prácticas posteriores se puede sustituir por el dataset real de Kaggle, revisando nombres y esquema.

## Requisitos
- Windows con Python 3.10+ y Git instalados.
- Visual Studio Code con terminal integrada (PowerShell).

## Ejecutar
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.train --model forest
.\.venv\Scripts\python.exe -m src.train --model logistic
.\.venv\Scripts\python.exe -m src.train --model svm
```

Si `py` no existe, sustituirlo por `python`. La ejecución mediante `.venv\Scripts\python.exe` evita cambiar la política de ejecución de PowerShell.

## Git
Seguir `GUIA_GIT.md`. Este ZIP no contiene `.git`, para que cada alumno inicialice su propio repositorio.

Este proyecto utiliza Regresión Logística, Random Forest y SVM.

Modelo SVM

SVM (Máquinas de Vectores de Soporte) es un algoritmo de aprendizaje supervisado usado principalmente para clasificación que busca trazar la frontera óptima entre clases maximizando la distancia (margen) hacia los puntos más cercanos de cada grupo, llamados vectores de soporte.

    Funcionamiento: Utiliza el parámetro C para equilibrar errores frente a amplitud del margen, y el truco del kernel (como linear o rbf) para separar datos que no son linealmente divisibles proyectándolos a dimensiones superiores.

    Ventajas: Funciona muy bien en espacios con muchas variables y generaliza con eficacia gracias a su margen máximo.

    Desventajas y cuidados: Es lento con datasets muy grandes y requiere escalar/normalizar las variables antes de entrenar (idealmente dentro de un Pipeline de scikit-learn).