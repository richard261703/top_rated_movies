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

Evaluacion de modelos

En proyectos de clasificación usar Accuracy, F1 y ROC-AUC en conjunto da una visión completa y equilibrada del modelo, evitando que una sola métrica engañe.

   ¿Qué mide cada una y por qué nos sirven?
   
   Accuracy (Exactitud): Indica el porcentaje total de predicciones correctas sobre todas las muestras. Es intuitiva y útil como referencia general cuando las clases están balanceadas, pero puede ser engañosa si una clase aparece mucho más que la otra (por ejemplo, si el 90 % de los datos son de una clase, predecir siempre esa clase da 90 % de accuracy sin aprender realmente).

   F1-Score: Combina Precision (de lo que el modelo predijo como positivo, cuánto realmente lo es) y Recall (de todos los positivos reales, cuántos logró detectar el modelo) mediante su media armónica. Es clave cuando las clases están desbalanceadas o cuando equivocarse en falsos positivos y falsos negativos tiene un costo importante.
   
   ROC-AUC: Evalúa la capacidad del modelo para ordenar y distinguir entre clases a lo largo de distintos umbrales de decisión, resumida en un valor entre 0.5 (azar) y 1.0 (separación perfecta). 
   Es muy útil para comparar modelos (por ejemplo, Regresión Logística vs. Random Forest vs. SVM) sin depender de un único punto de corte fijo en la probabilidad.
Modelo SVM

SVM (Máquinas de Vectores de Soporte) es un algoritmo de aprendizaje supervisado usado principalmente para clasificación que busca trazar la frontera óptima entre clases maximizando la distancia (margen) hacia los puntos más cercanos de cada grupo, llamados vectores de soporte.

    Funcionamiento: Utiliza el parámetro C para equilibrar errores frente a amplitud del margen, y el truco del kernel (como linear o rbf) para separar datos que no son linealmente divisibles proyectándolos a dimensiones superiores.

    Ventajas: Funciona muy bien en espacios con muchas variables y generaliza con eficacia gracias a su margen máximo.

    Desventajas y cuidados: Es lento con datasets muy grandes y requiere escalar/normalizar las variables antes de entrenar (idealmente dentro de un Pipeline de scikit-learn).

    Explicacion:
    Accuracy (Exactitud): Mide el porcentaje de predicciones correctas respecto al total.

- Precision (Precisión): Mide cuántas predicciones positivas fueron realmente correctas. Busca reducir falsos positivos (FP).

- Recall (Sensibilidad): Mide cuántos casos positivos reales logró identificar el modelo. Busca reducir falsos negativos (FN).

- F1-score: Es la media armónica entre Precision y Recall; mide el equilibrio entre ambas.

