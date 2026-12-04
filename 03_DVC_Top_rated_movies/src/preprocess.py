%%writefile 04_mlflow_telco/src/preprocess_movies.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def preprocess_movies_data(filepath='top_rated_movies.csv'):
    # Cargar el dataset de películas
    df_movies = pd.read_csv(filepath)
    
    # Limpiar valores nulos en las columnas que utilizaremos
    df_movies = df_movies.dropna(subset=['vote_average', 'vote_count', 'popularity'])
    
    # Crear variable objetivo (binaria): 1 si la popularidad es mayor a la mediana
    median_popularity = df_movies['popularity'].median()
    df_movies['high_popularity'] = (df_movies['popularity'] > median_popularity).astype(int)
    
    # Definir variables de entrada (X) y salida (y)
    X_movies = df_movies[['vote_average', 'vote_count']]
    y_movies = df_movies['high_popularity']
    
    # Dividir en entrenamiento y prueba (80% - 20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X_movies, y_movies, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = preprocess_movies_data()
    print(f"Preprocesamiento completado. Entrenamiento: {X_train.shape[0]} registros, Prueba: {X_test.shape[0]} registros.")
