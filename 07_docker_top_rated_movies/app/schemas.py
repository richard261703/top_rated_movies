from typing import Literal
from pydantic import BaseModel, Field


class MovieFeatures(BaseModel):
    popularity: float = Field(
        ...,
        ge=0.0,
        example=45.6,
        description="Índice de popularidad de la película (TMDB popularity).",
    )
    vote_count: int = Field(
        ...,
        ge=0,
        example=5200,
        description="Número total de votos recibidos.",
    )
    release_year: int = Field(
        ...,
        ge=1900,
        le=2030,
        example=2014,
        description="Año de estreno de la película.",
    )
    release_month: int = Field(
        ...,
        ge=1,
        le=12,
        example=11,
        description="Mes de estreno (1 a 12).",
    )
    original_language: Literal["en", "fr", "ja", "es", "ko", "it", "de"] = Field(
        default="en",
        example="en",
        description="Idioma original de la película (código ISO 639-1).",
    )


class PredictionResponse(BaseModel):
    prediction: int = Field(
        ...,
        description="1 si se clasifica como Top Rated (vote_average >= 7.0), 0 en caso contrario.",
    )
    label: str = Field(..., description="Etiqueta legible de la clasificación.")
    probability_top_rated: float = Field(
        ...,
        description="Probabilidad estimada de pertenecer a la clase Top Rated.",
    )
    risk_level: str = Field(
        ...,
        description="Nivel de probabilidad según umbrales: Bajo (<0.30), Medio (0.30-0.69), Alto (>=0.70).",
    )
