import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "estudiantes.csv"
NUM_ESTUDIANTES = 800

if __name__ == "__main__":
    edad = np.random.randint(15, 26, size=NUM_ESTUDIANTES)
    promedio = np.round(np.random.normal(loc=7.0, scale=1.2, size=NUM_ESTUDIANTES).clip(0.0, 10.0), 2)
    asistencia = np.round(np.random.normal(loc=85.0, scale=12.0, size=NUM_ESTUDIANTES).clip(50.0, 100.0), 1)
    cursos_jalados = np.random.poisson(lam=0.8, size=NUM_ESTUDIANTES).clip(0, 5)
    trabaja = np.random.choice([0, 1], size=NUM_ESTUDIANTES, p=[0.65, 0.35])
    distancia_km = np.round(np.random.normal(loc=5.5, scale=3.8, size=NUM_ESTUDIANTES).clip(0.0, 30.0), 1)

    puntaje_riesgo = (
        (10.0 - promedio) * 0.35
        + (100.0 - asistencia) * 0.25
        + cursos_jalados * 0.20
        + trabaja * 0.10
        + (distancia_km / 30.0) * 0.10
    )

    probabilidad_desercion = 1 / (1 + np.exp(-(puntaje_riesgo - 4.0)))
    deserta = (probabilidad_desercion >= 0.50).astype(int)

    df = pd.DataFrame({
        "edad": edad,
        "promedio": promedio,
        "asistencia": asistencia,
        "cursos_jalados": cursos_jalados,
        "trabaja": trabaja,
        "distancia_km": distancia_km,
        "deserta": deserta,
    })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Dataset generado: {OUTPUT_PATH}")
    print(df.head().to_string(index=False))
    print("\nDistribución de etiquetas:")
    print(df["deserta"].value_counts(normalize=True).rename_axis('deserta').reset_index(name='proporción'))
