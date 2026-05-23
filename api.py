import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = "modelo/modelo_desercion.joblib"

app = FastAPI(
    title="API de Predicción de Deserción",
    description="Servicio REST para predecir la probabilidad de deserción estudiantil.",
    version="1.0.0",
)

model = joblib.load(MODEL_PATH)


class EstudianteRequest(BaseModel):
    edad: int = Field(..., ge=10, le=80, description="Edad del estudiante")
    promedio: float = Field(..., ge=0.0, le=10.0, description="Promedio académico")
    asistencia: float = Field(..., ge=0.0, le=100.0, description="Porcentaje de asistencia")
    cursos_jalados: int = Field(..., ge=0, le=10, description="Número de cursos jalados")
    trabaja: int = Field(..., ge=0, le=1, description="0 si no trabaja, 1 si trabaja")
    distancia_km: float = Field(..., ge=0.0, le=100.0, description="Distancia en kilómetros a la escuela")


class PrediccionResponse(BaseModel):
    deserta: bool
    probabilidad_desercion: float
    nivel_riesgo: str


def evaluar_riesgo(probabilidad: float) -> str:
    if probabilidad >= 0.70:
        return "ALTO"
    if probabilidad >= 0.40:
        return "MEDIO"
    return "BAJO"


@app.get("/", summary="Información de la API")
def root():
    return {
        "mensaje": "API de predicción de deserción. Use /predict para obtener una predicción.",
        "ruta_predict": "/predict",
    }


@app.post("/predict", response_model=PrediccionResponse, summary="Predecir deserción")
def predecir(estudiante: EstudianteRequest):
    features = [
        estudiante.edad,
        estudiante.promedio,
        estudiante.asistencia,
        estudiante.cursos_jalados,
        estudiante.trabaja,
        estudiante.distancia_km,
    ]

    probabilidad = float(model.predict_proba([features])[0][1])
    respuesta = {
        "deserta": probabilidad >= 0.50,
        "probabilidad_desercion": round(probabilidad, 4),
        "nivel_riesgo": evaluar_riesgo(probabilidad),
    }
    return respuesta
