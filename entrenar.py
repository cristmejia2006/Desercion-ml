import joblib
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent / "data" / "estudiantes.csv"
MODEL_PATH = Path(__file__).resolve().parent / "modelo" / "modelo_desercion.joblib"

if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)

    features = ["edad", "promedio", "asistencia", "cursos_jalados", "trabaja", "distancia_km"]
    target = "deserta"

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("Métricas de evaluación")
    print("---------------------")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-score: {f1_score(y_test, y_pred, zero_division=0):.4f}\n")
    print("Reporte de clasificación:\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    importancias = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    print("Importancia de características:")
    print(importancias.to_string())

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nModelo guardado en: {MODEL_PATH}")
