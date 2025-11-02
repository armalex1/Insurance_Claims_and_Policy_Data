# -*- coding: utf-8 -*-
"""
MODEL Asegurador CEI — Versión 1.0
===================================
Autor: Armando José Vegas Caldera
Correos: armalex1@gmail.com | armalex1@alumnos.cei.es

Descripción:
------------
Módulo de modelado del pipeline asegurador CEI:
    - Carga el dataset limpio generado por ETL.
    - Separa variables predictoras y target.
    - Escala variables numéricas.
    - Entrena Logistic Regression, Random Forest y XGBoost.
    - Calcula métricas CEI (accuracy, precision, recall, f1, roc_auc, log_loss, brier, gini).
    - Guarda los modelos entrenados y el resumen de métricas.
"""

from pathlib import Path
import json
import logging
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    brier_score_loss,
)
from xgboost import XGBClassifier
from src.config import Config
from imblearn.over_sampling import SMOTE



# ==========================================================
# Configuración de Logging (Archivo + Consola)
# ==========================================================
Config.ensure_dirs()
LOG_FILE = Config.LOGS_ML / f"model_run_{Config.timestamp()}.log"

# Crear logger principal
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Formato unificado CEI
formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
)

# Handler para archivo
file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
file_handler.setFormatter(formatter)

# Handler para consola
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)

# Evitar duplicados
if not logger.handlers:
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

logging.info(f"📁 Logging inicializado — Archivo: {LOG_FILE}")


# ==========================================================
# Funciones auxiliares
# ==========================================================
def calculate_metrics(y_true, y_pred, y_prob):
    """Calcula métricas extendidas CEI."""
    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1_score": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
        "log_loss": round(log_loss(y_true, y_prob), 4),
        "brier_score": round(brier_score_loss(y_true, y_prob), 4),
    }
    metrics["gini"] = round(2 * metrics["roc_auc"] - 1, 4)
    return metrics


def save_model(model, model_name):
    """Guarda un modelo entrenado en la carpeta /models."""
    output_path = Config.MODELS_DIR / f"{model_name}.pkl"
    joblib.dump(model, output_path)
    logging.info(f"💾 Modelo guardado: {output_path}")
    return output_path


def save_metrics(all_metrics):
    """Guarda todas las métricas en formato JSON."""
    output_path = Config.REPORT_DIR / "model_metrics.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=4, ensure_ascii=False)
    logging.info(f"📊 Métricas guardadas en: {output_path}")


# ==========================================================
# Función principal
# ==========================================================
def run_model():
    logging.info(f"=== Inicio del proceso de Modelado Asegurador (v{Config.VERSION}) ===")

    # ------------------------------------------------------
    # 1. Carga del dataset limpio
    # ------------------------------------------------------
    df_path = Path(Config.PROCESSED_DATA_PATH)
    if not df_path.exists():
        raise FileNotFoundError(f"❌ No se encontró el dataset limpio en {df_path}")

    df = pd.read_csv(df_path)
    logging.info(f"✅ Dataset cargado: {df_path}")
    logging.info(f"Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")

    # ------------------------------------------------------
    # 2. Preparación de datos
    # ------------------------------------------------------
    target_candidates = ["claim_flag", "Claim History"]
    target_col = next((col for col in target_candidates if col in df.columns), None)

    if not target_col:
        raise ValueError("No se encontró columna objetivo ('claim_flag' o 'Claim History').")

    X = df.drop(columns=[target_col])
    y = (df[target_col] > 0).astype(int)

    # Eliminar posibles variables con fuga de información
    leakage_cols = [
        "Claim History",
        "claim_flag",
        "coverage_premium_ratio",
        "deductible_ratio",
        "policy_duration_days",
    ]
    X = X.drop(columns=[c for c in leakage_cols if c in X.columns], errors="ignore")

    # Variables categóricas → dummies
    X = pd.get_dummies(X, drop_first=True)

    # Escalado de numéricas
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # División Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=Config.RANDOM_STATE, stratify=y
    )
    logging.info(f"Datos divididos: {len(X_train)} train / {len(X_test)} test")

    # ------------------------------------------------------
    # 3. Entrenamiento de modelos
    # ------------------------------------------------------
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=5000,
            solver="lbfgs",
            C=0.7,
            tol=1e-5,
            n_jobs=-1,
            random_state=Config.RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=Config.RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            gamma=0.1,
            random_state=Config.RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        ),
    }

    all_metrics = {}

    for name, model in models.items():
        try:
            logging.info(f"⚙️ Entrenando modelo: {name} ...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            metrics = calculate_metrics(y_test, y_pred, y_prob)
            all_metrics[name] = metrics

            save_model(model, name)
            logging.info(f"✅ Modelo {name} completado. Métricas: {metrics}")

        except Exception as exc:
            logging.error(f"❌ Error en el modelo {name}: {exc}", exc_info=True)

    # ------------------------------------------------------
    # 4. Guardar resultados y comparativa
    # ------------------------------------------------------
    if all_metrics:
        save_metrics(all_metrics)
        logging.info("📈 Comparativa de desempeño CEI (Top modelos):")
        for model_name, metrics in sorted(all_metrics.items(), key=lambda x: x[1]["roc_auc"], reverse=True):
            logging.info(f" - {model_name}: ROC_AUC={metrics['roc_auc']:.4f}, GINI={metrics['gini']:.4f}")
        logging.info("🏁 Proceso de modelado finalizado exitosamente.")
    else:
        logging.warning("⚠️ No se generaron métricas de modelos.")

    logging.info(f"=== Fin del proceso Model (v{Config.VERSION}) ===")


# ==========================================================
# Ejecución directa
# ==========================================================
if __name__ == "__main__":
    run_model()
