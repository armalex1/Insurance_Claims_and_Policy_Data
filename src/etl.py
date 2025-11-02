# -*- coding: utf-8 -*-
"""
ETL Asegurador CEI — Versión 1.2
================================
Autor: Armando José Vegas Caldera
Correos: armalex1@gmail.com | armalex1@alumnos.cei.es

Descripción:
------------
Módulo ETL (Extract, Transform, Load) del proyecto asegurador CEI.
Incluye:
    1. Extracción de datos desde la ruta RAW definida en config.py.
    2. Limpieza avanzada (sin duplicados ni NaN en ninguna columna).
    3. Imputación numérica (mediana) y categórica ("Desconocido").
    4. Derivación de variables de negocio.
    5. Guardado del dataset limpio y log completo del proceso.
"""

from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
import logging

try:
    import src.config as CONFIG
except Exception as exc:
    raise ImportError(f"Error al importar config.py: {exc}")

# -------------------------------------------------------------------------
# Configuración de logging
# -------------------------------------------------------------------------
LOGS_DIR = Path(CONFIG.PROCESSED_DIR) / "logs" / "etl"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

log_filename = LOGS_DIR / f"etl_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    filename=log_filename,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# -------------------------------------------------------------------------
# Función: extract_data
# -------------------------------------------------------------------------
def extract_data() -> pd.DataFrame:
    """Carga el dataset bruto definido en config.py."""
    raw_path = Path(CONFIG.RAW_FILE)
    if not raw_path.exists():
        logging.error(f"Archivo RAW no encontrado en {raw_path}")
        raise FileNotFoundError(f"Archivo no encontrado: {raw_path}")

    df = pd.read_csv(raw_path)
    logging.info(f"Datos cargados desde {raw_path} | Filas: {len(df)}, Columnas: {len(df.columns)}")
    return df

# -------------------------------------------------------------------------
# Función: transform_data
# -------------------------------------------------------------------------
def transform_data(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza e imputación total de nulos + derivadas de negocio."""
    wrk = df.copy()
    wrk.columns = [col.strip().title() for col in wrk.columns]

    # Eliminar duplicados
    before = len(wrk)
    wrk = wrk.drop_duplicates()
    logging.info(f"Duplicados eliminados: {before - len(wrk)}")

    # === Imputación general de nulos (pre-derivadas) ===
    num_cols = wrk.select_dtypes(include=["number"]).columns
    obj_cols = wrk.select_dtypes(include=["object"]).columns

    num_imputed, obj_imputed = [], []

    for col in num_cols:
        if wrk[col].isna().any():
            wrk[col] = wrk[col].fillna(wrk[col].median())
            num_imputed.append(col)

    for col in obj_cols:
        if wrk[col].isna().any():
            wrk[col] = wrk[col].fillna("Desconocido")
            obj_imputed.append(col)

    logging.info(f"Imputación inicial → Numéricas: {num_imputed} | Categóricas: {obj_imputed}")

    # === Derivadas de negocio ===
    if "Claim History" in wrk.columns:
        wrk["claim_flag"] = (wrk["Claim History"].fillna(0) > 0).astype(int)

    if {"Coverage Amount", "Premium Amount"}.issubset(wrk.columns):
        wrk["coverage_premium_ratio"] = (
            wrk["Coverage Amount"] / wrk["Premium Amount"].replace(0, np.nan)
        )

    if {"Deductible", "Coverage Amount"}.issubset(wrk.columns):
        wrk["deductible_ratio"] = (
            wrk["Deductible"] / wrk["Coverage Amount"].replace(0, np.nan)
        )

    if "Credit Score" in wrk.columns:
        wrk["credit_risk_bin"] = pd.cut(
            wrk["Credit Score"],
            bins=[-np.inf, 579, 669, 739, 799, np.inf],
            labels=["Muy Bajo", "Bajo", "Medio", "Alto", "Muy Alto"],
        )

    if {"Policy Start Date", "Policy Renewal Date"}.issubset(wrk.columns):
        wrk["Policy Start Date"] = pd.to_datetime(wrk["Policy Start Date"], errors="coerce")
        wrk["Policy Renewal Date"] = pd.to_datetime(wrk["Policy Renewal Date"], errors="coerce")
        wrk["policy_duration_days"] = (
            wrk["Policy Renewal Date"] - wrk["Policy Start Date"]
        ).dt.days

    # === Imputación final de nulos (post-derivadas) ===
    missing_report = wrk.isna().sum()
    cols_with_nan = missing_report[missing_report > 0].index.tolist()

    if cols_with_nan:
        logging.warning(f"⚠️ Nulos residuales detectados: {cols_with_nan}")
        for col in cols_with_nan:
            if wrk[col].dtype.kind in "biufc":
                wrk[col] = wrk[col].fillna(wrk[col].median())
            else:
                wrk[col] = wrk[col].fillna("Desconocido")
        logging.info("✅ Imputación final completada, sin valores nulos restantes.")
    else:
        logging.info("✅ No se detectaron nulos residuales tras derivadas.")

    # Verificación total
    assert not wrk.isna().any().any(), "Aún existen valores NaN tras imputación."
    logging.info(f"Transformaciones completas | Filas: {len(wrk)}, Columnas: {len(wrk.columns)}")
    return wrk

# -------------------------------------------------------------------------
# Función: load_data
# -------------------------------------------------------------------------
def load_data(df: pd.DataFrame) -> Path:
    """Guarda el DataFrame limpio en la ruta procesada."""
    output_path = Path(CONFIG.ETL_OUTPUT)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logging.info(f"✅ Dataset limpio guardado en {output_path}")
    return output_path

# -------------------------------------------------------------------------
# Función principal
# -------------------------------------------------------------------------
def run_etl() -> pd.DataFrame:
    """Ejecución completa del proceso ETL."""
    logging.info("===== INICIO DEL PROCESO ETL ASEGURADOR CEI =====")

    df_raw = extract_data()
    df_clean = transform_data(df_raw)
    output_path = load_data(df_clean)

    logging.info(f"ETL completado con éxito → Archivo generado: {output_path}")
    logging.info("===== FIN DEL PROCESO ETL =====")
    return df_clean

# -------------------------------------------------------------------------
# Ejecución directa
# -------------------------------------------------------------------------
if __name__ == "__main__":
    run_etl()
