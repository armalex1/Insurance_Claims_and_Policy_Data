# -*- coding: utf-8 -*-
"""
==========================================================
KPI Asegurador - Versión 1.0 (CEI)
Autor: Armando José Vegas Caldera
Correos: armalex1@gmail.com | armalex1@alumnos.cei.es
----------------------------------------------------------
Calcula métricas clave (KPIs) de negocio y segmentadas
a partir del dataset limpio del ETL.
- Frecuencia y severidad de siniestros
- KPIs por perfil de riesgo y score crediticio
- Exporta resultados en formato CSV y JSON
----------------------------------------------------------
Compatible con config.py v1.0
==========================================================
"""

import json
import logging
import pandas as pd
from datetime import datetime
from src.config import Config


# ==========================================================
# CONFIGURACIÓN DE LOGGING
# ==========================================================
LOG_FILE = Config.LOGS_KPI / f"kpi_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
Config.LOGS_KPI.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ==========================================================
# FUNCIONES DE CÁLCULO DE KPI
# ==========================================================
def calculate_global_kpis(df: pd.DataFrame) -> dict:
    """Calcula KPIs globales del portafolio."""
    logger.info("Calculando KPIs globales...")

    kpis = {
        "total_policies": int(len(df)),
        "total_claims": int(df["claim_flag"].sum()) if "claim_flag" in df.columns else None,
        "claim_rate": round(df["claim_flag"].mean(), 4) if "claim_flag" in df.columns else None,
        "avg_premium": round(df["Premium Amount"].mean(), 2) if "Premium Amount" in df.columns else None,
        "avg_coverage": round(df["Coverage Amount"].mean(), 2) if "Coverage Amount" in df.columns else None,
        "avg_deductible": round(df["Deductible"].mean(), 2) if "Deductible" in df.columns else None,
    }

    logger.info("✅ KPIs globales calculados correctamente.")
    return kpis


def calculate_segmented_kpis(df: pd.DataFrame, segment_col: str) -> pd.DataFrame:
    """Calcula KPIs segmentados (por columna categórica)."""
    if segment_col not in df.columns:
        logger.warning(f"⚠️ Columna {segment_col} no encontrada, se omite.")
        return pd.DataFrame()

    logger.info(f"Calculando KPIs segmentados por {segment_col}...")
    seg = (
        df.groupby(segment_col)
        .agg(
            total_policies=("claim_flag", "count"),
            total_claims=("claim_flag", "sum"),
            claim_rate=("claim_flag", "mean"),
            avg_premium=("Premium Amount", "mean"),
            avg_coverage=("Coverage Amount", "mean"),
            avg_deductible=("Deductible", "mean"),
        )
        .reset_index()
    )
    seg["claim_rate"] = seg["claim_rate"].round(4)
    seg["avg_premium"] = seg["avg_premium"].round(2)
    seg["avg_coverage"] = seg["avg_coverage"].round(2)
    seg["avg_deductible"] = seg["avg_deductible"].round(2)

    logger.info(f"✅ KPI segmentado calculado: {segment_col}")
    return seg


# ==========================================================
# FUNCIONES DE GUARDADO
# ==========================================================
def save_kpis_csv(global_kpis: dict, seg_kpis: dict):
    """Guarda los KPIs en archivos CSV y JSON."""
    output_csv = Config.KPI_OUTPUT
    output_json = output_csv.with_suffix(".json")

    # Convertir numpy.int64 a int antes de serializar
    kpis_to_save = {
        "global": {k: int(v) if isinstance(v, (pd.Int64Dtype.type, int)) else v for k, v in global_kpis.items()},
        "segments": {k: v.to_dict(orient="records") for k, v in seg_kpis.items() if not v.empty},
    }

    try:
        # Guardar CSV (segmentos concatenados)
        combined_df = pd.concat(seg_kpis.values(), keys=seg_kpis.keys())
        combined_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
        logger.info(f"📊 Archivo CSV generado: {output_csv}")

        # Guardar JSON (estructura jerárquica)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(kpis_to_save, f, indent=4, ensure_ascii=False)
        logger.info(f"📁 Archivo JSON generado: {output_json}")

    except Exception as e:
        logger.error(f"❌ Error al guardar KPIs: {e}")
        raise


# ==========================================================
# PIPELINE PRINCIPAL KPI
# ==========================================================
def run_kpi():
    logger.info(f"=== Inicio del proceso KPI Asegurador (v1.1) ===")

    try:
        df = pd.read_csv(Config.PROCESSED_DATA_PATH)
        logger.info(f"✅ Dataset limpio cargado desde: {Config.PROCESSED_DATA_PATH}")
        logger.info(f"Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")

        # Global KPIs
        global_kpis = calculate_global_kpis(df)

        # Segmented KPIs
        segment_cols = [col for col in ["Risk Profile", "credit_risk_bin", "Policy Type"] if col in df.columns]
        seg_kpis = {col: calculate_segmented_kpis(df, col) for col in segment_cols}

        save_kpis_csv(global_kpis, seg_kpis)

        logger.info("✅ Proceso KPI completado exitosamente.")
    except Exception as e:
        logger.exception(f"❌ Error durante el proceso KPI: {e}")
        raise
    finally:
        logger.info("=== Fin del proceso KPI ===")


if __name__ == "__main__":
    run_kpi()
