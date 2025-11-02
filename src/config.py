# -*- coding: utf-8 -*-
"""
==========================================================
Insurance Data - Configuración General del Proyecto
Autor: Armando José Vegas Caldera
Correos: armalex1@gmail.com | armalex1@alumnos.cei.es
Versión: 1.0 (Integración CEI Asegurador)
Fecha: 02-11-2025
----------------------------------------------------------
Define rutas base y carpetas principales utilizadas en el
pipeline ETL → KPI → MODEL → EVALUATION → DASHBOARD.
Incluye función universal para guardar figuras y estructura
de logs separada por módulo.
==========================================================
"""

from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt

# ==========================================================
# RUTAS PRINCIPALES
# ==========================================================
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

REPORT_DIR = BASE_DIR / "report"
MODELS_DIR = BASE_DIR / "models"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

# ==========================================================
# SUBCARPETAS ORGANIZADAS DE FIGURAS
# ==========================================================
FIGURES_DIR = REPORT_DIR / "figures"
FIGURES_ETL = FIGURES_DIR / "etl"
FIGURES_KPI = FIGURES_DIR / "kpi"
FIGURES_MODELS = FIGURES_DIR / "models"
FIGURES_SHAP = FIGURES_DIR / "shap"
FIGURES_MISC = FIGURES_DIR / "misc"

# ==========================================================
# LOGS ORGANIZADOS POR MÓDULO
# ==========================================================
LOGS_DIR = PROCESSED_DIR / "logs"
LOGS_ETL = LOGS_DIR / "etl"
LOGS_KPI = LOGS_DIR / "kpi"
LOGS_ML = LOGS_DIR / "ml"
LOGS_EVAL = LOGS_DIR / "evaluation"
LOGS_DASH = LOGS_DIR / "dashboard"

# ==========================================================
# CREAR TODA LA ESTRUCTURA SI NO EXISTE
# ==========================================================
for folder in [
    RAW_DIR, PROCESSED_DIR, REPORT_DIR, MODELS_DIR, NOTEBOOKS_DIR,
    FIGURES_DIR, FIGURES_ETL, FIGURES_KPI, FIGURES_MODELS, FIGURES_SHAP,
    LOGS_DIR, LOGS_ETL, LOGS_KPI, LOGS_ML, LOGS_EVAL, LOGS_DASH,
]:
    folder.mkdir(parents=True, exist_ok=True)

# ==========================================================
# PARÁMETROS GLOBALES
# ==========================================================
RANDOM_STATE = 42
DATE_FORMAT = "%Y-%m-%d"
ENCODING = "utf-8"

# ==========================================================
# RUTAS DE INTERÉS PARA EL PIPELINE ASEGURADOR
# ==========================================================
RAW_FILE = RAW_DIR / "data_synthetic.csv"
ETL_OUTPUT = PROCESSED_DIR / "insurance_etl_clean.csv"
KPI_OUTPUT = REPORT_DIR / "insurance_kpi_summary.csv"
MODEL_FEATURES = PROCESSED_DIR / "insurance_features.csv"

# ==========================================================
# FUNCIÓN UNIVERSAL PARA GUARDAR FIGURAS
# ==========================================================
def save_figure(subfolder: str, filename: str, dpi: int = 300) -> None:
    """Guarda la figura actual de matplotlib en la subcarpeta correspondiente."""
    folder_map = {
        "etl": FIGURES_ETL,
        "kpi": FIGURES_KPI,
        "model": FIGURES_MODELS,
        "models": FIGURES_MODELS,
        "shap": FIGURES_SHAP,
    }

    subfolder_lower = subfolder.lower().strip()
    target_folder = folder_map.get(subfolder_lower, FIGURES_MISC)
    target_folder.mkdir(parents=True, exist_ok=True)
    output_path = target_folder / filename

    try:
        plt.tight_layout()
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close()
        print(f"✅ Figura guardada en: {output_path}")
    except Exception as exc:
        print(f"⚠️ No se pudo guardar la figura '{filename}': {exc}")

# ==========================================================
# FUNCIÓN PARA MOSTRAR RUTAS CLAVE
# ==========================================================
def show_paths() -> None:
    """Imprime las rutas clave del proyecto asegurador."""
    print("📂 Estructura base del proyecto de seguros (CEI)")
    print("=" * 60)
    print(f"BASE_DIR:         {BASE_DIR}")
    print(f"RAW_DIR:          {RAW_DIR}")
    print(f"PROCESSED_DIR:    {PROCESSED_DIR}")
    print(f"REPORT_DIR:       {REPORT_DIR}")
    print(f"FIGURES_DIR:      {FIGURES_DIR}")
    print(f"MODELS_DIR:       {MODELS_DIR}")
    print(f"NOTEBOOKS_DIR:    {NOTEBOOKS_DIR}")
    print(f"LOGS_DIR:         {LOGS_DIR}")
    print("=" * 60)
    print(f"RAW_FILE:         {RAW_FILE}")
    print(f"ETL_OUTPUT:       {ETL_OUTPUT}")
    print(f"KPI_OUTPUT:       {KPI_OUTPUT}")
    print(f"MODEL_FEATURES:   {MODEL_FEATURES}")

# ==========================================================
# CLASE WRAPPER (COMPATIBILIDAD CON MÓDULOS CEI)
# ==========================================================

class Config:
    # ======================================================
    # VERSIONADO
    # ======================================================
    VERSION = "1.0"
    RANDOM_STATE = 42

    # ======================================================
    # RUTAS BASE
    # ======================================================
    BASE_DIR = Path(__file__).resolve().parents[1]

    DATA_RAW = BASE_DIR / "data" / "raw"
    DATA_PROCESSED = BASE_DIR / "data" / "processed"
    REPORT_DIR = BASE_DIR / "report"
    MODELS_DIR = BASE_DIR / "models"

    # ======================================================
    # ARCHIVOS PRINCIPALES
    # ======================================================
    RAW_DATA_PATH = DATA_RAW / "data_synthetic.csv"
    PROCESSED_DATA_PATH = DATA_PROCESSED / "insurance_etl_clean.csv"
    KPI_OUTPUT = REPORT_DIR / "insurance_kpi_summary.csv"

    # ======================================================
    # LOGGING PATHS
    # ======================================================
    LOGS_BASE = DATA_PROCESSED / "logs"
    LOGS_ETL = LOGS_BASE / "etl"
    LOGS_KPI = LOGS_BASE / "kpi"
    LOGS_ML = LOGS_BASE / "ml"  # 🔹 NUEVO para model.py
    LOGS_EVAL = LOGS_BASE / "eval"  # 🔹 Opcional para evaluation.py futuro

    # ======================================================
    # UTILIDADES
    # ======================================================
    @staticmethod
    def timestamp() -> str:
        """Devuelve un timestamp limpio (YYYYMMDD_HHMMSS)."""
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    @staticmethod
    def ensure_dirs():
        """Crea todas las carpetas necesarias si no existen."""
        for path in [
            Config.DATA_RAW,
            Config.DATA_PROCESSED,
            Config.REPORT_DIR,
            Config.MODELS_DIR,
            Config.LOGS_ETL,
            Config.LOGS_KPI,
            Config.LOGS_ML,
            Config.LOGS_EVAL,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def SAVE_FIGURE(folder: str, filename: str):
        """Guarda figuras en report/figures/<folder>/ con timestamp."""
        figures_path = Config.REPORT_DIR / "figures" / folder
        figures_path.mkdir(parents=True, exist_ok=True)
        import matplotlib.pyplot as plt
        plt.savefig(figures_path / filename, bbox_inches="tight", dpi=300)
        plt.close()


if __name__ == "__main__":
    show_paths()
