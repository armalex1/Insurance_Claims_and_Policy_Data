# -*- coding: utf-8 -*-
"""
APP CEI — Orquestador General de Pipeline ML y Dashboards
=========================================================
Autor: Armando José Vegas Caldera
Correos: armalex1@gmail.com | armalex1@alumnos.cei.es

Descripción:
------------
Ejecución completa del pipeline asegurador CEI:
    1️⃣ ETL → Limpieza y transformación de datos
    2️⃣ KPI → Generación de indicadores y análisis descriptivo
    3️⃣ MODEL → Entrenamiento y guardado de modelos
    4️⃣ EVALUATION → Comparación y gráficos de desempeño
    5️⃣ DASHBOARDS → Visualización interactiva CEI

Uso:
    python -m src.app
"""

from datetime import datetime
import logging
import time
import sys
from pathlib import Path

# Importación de módulos CEI
from src.etl import run_etl
from src.kpi import run_kpi
from src.model import run_model
from src.evaluation import run_evaluation
from src.dashboards import run_dashboard
from src.config import Config

# ==========================================================
# Logging Centralizado
# ==========================================================
Config.ensure_dirs()
LOG_FILE = Config.LOGS_ML / f"cei_app_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

# ==========================================================
# Función principal
# ==========================================================
def main():
    print("\n🚀 Iniciando orquestador CEI Insurance ML & BI\n")
    logging.info("=== INICIO PIPELINE CEI ===")

    start = time.time()
    modules = [
        ("ETL", run_etl),
        ("KPI", run_kpi),
        ("MODEL", run_model),
        ("EVALUATION", run_evaluation),
    ]

    for name, func in modules:
        print(f"▶ Ejecutando módulo {name}...")
        logging.info(f"▶ Ejecutando módulo {name}...")
        try:
            func()
            logging.info(f"✅ Módulo {name} completado exitosamente.")
        except Exception as e:
            logging.error(f"❌ Error en módulo {name}: {e}", exc_info=True)
            print(f"⚠️ Error en módulo {name}: {e}")
            sys.exit(1)
        print("")

    duration = round((time.time() - start) / 60, 2)
    logging.info(f"🏁 Pipeline CEI completado en {duration} minutos.")
    print(f"\n✅ Pipeline CEI ejecutado con éxito en {duration} minutos.")
    print("🌐 Lanzando Dashboard CEI...\n")
    logging.info("🌐 Lanzando Dashboard CEI...")

    # Último paso: levantar dashboard interactivo
    try:
        run_dashboard()
    except Exception as e:
        logging.error(f"❌ Error al lanzar dashboard: {e}", exc_info=True)
        print(f"⚠️ Error al iniciar dashboard: {e}")
        sys.exit(1)

    logging.info("=== FIN PIPELINE CEI ===")


# ==========================================================
# Ejecución directa
# ==========================================================
if __name__ == "__main__":
    main()
