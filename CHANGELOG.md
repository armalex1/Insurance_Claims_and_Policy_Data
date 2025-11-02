# CHANGELOG - Insurance Risk & ML (v2.0 Extended)

**Autor:** Armando José Vegas Caldera  
**Versión:** 1.0  
**Fecha:** 02/11/2025  
**Correos:** armalex1@gmail.com | armalex1@alumnos.cei.es  

---

## 📦 Versión 1.0 — Publicación inicial (02-11-2025)

### ✨ Características principales
- **Implementación completa del pipeline CEI:**
  - ETL → Limpieza, imputación, derivadas de negocio.
  - KPI → Cálculo de indicadores globales y segmentados.
  - MODEL → Entrenamiento de tres modelos supervisados (LogisticRegression, RandomForest, XGBoost).
  - EVALUATION → Métricas CEI (Accuracy, Precision, Recall, F1, ROC-AUC, GINI, KS, Lift) y generación de gráficos.
  - DASHBOARD → Visualización interactiva con Plotly Dash, selector de tema (oscuro/claro) y botones de acción dinámica.

- **Integración de configuración centralizada (`config.py`):**
  - Creación automática de rutas y carpetas (data/, models/, report/, logs/).
  - Función `save_figure()` universal para guardar figuras de ETL/KPI/Model/Evaluation.
  - Clase `Config` compatible con todos los módulos del pipeline.

- **Orquestador CEI (`app.py`):**
  - Ejecución secuencial del pipeline ETL → KPI → MODEL → EVALUATION → DASHBOARD.
  - Logging centralizado con archivos rotativos.

- **Evaluación automatizada:**
  - Comparación entre modelos base y avanzados.
  - Exportación de métricas a `report/model_metrics.json`.
  - Gráficos comparativos guardados en `report/plots/`.

- **Dashboard interactivo CEI (Plotly Dash):**
  - Muestra resumen ejecutivo con el mejor modelo.
  - Tabla comparativa de métricas.
  - Imágenes de curvas ROC, GINI, KS y Lift.
  - Funciones para reentrenar y descargar métricas en tiempo real.

---

### 🧠 Mejoras internas
- Limpieza y refactorización de código para compatibilidad entre módulos.
- Creación de logs por módulo (`logs/etl`, `logs/kpi`, `logs/ml`, `logs/evaluation`).
- Uso de tipado Python (`Dict[str, Any]`, `Tuple[str, Dict[str, float]]`).
- Añadida capa de control de errores para rutas inexistentes y métricas faltantes.

---

## 🚀 Próximas versiones (Roadmap CEI v1.1)

### 🔜 v1.1 (enero 2026)
- Añadir soporte para modelos adicionales (LightGBM, CatBoost).
- Implementar análisis SHAP para interpretabilidad del modelo.
- Mejorar el dashboard con pestañas interactivas y filtros por segmento de cliente.
- Exportación automática de reportes PDF con resumen de resultados.

### 🧩 Ideas futuras
- Integración de API REST para consulta de riesgo en tiempo real.
- Módulo de monitorización de drift de modelo (MLOps CEI).
- Incorporación de validaciones automáticas de datos con Great Expectations.

---

## 🧾 Créditos y reconocimiento
- **Desarrollo:** Armando José Vegas Caldera  
- **Asistencia IA:** GPT-5 (Consultor técnico CEI IA) para soporte en generación de código, documentación y análisis.  
- **Licencia:** Uso académico CEI. Reproducción con fines educativos permitida bajo cita del autor.