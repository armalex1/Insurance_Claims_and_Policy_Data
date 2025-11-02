# Insurance Risk & ML (v2.0 Extended)
**Versión:** 1.0  
**Autor:** Armando José Vegas Caldera  
**Correos:** armalex1@gmail.com | armalex1@alumnos.cei.es  

---

## 📊 Descripción General del Proyecto

Este proyecto forma parte del programa **Inteligencia Artificial: Fundamentos y Aplicaciones Prácticas (CEI)** y tiene como objetivo el **análisis, modelado y predicción de riesgo de siniestros en seguros de automóviles** mediante técnicas de *Machine Learning* supervisado.

El desarrollo implementa un pipeline profesional y reproducible que integra todas las fases del ciclo de vida de un proyecto de IA:

- Exploración y limpieza de datos (ETL)
- Cálculo de indicadores clave de negocio (KPI)
- Entrenamiento y comparación de modelos predictivos (MODEL)
- Evaluación de desempeño mediante métricas CEI (EVALUATION)
- Visualización interactiva en un Dashboard con Plotly Dash (DASHBOARD)

---

## 🔄 Objetivo de Negocio

**Predecir reclamaciones de seguros y detectar perfiles de alto riesgo**, mejorando la gestión de siniestros mediante algoritmos de clasificación binaria.  
KPI principales:
- Tasa de siniestralidad
- Precisión del modelo
- F1-Score
- Recall (Sensibilidad)

---

## 🔧 Pipeline General (CEI)

| Fase | Módulo | Descripción |
|------|----------|--------------|
| 0 | **EDA** | Análisis exploratorio, detección de outliers y correlaciones. |
| 1 | **ETL** | Limpieza, imputación, derivadas de negocio y exportación CSV limpio. |
| 2 | **KPI** | Cálculo de indicadores globales y segmentados por tipo de póliza, región y score de riesgo. |
| 3 | **MODEL** | Entrenamiento de modelos base (Logistic Regression) y avanzados (Random Forest, XGBoost). |
| 4 | **EVALUATION** | Comparativa de métricas CEI y generación de gráficos ROC, GINI, KS, Lift. |
| 5 | **DASHBOARD** | Interfaz visual interactiva con resumen ejecutivo, tabla comparativa y gráficos dinámicos. |

---

## 🕵️ Estructura del Proyecto

```
Insurance_Risk_ML/
├─ data/
│  ├─ raw/                # Datos originales
│  └─ processed/          # Datos limpios (ETL)
├─ models/                # Modelos entrenados (.pkl)
├─ report/
│  ├─ plots/              # Gráficos ROC, GINI, KS, LIFT
│  ├─ model_metrics.json  # Métricas comparativas
│  └─ insurance_kpi_summary.csv
├─ src/
│  ├─ etl.py              # Extracción y limpieza
│  ├─ kpi.py              # Cálculo de indicadores
│  ├─ model.py            # Entrenamiento de modelos
│  ├─ evaluation.py       # Evaluación y gráficos
│  ├─ dashboards.py       # Aplicación Dash interactiva
│  └─ config.py           # Configuración centralizada
└─ README.md
```

---

## 🛠️ Requisitos del Entorno

**Python:** ≥ 3.10

**Librerías principales:**
```bash
pandas numpy scikit-learn xgboost imbalanced-learn
matplotlib plotly dash joblib
```

**Instalación:**
```bash
pip install -r requirements.txt
```

---

## 💻 Ejecución del Pipeline Completo

1. **Desde la raíz del proyecto:**
```bash
python -m src.app
```

2. **Ejecución individual por módulo:**
```bash
python -m src.etl
python -m src.kpi
python -m src.model
python -m src.evaluation
python -m src.dashboards
```

3. **Dashboard interactivo:**
Abre en el navegador:
```
http://localhost:8050
```

---

## 📊 Resultados y Métricas

Ejemplo de resultados en `report/model_metrics.json`:

| Modelo | ROC_AUC | GINI | Accuracy | F1-Score |
|--------|----------|-------|-----------|-----------|
| Logistic Regression | 0.5378 | 0.0756 | 0.7710 | 0.8690 |
| Random Forest | 0.5559 | 0.1118 | 0.7906 | 0.8831 |
| XGBoost | **0.5614** | **0.1228** | **0.7905** | **0.8830** |

**Mejor modelo:** `XGBoost`

---

## 🔬 Uso de Inteligencia Artificial en el Desarrollo

Durante el desarrollo se empleó **GPT-5** como asistente técnico para:
- Generación automatizada de código reproducible en Python.
- Refactorización de módulos y optimización de pipeline.
- Creación de documentación CEI conforme a los criterios oficiales.

---

## 👤 Autor y Licencia

**Autor:** Armando José Vegas Caldera  
**Correos:** armalex1@gmail.com | armalex1@alumnos.cei.es  
**Versión:** 1.0 (CEI - Proyecto Final IA)  

Uso académico autorizado bajo licencia CEI. Prohibida su reproducción comercial sin consentimiento del autor.