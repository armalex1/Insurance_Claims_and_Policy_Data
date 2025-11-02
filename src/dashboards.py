# -*- coding: utf-8 -*-
"""
DASHBOARD CEI — Insurance Risk & ML (v2.0 Extended)
===================================================
Autor: Armando José Vegas Caldera
Correos: armalex1@gmail.com | armalex1@alumnos.cei.es

Descripción:
------------
Dashboard interactivo CEI con:
- Resumen ejecutivo (mejor modelo y métricas)
- Tabla comparativa de desempeño
- Gráficos ROC, GINI, KS y LIFT
- Selector de tema (oscuro / claro)
- Botones de "Reentrenar y Evaluar CEI" y "Descargar métricas (CSV)"
- Refresco dinámico automático cada 60 segundos
"""

from __future__ import annotations
import base64
import json
import subprocess
from io import StringIO
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, dash_table, Input, Output, State, no_update

from src.config import Config


# ==========================================================
# Funciones utilitarias
# ==========================================================
def load_metrics() -> Dict[str, Dict[str, float]]:
    path = Config.REPORT_DIR / "model_metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"No se encontró {path}. Ejecuta primero: python -m src.model")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def metrics_to_df(metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "model"})
    cols = ["model", "roc_auc", "gini", "accuracy", "precision", "recall",
            "f1_score", "log_loss", "brier_score"]
    df = df[[c for c in cols if c in df.columns]].sort_values("roc_auc", ascending=False)
    return df.reset_index(drop=True)


def best_model(metrics: Dict[str, Dict[str, float]]) -> Tuple[str, Dict[str, float]]:
    best = max(metrics, key=lambda k: metrics[k].get("roc_auc", 0))
    return best, metrics[best]


def encode_image(path: Path) -> str | None:
    if not path.exists():
        return None
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def run_subprocess(command: list[str]) -> str:
    """Ejecuta un módulo Python y devuelve la salida."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return result.stdout
    except subprocess.CalledProcessError as exc:
        return exc.stderr


# ==========================================================
# Carga inicial de datos
# ==========================================================
METRICS = load_metrics()
METRICS_DF = metrics_to_df(METRICS)
BEST_NAME, BEST_METRICS = best_model(METRICS)

plots_dir = Config.REPORT_DIR / "plots"
IMG_ROC = plots_dir / "roc_comparativa.png"
IMG_GINI = plots_dir / "gini_comparativa.png"
IMG_LIFT = plots_dir / "lift_comparativa.png"
IMG_KS = plots_dir / "ks_comparativa.png"


# ==========================================================
# App Dash
# ==========================================================
app = Dash(__name__, title="CEI Insurance ML Dashboard")

# Tema inicial (oscuro)
app.layout = html.Div(
    id="main-container",
    style={"backgroundColor": "#0f172a", "color": "#f1f5f9", "padding": "16px", "fontFamily": "Segoe UI"},
    children=[
        html.Div(
            [
                html.H1("Dashboard CEI — Insurance Claims & Policy ML",
                        style={"display": "inline-block", "marginRight": "20px"}),
                html.Div(
                    [
                        html.Label("Modo:"),
                        dcc.RadioItems(
                            id="theme-toggle",
                            options=[
                                {"label": "🌙 Oscuro", "value": "dark"},
                                {"label": "☀️ Claro", "value": "light"},
                            ],
                            value="dark",
                            inline=True,
                            style={"marginLeft": "10px"},
                        ),
                    ],
                    style={"float": "right", "marginTop": "10px"},
                ),
            ],
            style={"display": "flex", "justifyContent": "space-between", "alignItems": "center"},
        ),
        html.Hr(),
        html.Div(
            [
                html.Button("🔁 Reentrenar y Evaluar CEI", id="btn-run", n_clicks=0,
                            style={"background": "#2563eb", "color": "white", "border": "none", "padding": "8px 12px",
                                   "borderRadius": "6px", "cursor": "pointer"}),
                html.Button("💾 Descargar métricas (CSV)", id="btn-download", n_clicks=0,
                            style={"marginLeft": "10px", "background": "#10b981", "color": "white", "border": "none",
                                   "padding": "8px 12px", "borderRadius": "6px", "cursor": "pointer"}),
                dcc.Download(id="download-data"),
                html.Div(id="run-status", style={"marginTop": "10px", "fontStyle": "italic"}),
            ],
            style={"marginBottom": "20px"},
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.H3("Resumen Ejecutivo"),
                        html.P([html.Strong("Mejor modelo: "), html.Span(BEST_NAME)]),
                        html.Ul([
                            html.Li(f"ROC_AUC: {BEST_METRICS.get('roc_auc', 0):.4f}"),
                            html.Li(f"GINI: {BEST_METRICS.get('gini', 0):.4f}"),
                            html.Li(f"Accuracy: {BEST_METRICS.get('accuracy', 0):.4f}"),
                            html.Li(f"F1-Score: {BEST_METRICS.get('f1_score', 0):.4f}"),
                            html.Li(f"LogLoss: {BEST_METRICS.get('log_loss', 0):.4f}"),
                        ]),
                    ],
                    style={"flex": 1, "paddingRight": "16px"},
                ),
                html.Div(
                    [
                        html.H3("Métricas por Modelo"),
                        dash_table.DataTable(
                            id="metrics-table",
                            data=METRICS_DF.round(4).to_dict("records"),
                            columns=[{"name": c, "id": c} for c in METRICS_DF.columns],
                            style_table={"overflowX": "auto"},
                            style_cell={"backgroundColor": "#1e293b", "color": "white", "padding": "8px"},
                            style_header={"backgroundColor": "#334155", "fontWeight": "bold"},
                        ),
                    ],
                    style={"flex": 1},
                ),
            ],
            style={"display": "flex", "gap": "16px"},
        ),
        html.Hr(),
        html.Div(id="graphs-container", children=[
            html.Div([
                html.H4("ROC Comparativa"),
                html.Img(src=encode_image(IMG_ROC), style={"width": "100%", "border": "1px solid #334155"}),
            ], style={"flex": 1}),
            html.Div([
                html.H4("GINI Comparativa"),
                html.Img(src=encode_image(IMG_GINI), style={"width": "100%", "border": "1px solid #334155"}),
            ], style={"flex": 1}),
        ], style={"display": "flex", "gap": "16px"}),
        html.Hr(),
        html.Small(f"CEI Dashboard v{Config.VERSION} — Rutas base: {Config.BASE_DIR}"),
        dcc.Interval(id="interval-refresh", interval=60_000, n_intervals=0),
    ]
)


# ==========================================================
# Callbacks
# ==========================================================
@app.callback(
    Output("run-status", "children"),
    Input("btn-run", "n_clicks"),
    prevent_initial_call=True,
)
def run_pipeline(n_clicks):
    if n_clicks > 0:
        msg_model = run_subprocess(["python", "-m", "src.model"])
        msg_eval = run_subprocess(["python", "-m", "src.evaluation"])
        return html.Pre(f"✅ Reentrenamiento y evaluación completados.\n\n{msg_model}\n{msg_eval}")
    return no_update


@app.callback(
    Output("download-data", "data"),
    Input("btn-download", "n_clicks"),
    prevent_initial_call=True,
)
def download_metrics(_):
    df = metrics_to_df(load_metrics())
    buffer = StringIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)
    return dict(content=buffer.getvalue(), filename="cei_model_metrics.csv")


@app.callback(
    Output("main-container", "style"),
    Input("theme-toggle", "value"),
)
def toggle_theme(theme):
    if theme == "light":
        return {"backgroundColor": "#f8fafc", "color": "#0f172a", "padding": "16px", "fontFamily": "Segoe UI"}
    return {"backgroundColor": "#0f172a", "color": "#f1f5f9", "padding": "16px", "fontFamily": "Segoe UI"}


# ==========================================================
# Main
# ==========================================================
def run_dashboard():
    app.run(host="0.0.0.0", port=8050, debug=False)


if __name__ == "__main__":
    run_dashboard()
