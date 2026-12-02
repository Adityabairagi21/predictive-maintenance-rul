"""Plotly figures (serialised to JSON, rendered with Plotly.js) in the application's visual language."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config as C

INK, GREY, STONE, GRID = "#202321", "#85847D", "#E6E2D9", "#EFECE5"
FOREST, BRASS = "#243D35", "#AD9161"
STATUS = {"CRITICAL": "#963F43", "WARNING": "#B18443", "NORMAL": "#66816B"}
MODEL_COLORS = {"Random Forest": "#66816B", "XGBoost": "#AD9161", "CNN-LSTM": "#243D35", "GRU": "#A9A79F"}


def _layout(fig: go.Figure, height=320, **kw) -> str:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=INK),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=STONE, font=dict(family="Inter", color=INK)),
        legend=dict(orientation="h", y=1.08, x=0, font=dict(size=11, color=GREY)))
    fig.update_layout(**kw)
    fig.update_xaxes(gridcolor=GRID, linecolor=STONE, zeroline=False, tickfont=dict(color=GREY), title_font=dict(color=GREY, size=11))
    fig.update_yaxes(gridcolor=GRID, linecolor=STONE, zeroline=False, tickfont=dict(color=GREY), title_font=dict(color=GREY, size=11))
    return fig.to_json()


def _threshold_lines(fig, crit, warn, axis="y"):
    for v, col, label in [(crit, STATUS["CRITICAL"], "critical"), (warn, STATUS["WARNING"], "warning")]:
        kw = dict(line=dict(color=col, width=1, dash="dot"), annotation_text=f"{label} ≤ {v:g}",
                  annotation_font=dict(size=10, color=col), annotation_position="top left",
                  annotation_bgcolor="rgba(255,255,255,0.85)")
        (fig.add_hline if axis == "y" else fig.add_vline)(v, **kw)


def fleet_bar(fleet: pd.DataFrame, crit, warn, height=320) -> str:
    f = fleet.sort_values("predicted_rul")
    fig = go.Figure(go.Bar(x=[f"E{e}" for e in f.engine_id], y=f.predicted_rul,
                           marker_color=[STATUS[s] for s in f.health_status], marker_line_width=0,
                           customdata=np.stack([f.cycle, f.health_status], axis=1),
                           hovertemplate="Engine %{x}<br>Predicted RUL %{y:.1f} cycles<br>Last cycle %{customdata[0]}<br>%{customdata[1]}<extra></extra>"))
    _threshold_lines(fig, crit, warn)
    return _layout(fig, height, bargap=0.25, yaxis_title="predicted RUL (cycles)")


def health_donut(fleet: pd.DataFrame, height=260) -> str:
    counts = fleet.health_status.value_counts().reindex(list(C.HEALTH_LABELS), fill_value=0)
    fig = go.Figure(go.Pie(labels=[s.title() for s in counts.index], values=counts.values, hole=0.72, sort=False,
                           marker=dict(colors=[STATUS[s] for s in counts.index], line=dict(color="#FFFFFF", width=3)),
                           textinfo="none", hovertemplate="%{label}: %{value} engines<extra></extra>"))
    fig.add_annotation(text=f"<b>{int(counts.sum())}</b><br><span style='font-size:11px;color:{GREY}'>engines</span>",
                       showarrow=False, font=dict(size=24, family="Manrope", color=INK))
    return _layout(fig, height, showlegend=True, legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))


def sensor_trends(raw: pd.DataFrame, engine_id: int, sensors: list[str], upto_cycle: int | None = None, height=320) -> str:
    g = raw[raw.engine_id == engine_id]
    palette = [FOREST, BRASS, "#66816B", "#963F43", GREY, "#B18443"]
    fig = go.Figure()
    for i, s in enumerate(sensors):
        fig.add_trace(go.Scatter(x=g.cycle, y=g[s], mode="lines", name=s, line=dict(width=1.6, color=palette[i % len(palette)]),
                                 hovertemplate=f"{s}<br>cycle %{{x}}: %{{y:.3f}}<extra></extra>"))
    if upto_cycle is not None:
        fig.add_vline(upto_cycle, line=dict(color=INK, width=1, dash="dash"),
                      annotation_text=f"selected cycle {upto_cycle}", annotation_font=dict(size=10, color=GREY))
    return _layout(fig, height, xaxis_title="recorded cycle")


def sensor_trends_normalised(raw: pd.DataFrame, engine_id: int, sensors: list[str], height=320, smooth=10) -> str:
    """Display only: each sensor's trailing `smooth`-cycle mean, min-max scaled within the engine,
    so several sensors share one axis. Uses only recorded values (trailing window, no look-ahead)."""
    g = raw[raw.engine_id == engine_id].copy()
    for s in sensors:
        x = g[s].rolling(smooth, min_periods=1).mean()
        lo, hi = x.min(), x.max()
        g[s] = (x - lo) / (hi - lo) if hi > lo else 0.5
    fig = go.Figure()
    palette = [FOREST, BRASS, "#66816B", "#963F43"]
    for i, s in enumerate(sensors):
        fig.add_trace(go.Scatter(x=g.cycle, y=g[s], mode="lines", name=s, line=dict(width=1.8, color=palette[i % 4]),
                                 hovertemplate=f"{s}<br>cycle %{{x}}: %{{y:.2f}}<extra></extra>"))
    return _layout(fig, height, xaxis_title="recorded cycle", yaxis_title="scaled trend",
                   legend=dict(orientation="h", y=-0.28, x=0))


def single_sensor(raw: pd.DataFrame, engine_id: int, sensor: str, upto_cycle: int | None = None, height=220) -> str:
    """Recorded values of one sensor against cycle, with the selected cycle marked."""
    g = raw[raw.engine_id == engine_id]
    fig = go.Figure(go.Scatter(x=g.cycle, y=g[sensor], mode="lines", name=sensor, line=dict(width=1.5, color=FOREST),
                               hovertemplate=f"{sensor}<br>cycle %{{x}}: %{{y:.3f}}<extra></extra>"))
    if upto_cycle is not None:
        fig.add_vline(upto_cycle, line=dict(color=BRASS, width=1.2, dash="dash"))
    return _layout(fig, height, showlegend=False)


def rul_history(hist: pd.DataFrame, crit, warn, selected_cycle=None, stored: pd.DataFrame | None = None, height=320) -> str:
    fig = go.Figure(go.Scatter(x=hist.cycle, y=hist.predicted_rul, mode="lines", name="predicted RUL at each cycle",
                               line=dict(color=FOREST, width=2), fill="tozeroy", fillcolor="rgba(36,61,53,0.06)",
                               hovertemplate="cycle %{x}<br>predicted RUL %{y:.1f}<extra></extra>"))
    if stored is not None and len(stored):
        fig.add_trace(go.Scatter(x=stored.observed_cycle, y=stored.predicted_rul, mode="markers", name="your saved predictions",
                                 marker=dict(color=BRASS, size=9, line=dict(color="#FFFFFF", width=1.5))))
    if selected_cycle is not None:
        fig.add_vline(selected_cycle, line=dict(color=INK, width=1, dash="dash"))
    _threshold_lines(fig, crit, warn)
    return _layout(fig, height, xaxis_title="observed cycle", yaxis_title="predicted RUL (cycles)",
                   legend=dict(orientation="h", y=-0.3, x=0))


def metric_bars(test_metrics: pd.DataFrame, metric: str, height=250) -> str:
    m = test_metrics[metric]
    fig = go.Figure(go.Bar(x=m.index, y=m.values, marker_color=[MODEL_COLORS.get(i, GREY) for i in m.index],
                           text=[f"{v:,.2f}" if metric != "nasa_score" else f"{v:,.0f}" for v in m.values],
                           textposition="outside", textfont=dict(size=11, color=INK), cliponaxis=False,
                           hovertemplate="%{x}: %{y:,.3f}<extra></extra>"))
    return _layout(fig, height, bargap=0.45, yaxis=dict(rangemode="tozero"), xaxis=dict(tickangle=0),
                   margin=dict(l=8, r=8, t=22, b=8))


def actual_vs_predicted(pred: pd.DataFrame, height=360) -> str:
    fig = go.Figure()
    for key, label in C.MODEL_NAMES.items():
        fig.add_trace(go.Scatter(x=pred.actual_rul, y=pred[f"pred_{key}"], mode="markers", name=label,
                                 visible=True if key == "xgboost" else "legendonly",
                                 marker=dict(color=MODEL_COLORS[label], size=7, opacity=0.85, line=dict(color="#FFFFFF", width=0.5)),
                                 customdata=pred.engine_id,
                                 hovertemplate=f"{label}<br>engine %{{customdata}}<br>actual %{{x}} · predicted %{{y:.1f}}<extra></extra>"))
    hi = float(max(pred.actual_rul.max(), pred[[f"pred_{k}" for k in C.MODEL_NAMES]].max().max())) + 5
    fig.add_trace(go.Scatter(x=[0, hi], y=[0, hi], mode="lines", name="perfect prediction",
                             line=dict(color=GREY, dash="dash", width=1), hoverinfo="skip"))
    return _layout(fig, height, xaxis_title="actual RUL (cycles)", yaxis_title="predicted RUL (cycles)",
                   legend=dict(orientation="h", y=-0.25, x=0))


def importance_bars(df: pd.DataFrame, value_col: str, color: str, top: int = 12, height=360) -> str:
    d = df.nlargest(top, value_col).iloc[::-1]
    fig = go.Figure(go.Bar(x=d[value_col], y=d.feature.str.replace("__", " · "), orientation="h",
                           marker_color=color, hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    return _layout(fig, height, bargap=0.35, margin=dict(l=8, r=16, t=8, b=8))

