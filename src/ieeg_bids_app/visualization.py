from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from .config import AppConfig


def build_waveform_figure(
    dataframe: pd.DataFrame,
    config: AppConfig,
    alert_windows: list[dict[str, float | str]] | None = None,
    reference_windows: list[dict[str, float | str]] | None = None,
    alert_color: str = "rgba(211, 47, 47, 0.18)",
    title: str = "Clinical Multi-Channel iEEG Review",
) -> go.Figure:
    channel_columns = [column for column in dataframe.columns if column != "time_sec"]
    signal_matrix = dataframe[channel_columns].to_numpy()
    amplitude_range = signal_matrix.max() - signal_matrix.min()
    spacing = max(120.0, amplitude_range * 0.35)

    figure = go.Figure()
    for idx, channel_name in enumerate(channel_columns):
        offset = (len(channel_columns) - 1 - idx) * spacing
        figure.add_trace(
            go.Scatter(
                x=dataframe["time_sec"],
                y=dataframe[channel_name] + offset,
                mode="lines",
                line={"width": 1.2},
                name=channel_name,
                hovertemplate=(
                    "Time: %{x:.2f}s<br>"
                    f"{channel_name}: %{{customdata:.2f}} uV"
                    "<extra></extra>"
                ),
                customdata=dataframe[channel_name],
            )
        )

    if alert_windows:
        y_min = float(signal_matrix.min()) - spacing
        y_max = float(signal_matrix.max()) + spacing * len(channel_columns)
        for window in alert_windows:
            start_sec = float(window["start_sec"])
            end_sec = float(window["end_sec"])
            label = str(window["label"])
            score = window.get("score")
            figure.add_vrect(
                x0=start_sec,
                x1=end_sec,
                fillcolor=alert_color,
                line_width=0,
                annotation_text=label,
                annotation_position="top left",
            )
            hover_text = (
                f"{label}<br>Start: {start_sec:.2f}s<br>End: {end_sec:.2f}s"
                + (f"<br>Score: {float(score):.4f}" if score is not None else "")
            )
            figure.add_trace(
                go.Scatter(
                    x=[start_sec, end_sec, end_sec, start_sec, start_sec],
                    y=[y_min, y_min, y_max, y_max, y_min],
                    mode="lines",
                    line={"width": 0},
                    fill="toself",
                    fillcolor="rgba(0,0,0,0)",
                    hovertemplate=hover_text + "<extra></extra>",
                    showlegend=False,
                )
            )

    if reference_windows:
        for window in reference_windows:
            start_sec = float(window["start_sec"])
            end_sec = float(window["end_sec"])
            label = str(window["label"])
            figure.add_vrect(
                x0=start_sec,
                x1=end_sec,
                fillcolor="rgba(120, 144, 156, 0.10)",
                line_width=1,
                line_dash="dash",
                line_color="rgba(84, 110, 122, 0.75)",
                annotation_text=label,
                annotation_position="top right",
            )

    tick_values = [
        (len(channel_columns) - 1 - idx) * spacing for idx in range(len(channel_columns))
    ]
    figure.update_layout(
        height=760,
        template="plotly_white",
        paper_bgcolor="#f4f8fb",
        plot_bgcolor="#ffffff",
        margin={"l": 80, "r": 40, "t": 60, "b": 60},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
        title=title,
        xaxis={"title": "Time (seconds)", "showgrid": True, "gridcolor": "#d9e3ea"},
        yaxis={
            "title": "Channels",
            "tickmode": "array",
            "tickvals": tick_values,
            "ticktext": channel_columns,
            "showgrid": False,
        },
        font={"family": "Arial, sans-serif", "color": "#16364f"},
    )
    return figure


def build_score_figure(
    score_df: pd.DataFrame,
    title: str,
    y_axis_title: str,
    threshold_value: float | None = None,
) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=score_df["window_start_sec"],
            y=score_df["score"],
            mode="lines+markers",
            line={"width": 2, "color": "#0c7b93"},
            marker={"size": 4},
            hovertemplate=(
                "Window start: %{x:.2f}s<br>"
                "Score: %{y:.4f}<extra></extra>"
            ),
        )
    )
    if threshold_value is not None:
        figure.add_hline(
            y=threshold_value,
            line_dash="dash",
            line_color="#d32f2f",
            annotation_text=f"Threshold {threshold_value:.4f}",
            annotation_position="top right",
        )
    figure.update_layout(
        template="plotly_white",
        height=320,
        margin={"l": 60, "r": 30, "t": 55, "b": 50},
        paper_bgcolor="#f4f8fb",
        plot_bgcolor="#ffffff",
        title=title,
        xaxis={"title": "Window Start Time (seconds)", "gridcolor": "#d9e3ea"},
        yaxis={"title": y_axis_title, "gridcolor": "#d9e3ea"},
        font={"family": "Arial, sans-serif", "color": "#16364f"},
    )
    return figure


def build_connectivity_heatmap(
    connectivity_df: pd.DataFrame,
    title: str = "Functional Connectivity Heatmap",
) -> go.Figure:
    figure = go.Figure(
        data=go.Heatmap(
            z=connectivity_df.to_numpy(),
            x=list(connectivity_df.columns),
            y=list(connectivity_df.index),
            colorscale="RdBu",
            zmid=0,
            colorbar={"title": "r"},
            hovertemplate="Row: %{y}<br>Col: %{x}<br>r: %{z:.3f}<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=520,
        margin={"l": 80, "r": 40, "t": 55, "b": 80},
        paper_bgcolor="#f4f8fb",
        plot_bgcolor="#ffffff",
        title=title,
        font={"family": "Arial, sans-serif", "color": "#16364f"},
    )
    return figure
