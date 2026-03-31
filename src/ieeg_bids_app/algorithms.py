from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import AppConfig


@dataclass(frozen=True)
class AlgorithmSettings:
    window_seconds: float
    step_seconds: float
    alert_threshold_quantile: float
    band_low_hz: float
    band_high_hz: float
    fc_metric: str
    fc_band_low_hz: float
    fc_band_high_hz: float


@dataclass
class AnalysisResult:
    algorithm_name: str
    score_timeseries: pd.DataFrame | None
    channel_summary: pd.DataFrame | None
    connectivity_matrix: pd.DataFrame | None
    alert_windows: list[dict[str, float | str]]
    alert_threshold_value: float | None
    suspicious_windows: pd.DataFrame | None
    narrative: str


def default_algorithm_settings(config: AppConfig) -> AlgorithmSettings:
    return AlgorithmSettings(
        window_seconds=config.analysis_window_seconds,
        step_seconds=config.analysis_step_seconds,
        alert_threshold_quantile=config.alert_threshold_quantile,
        band_low_hz=config.band_power_low_hz,
        band_high_hz=config.band_power_high_hz,
        fc_metric="Correlation",
        fc_band_low_hz=config.fc_band_low_hz,
        fc_band_high_hz=config.fc_band_high_hz,
    )


def _signal_columns(dataframe: pd.DataFrame) -> list[str]:
    return [column for column in dataframe.columns if column != "time_sec"]


def _build_windows(
    dataframe: pd.DataFrame,
    sampling_frequency: float,
    window_seconds: float,
    step_seconds: float,
) -> list[tuple[int, int, float, float]]:
    sample_count = len(dataframe)
    window_size = max(2, int(round(window_seconds * sampling_frequency)))
    step_size = max(1, int(round(step_seconds * sampling_frequency)))
    if sample_count < window_size:
        return []

    windows = []
    for start_idx in range(0, sample_count - window_size + 1, step_size):
        end_idx = start_idx + window_size
        start_time = float(dataframe["time_sec"].iloc[start_idx])
        end_time = float(dataframe["time_sec"].iloc[end_idx - 1])
        windows.append((start_idx, end_idx, start_time, end_time))
    return windows


def _score_to_alert_windows(
    score_df: pd.DataFrame | None,
    label: str,
    threshold_quantile: float,
) -> tuple[list[dict[str, float | str]], float | None, pd.DataFrame | None]:
    if score_df is None or score_df.empty or len(score_df) < 3:
        return [], None, None

    threshold = float(score_df["score"].quantile(threshold_quantile))
    flagged = score_df[score_df["score"] >= threshold].reset_index(drop=True)
    if flagged.empty:
        return [], threshold, None

    merged: list[dict[str, float | str]] = []
    current_start = float(flagged.loc[0, "window_start_sec"])
    current_end = float(flagged.loc[0, "window_end_sec"])
    current_max_score = float(flagged.loc[0, "score"])
    for idx in range(1, len(flagged)):
        next_start = float(flagged.loc[idx, "window_start_sec"])
        next_end = float(flagged.loc[idx, "window_end_sec"])
        next_score = float(flagged.loc[idx, "score"])
        if next_start <= current_end + 1e-6:
            current_end = max(current_end, next_end)
            current_max_score = max(current_max_score, next_score)
        else:
            merged.append(
                {
                    "start_sec": current_start,
                    "end_sec": current_end,
                    "label": label,
                    "score": current_max_score,
                }
            )
            current_start, current_end, current_max_score = next_start, next_end, next_score
    merged.append(
        {
            "start_sec": current_start,
            "end_sec": current_end,
            "label": label,
            "score": current_max_score,
        }
    )
    suspicious_windows = (
        flagged.sort_values("score", ascending=False)
        .head(8)
        .rename(columns={"score": "window_score"})
        .reset_index(drop=True)
    )
    return merged, threshold, suspicious_windows


def _channel_summary_from_matrix(
    values_by_channel: dict[str, list[float]], metric_name: str
) -> pd.DataFrame:
    rows = []
    for channel_name, values in values_by_channel.items():
        arr = np.asarray(values, dtype=float)
        rows.append(
            {
                "channel": channel_name,
                metric_name: float(arr.mean()) if arr.size else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values(metric_name, ascending=False).reset_index(drop=True)


def _band_mask(
    sample_count: int, sampling_frequency: float, low_hz: float, high_hz: float
) -> np.ndarray:
    freqs = np.fft.rfftfreq(sample_count, d=1.0 / sampling_frequency)
    return (freqs >= low_hz) & (freqs <= high_hz)


def _band_limited_signal(
    values: np.ndarray,
    sampling_frequency: float,
    low_hz: float,
    high_hz: float,
) -> np.ndarray:
    centered = values - values.mean()
    fft_values = np.fft.rfft(centered)
    mask = _band_mask(len(centered), sampling_frequency, low_hz, high_hz)
    fft_values[~mask] = 0
    return np.fft.irfft(fft_values, n=len(centered))


def _analytic_signal(values: np.ndarray) -> np.ndarray:
    n = len(values)
    spectrum = np.fft.fft(values)
    h = np.zeros(n)
    if n % 2 == 0:
        h[0] = 1
        h[n // 2] = 1
        h[1 : n // 2] = 2
    else:
        h[0] = 1
        h[1 : (n + 1) // 2] = 2
    return np.fft.ifft(spectrum * h)


def run_line_length_analysis(
    dataframe: pd.DataFrame,
    sampling_frequency: float,
    settings: AlgorithmSettings,
) -> AnalysisResult:
    channel_columns = _signal_columns(dataframe)
    windows = _build_windows(
        dataframe,
        sampling_frequency,
        settings.window_seconds,
        settings.step_seconds,
    )

    score_rows = []
    channel_scores: dict[str, list[float]] = {channel: [] for channel in channel_columns}
    for start_idx, end_idx, start_time, end_time in windows:
        segment = dataframe.iloc[start_idx:end_idx]
        per_channel_scores = []
        for channel in channel_columns:
            values = segment[channel].to_numpy(dtype=float)
            line_length = float(np.sum(np.abs(np.diff(values))))
            per_channel_scores.append(line_length)
            channel_scores[channel].append(line_length)
        score_rows.append(
            {
                "window_start_sec": start_time,
                "window_end_sec": end_time,
                "score": float(np.mean(per_channel_scores)),
            }
        )

    score_df = pd.DataFrame(score_rows)
    alert_windows, threshold_value, suspicious_windows = _score_to_alert_windows(
        score_df,
        "AI Alert: High Line Length",
        settings.alert_threshold_quantile,
    )
    return AnalysisResult(
        algorithm_name="Line Length",
        score_timeseries=score_df,
        channel_summary=_channel_summary_from_matrix(channel_scores, "mean_line_length"),
        connectivity_matrix=None,
        alert_windows=alert_windows,
        alert_threshold_value=threshold_value,
        suspicious_windows=suspicious_windows,
        narrative=(
            f"Sliding-window line length with {settings.window_seconds:.2f}s windows and "
            f"{settings.step_seconds:.2f}s step."
        ),
    )


def run_band_power_analysis(
    dataframe: pd.DataFrame,
    sampling_frequency: float,
    settings: AlgorithmSettings,
) -> AnalysisResult:
    channel_columns = _signal_columns(dataframe)
    windows = _build_windows(
        dataframe,
        sampling_frequency,
        settings.window_seconds,
        settings.step_seconds,
    )
    score_rows = []
    channel_scores: dict[str, list[float]] = {channel: [] for channel in channel_columns}
    for start_idx, end_idx, start_time, end_time in windows:
        segment = dataframe.iloc[start_idx:end_idx]
        per_channel_scores = []
        for channel in channel_columns:
            values = segment[channel].to_numpy(dtype=float)
            centered = values - values.mean()
            spectrum = np.fft.rfft(centered)
            power = np.abs(spectrum) ** 2
            mask = _band_mask(
                len(centered),
                sampling_frequency,
                settings.band_low_hz,
                settings.band_high_hz,
            )
            band_power = float(power[mask].sum())
            per_channel_scores.append(band_power)
            channel_scores[channel].append(band_power)
        score_rows.append(
            {
                "window_start_sec": start_time,
                "window_end_sec": end_time,
                "score": float(np.mean(per_channel_scores)),
            }
        )

    score_df = pd.DataFrame(score_rows)
    alert_windows, threshold_value, suspicious_windows = _score_to_alert_windows(
        score_df,
        "AI Alert: Elevated Band Power",
        settings.alert_threshold_quantile,
    )
    return AnalysisResult(
        algorithm_name="Band Power",
        score_timeseries=score_df,
        channel_summary=_channel_summary_from_matrix(channel_scores, "mean_band_power"),
        connectivity_matrix=None,
        alert_windows=alert_windows,
        alert_threshold_value=threshold_value,
        suspicious_windows=suspicious_windows,
        narrative=(
            f"Band power in {settings.band_low_hz:.1f}-{settings.band_high_hz:.1f} Hz "
            f"using {settings.window_seconds:.2f}s sliding windows."
        ),
    )


def run_spectral_entropy_analysis(
    dataframe: pd.DataFrame,
    sampling_frequency: float,
    settings: AlgorithmSettings,
) -> AnalysisResult:
    channel_columns = _signal_columns(dataframe)
    windows = _build_windows(
        dataframe,
        sampling_frequency,
        settings.window_seconds,
        settings.step_seconds,
    )
    score_rows = []
    channel_scores: dict[str, list[float]] = {channel: [] for channel in channel_columns}
    for start_idx, end_idx, start_time, end_time in windows:
        segment = dataframe.iloc[start_idx:end_idx]
        per_channel_scores = []
        for channel in channel_columns:
            values = segment[channel].to_numpy(dtype=float)
            centered = values - values.mean()
            power = np.abs(np.fft.rfft(centered)) ** 2 + 1e-12
            probabilities = power / power.sum()
            entropy = float(
                -np.sum(probabilities * np.log(probabilities)) / np.log(len(probabilities))
            )
            per_channel_scores.append(entropy)
            channel_scores[channel].append(entropy)
        score_rows.append(
            {
                "window_start_sec": start_time,
                "window_end_sec": end_time,
                "score": float(np.mean(per_channel_scores)),
            }
        )

    score_df = pd.DataFrame(score_rows)
    alert_windows, threshold_value, suspicious_windows = _score_to_alert_windows(
        score_df,
        "AI Alert: Entropy Shift",
        settings.alert_threshold_quantile,
    )
    return AnalysisResult(
        algorithm_name="Spectral Entropy",
        score_timeseries=score_df,
        channel_summary=_channel_summary_from_matrix(
            channel_scores, "mean_spectral_entropy"
        ),
        connectivity_matrix=None,
        alert_windows=alert_windows,
        alert_threshold_value=threshold_value,
        suspicious_windows=suspicious_windows,
        narrative=(
            f"Spectral entropy with {settings.window_seconds:.2f}s windows and "
            f"threshold quantile {settings.alert_threshold_quantile:.2f}."
        ),
    )


def _correlation_connectivity(signal_df: pd.DataFrame) -> pd.DataFrame:
    return signal_df.corr(method="pearson").fillna(0.0)


def _coherence_connectivity(
    signal_df: pd.DataFrame,
    sampling_frequency: float,
    low_hz: float,
    high_hz: float,
) -> pd.DataFrame:
    columns = list(signal_df.columns)
    n = len(signal_df)
    mask = _band_mask(n, sampling_frequency, low_hz, high_hz)
    matrix = np.zeros((len(columns), len(columns)), dtype=float)
    spectra = {}
    for column in columns:
        values = signal_df[column].to_numpy(dtype=float)
        centered = values - values.mean()
        spectra[column] = np.fft.rfft(centered)

    for i, col_i in enumerate(columns):
        for j, col_j in enumerate(columns):
            sxy = spectra[col_i] * np.conj(spectra[col_j])
            sxx = np.abs(spectra[col_i]) ** 2
            syy = np.abs(spectra[col_j]) ** 2
            numerator = np.abs(sxy[mask]) ** 2
            denominator = sxx[mask] * syy[mask] + 1e-12
            coherence = float(np.mean(numerator / denominator)) if mask.any() else 0.0
            matrix[i, j] = coherence
    return pd.DataFrame(matrix, index=columns, columns=columns)


def _plv_connectivity(
    signal_df: pd.DataFrame,
    sampling_frequency: float,
    low_hz: float,
    high_hz: float,
) -> pd.DataFrame:
    columns = list(signal_df.columns)
    phases = {}
    for column in columns:
        values = signal_df[column].to_numpy(dtype=float)
        band_signal = _band_limited_signal(values, sampling_frequency, low_hz, high_hz)
        phases[column] = np.angle(_analytic_signal(band_signal))

    matrix = np.zeros((len(columns), len(columns)), dtype=float)
    for i, col_i in enumerate(columns):
        for j, col_j in enumerate(columns):
            phase_diff = phases[col_i] - phases[col_j]
            matrix[i, j] = float(np.abs(np.mean(np.exp(1j * phase_diff))))
    return pd.DataFrame(matrix, index=columns, columns=columns)


def run_fc_analysis(
    dataframe: pd.DataFrame,
    sampling_frequency: float,
    settings: AlgorithmSettings,
) -> AnalysisResult:
    channel_columns = _signal_columns(dataframe)
    signal_df = dataframe[channel_columns]

    if settings.fc_metric == "Coherence":
        connectivity_matrix = _coherence_connectivity(
            signal_df,
            sampling_frequency,
            settings.fc_band_low_hz,
            settings.fc_band_high_hz,
        )
        narrative = (
            f"Magnitude-squared coherence in {settings.fc_band_low_hz:.1f}-"
            f"{settings.fc_band_high_hz:.1f} Hz across displayed channels."
        )
    elif settings.fc_metric == "PLV":
        connectivity_matrix = _plv_connectivity(
            signal_df,
            sampling_frequency,
            settings.fc_band_low_hz,
            settings.fc_band_high_hz,
        )
        narrative = (
            f"Phase-locking value in {settings.fc_band_low_hz:.1f}-"
            f"{settings.fc_band_high_hz:.1f} Hz across displayed channels."
        )
    else:
        connectivity_matrix = _correlation_connectivity(signal_df)
        narrative = "Functional connectivity estimated as Pearson correlation."

    connectivity_strength = connectivity_matrix.abs().mean(axis=1).rename("mean_connectivity")
    channel_summary = (
        connectivity_strength.reset_index()
        .rename(columns={"index": "channel"})
        .sort_values("mean_connectivity", ascending=False)
        .reset_index(drop=True)
    )
    return AnalysisResult(
        algorithm_name="Functional Connectivity",
        score_timeseries=None,
        channel_summary=channel_summary,
        connectivity_matrix=connectivity_matrix,
        alert_windows=[],
        alert_threshold_value=None,
        suspicious_windows=None,
        narrative=narrative,
    )


def run_algorithm(
    algorithm_name: str,
    dataframe: pd.DataFrame,
    sampling_frequency: float,
    config: AppConfig,
    settings: AlgorithmSettings,
) -> AnalysisResult:
    if algorithm_name == "Line Length":
        return run_line_length_analysis(dataframe, sampling_frequency, settings)
    if algorithm_name == "Band Power":
        return run_band_power_analysis(dataframe, sampling_frequency, settings)
    if algorithm_name == "Spectral Entropy":
        return run_spectral_entropy_analysis(dataframe, sampling_frequency, settings)
    if algorithm_name == "Functional Connectivity (FC)":
        return run_fc_analysis(dataframe, sampling_frequency, settings)
    return AnalysisResult(
        algorithm_name=algorithm_name,
        score_timeseries=None,
        channel_summary=None,
        connectivity_matrix=None,
        alert_windows=[],
        alert_threshold_value=None,
        suspicious_windows=None,
        narrative="No analysis result available.",
    )
