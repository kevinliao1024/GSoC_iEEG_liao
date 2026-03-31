from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    mock_data_root: Path
    real_bids_root: Path
    sample_rate_hz: int = 128
    duration_seconds: int = 60
    channel_count: int = 16
    seizure_start_sec: int = 30
    seizure_end_sec: int = 40
    default_real_channel_limit: int = 16
    analysis_window_seconds: float = 2.0
    analysis_step_seconds: float = 0.5
    band_power_low_hz: float = 30.0
    band_power_high_hz: float = 80.0
    alert_threshold_quantile: float = 0.9
    fc_band_low_hz: float = 4.0
    fc_band_high_hz: float = 30.0


def get_config() -> AppConfig:
    project_root = Path(__file__).resolve().parents[2]
    return AppConfig(
        project_root=project_root,
        mock_data_root=project_root / "bids_mock_data",
        real_bids_root=project_root,
    )
