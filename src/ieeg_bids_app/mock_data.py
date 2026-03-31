from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import AppConfig


def generate_mock_bids_data(root: Path, config: AppConfig) -> None:
    datasets = {
        "Omni-iEEG": {
            "sub-01": ["run-01_ieeg.csv", "run-02_ieeg.csv"],
            "sub-02": ["run-01_ieeg.csv"],
        },
        "CHB-MIT": {
            "sub-05": ["run-01_ieeg.csv"],
        },
    }

    rng = np.random.default_rng(42)
    time_vector = np.arange(0, config.duration_seconds, 1 / config.sample_rate_hz)
    channel_names = [f"CH{idx:02d}" for idx in range(1, config.channel_count + 1)]

    for dataset_name, subjects in datasets.items():
        for subject_name, runs in subjects.items():
            subject_dir = root / dataset_name / subject_name
            subject_dir.mkdir(parents=True, exist_ok=True)

            for run_name in runs:
                file_path = subject_dir / run_name
                if file_path.exists():
                    continue

                data = {"time_sec": time_vector}
                for idx, channel_name in enumerate(channel_names, start=1):
                    base_wave = (
                        25 * np.sin(2 * np.pi * (0.8 + idx * 0.05) * time_vector)
                        + 8 * np.sin(2 * np.pi * (4.0 + idx * 0.08) * time_vector)
                    )
                    noise = rng.normal(0, 2.5, size=time_vector.size)
                    signal = base_wave + noise

                    if (
                        dataset_name == "Omni-iEEG"
                        and subject_name == "sub-01"
                        and run_name == "run-01_ieeg.csv"
                    ):
                        seizure_mask = (
                            (time_vector >= config.seizure_start_sec)
                            & (time_vector <= config.seizure_end_sec)
                        )
                        burst = 40 * np.sin(
                            2 * np.pi * (8 + idx * 0.2) * time_vector[seizure_mask]
                        )
                        envelope = 1 + 0.6 * np.sin(
                            2 * np.pi * 0.4 * time_vector[seizure_mask]
                        )
                        signal[seizure_mask] += burst * envelope + 10 * np.sign(burst)

                    data[channel_name] = signal.round(3)

                pd.DataFrame(data).to_csv(file_path, index=False)


def ensure_mock_data(config: AppConfig) -> None:
    if config.mock_data_root.exists():
        return
    generate_mock_bids_data(config.mock_data_root, config)
