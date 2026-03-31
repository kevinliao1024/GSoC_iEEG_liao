from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd
import streamlit as st


REAL_BIDS_FILENAME_PATTERN = re.compile(
    r"^(?P<subject>sub-[^_]+)"
    r"(?:_(?P<session>ses-[^_]+))?"
    r"(?:_(?P<task>task-[^_]+))?"
    r"(?:_(?P<acquisition>acq-[^_]+))?"
    r"(?:_(?P<run>run-[^_]+))?_ieeg\.edf$"
)


@dataclass(frozen=True)
class RealBIDSRecord:
    dataset_name: str
    subject: str
    session: str
    task: str
    acquisition: str
    run: str
    ieeg_path: Path
    events_path: Path | None
    channels_path: Path | None
    electrodes_path: Path | None
    coordsystem_path: Path | None

    @property
    def display_run(self) -> str:
        return f"{self.task} / {self.run}"

    @property
    def review_key(self) -> str:
        return f"{self.dataset_name}::{self.subject}::{self.session}::{self.task}::{self.run}"


def discover_mock_bids_tree(root: Path) -> dict[str, dict[str, list[str]]]:
    datasets: dict[str, dict[str, list[str]]] = {}
    if not root.exists():
        return datasets

    for dataset_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        subjects: dict[str, list[str]] = {}
        for subject_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
            runs = sorted(
                file_path.name
                for file_path in subject_dir.glob("*.csv")
                if file_path.is_file()
            )
            if runs:
                subjects[subject_dir.name] = runs
        if subjects:
            datasets[dataset_dir.name] = subjects
    return datasets


def _read_tsv_if_present(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    return pd.read_csv(path, sep="\t")


@st.cache_data(show_spinner=False)
def load_run_dataframe(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


@st.cache_data(show_spinner=False)
def load_tsv(tsv_path: str) -> pd.DataFrame:
    return pd.read_csv(tsv_path, sep="\t")


def discover_real_bids_records(root: Path, dataset_name: str = "OpenNeuro ds004100") -> list[RealBIDSRecord]:
    records: list[RealBIDSRecord] = []
    for ieeg_path in sorted(root.glob("sub-*/ses-*/ieeg/*_ieeg.edf")):
        match = REAL_BIDS_FILENAME_PATTERN.match(ieeg_path.name)
        if not match:
            continue

        groups = match.groupdict()
        subject = groups.get("subject") or ieeg_path.parents[2].name
        session = groups.get("session") or ieeg_path.parents[1].name
        task = groups.get("task") or "task-unknown"
        acquisition = groups.get("acquisition") or "acq-unknown"
        run = groups.get("run") or "run-unknown"

        events_path = ieeg_path.with_name(ieeg_path.name.replace("_ieeg.edf", "_events.tsv"))
        exact_channels = ieeg_path.with_name(ieeg_path.name.replace("_ieeg.edf", "_channels.tsv"))
        channels_path = exact_channels if exact_channels.exists() else None

        ieeg_dir = ieeg_path.parent
        electrodes_matches = sorted(ieeg_dir.glob(f"{subject}_{session}_*electrodes.tsv"))
        coordsystem_matches = sorted(ieeg_dir.glob(f"{subject}_{session}_*coordsystem.json"))

        records.append(
            RealBIDSRecord(
                dataset_name=dataset_name,
                subject=subject,
                session=session,
                task=task,
                acquisition=acquisition,
                run=run,
                ieeg_path=ieeg_path,
                events_path=events_path if events_path.exists() else None,
                channels_path=channels_path,
                electrodes_path=electrodes_matches[0] if electrodes_matches else None,
                coordsystem_path=coordsystem_matches[0] if coordsystem_matches else None,
            )
        )

    return records


@st.cache_data(show_spinner=False)
def load_real_edf_segment(
    edf_path: str,
    max_channels: int = 16,
    start_seconds: float = 0.0,
    window_seconds: int | None = 60,
) -> tuple[pd.DataFrame, dict[str, object]]:
    try:
        import pyedflib
    except ImportError as exc:
        raise RuntimeError(
            "Real EDF loading requires `pyedflib`. Install it with `pip install pyedflib`."
        ) from exc

    reader = pyedflib.EdfReader(edf_path)
    try:
        signal_labels = list(reader.getSignalLabels())
        sample_frequencies = [float(reader.getSampleFrequency(i)) for i in range(reader.signals_in_file)]
        channel_count = min(max_channels, reader.signals_in_file)

        selected_labels = signal_labels[:channel_count]
        sampling_frequency = sample_frequencies[0] if sample_frequencies else 1.0
        total_samples = int(reader.getNSamples()[0]) if reader.signals_in_file else 0
        total_duration_seconds = total_samples / sampling_frequency if sampling_frequency else 0.0
        start_seconds = max(0.0, min(start_seconds, total_duration_seconds))
        start_sample = int(start_seconds * sampling_frequency)

        if window_seconds is None:
            samples_to_read = max(0, total_samples - start_sample)
        else:
            samples_to_read = min(
                max(0, total_samples - start_sample),
                int(window_seconds * sampling_frequency),
            )

        time_sec = (
            pd.Series(range(samples_to_read), dtype="float64") / sampling_frequency
            + start_seconds
        )
        dataframe = pd.DataFrame({"time_sec": time_sec})
        for idx, label in enumerate(selected_labels):
            dataframe[label] = reader.readSignal(
                idx,
                start=start_sample,
                n=samples_to_read,
            )

        metadata = {
            "sampling_frequency": sampling_frequency,
            "total_channels": reader.signals_in_file,
            "displayed_channels": channel_count,
            "total_duration_seconds": total_duration_seconds,
            "display_start_seconds": start_seconds,
            "display_end_seconds": start_seconds
            + (samples_to_read / sampling_frequency if sampling_frequency else 0.0),
            "signal_labels": selected_labels,
        }
        return dataframe, metadata
    finally:
        reader.close()


def sync_mock_selection_state(
    bids_tree: dict[str, dict[str, list[str]]], session_state: st.session_state
) -> tuple[str, str, str]:
    dataset_names = list(bids_tree)
    selected_dataset = session_state.get("selected_dataset")
    if selected_dataset not in dataset_names:
        selected_dataset = dataset_names[0]
        session_state["selected_dataset"] = selected_dataset

    subject_names = list(bids_tree[selected_dataset])
    selected_subject = session_state.get("selected_subject")
    if selected_subject not in subject_names:
        selected_subject = subject_names[0]
        session_state["selected_subject"] = selected_subject

    run_names = bids_tree[selected_dataset][selected_subject]
    selected_run = session_state.get("selected_run")
    if selected_run not in run_names:
        selected_run = run_names[0]
        session_state["selected_run"] = selected_run

    return selected_dataset, selected_subject, selected_run


def sync_real_selection_state(
    records: list[RealBIDSRecord], session_state: st.session_state
) -> tuple[str, str, str, str]:
    subjects = sorted({record.subject for record in records})
    selected_subject = session_state.get("real_subject")
    if selected_subject not in subjects:
        selected_subject = subjects[0]
        session_state["real_subject"] = selected_subject

    sessions = sorted(
        {record.session for record in records if record.subject == selected_subject}
    )
    selected_session = session_state.get("real_session")
    if selected_session not in sessions:
        selected_session = sessions[0]
        session_state["real_session"] = selected_session

    tasks = sorted(
        {
            record.task
            for record in records
            if record.subject == selected_subject and record.session == selected_session
        }
    )
    selected_task = session_state.get("real_task")
    if selected_task not in tasks:
        selected_task = tasks[0]
        session_state["real_task"] = selected_task

    runs = sorted(
        {
            record.run
            for record in records
            if record.subject == selected_subject
            and record.session == selected_session
            and record.task == selected_task
        }
    )
    selected_run = session_state.get("real_run")
    if selected_run not in runs:
        selected_run = runs[0]
        session_state["real_run"] = selected_run

    return selected_subject, selected_session, selected_task, selected_run


def find_real_record(
    records: list[RealBIDSRecord], subject: str, session: str, task: str, run: str
) -> RealBIDSRecord:
    for record in records:
        if (
            record.subject == subject
            and record.session == session
            and record.task == task
            and record.run == run
        ):
            return record
    raise ValueError("Requested real BIDS record could not be found.")


def load_events_dataframe(events_path: Path | None) -> pd.DataFrame | None:
    return _read_tsv_if_present(events_path)


def load_channels_dataframe(channels_path: Path | None) -> pd.DataFrame | None:
    return _read_tsv_if_present(channels_path)


def load_electrodes_dataframe(electrodes_path: Path | None) -> pd.DataFrame | None:
    return _read_tsv_if_present(electrodes_path)
