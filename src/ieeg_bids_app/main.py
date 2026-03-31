from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from .algorithms import (
    AnalysisResult,
    AlgorithmSettings,
    default_algorithm_settings,
    run_algorithm,
)
from .audit import (
    clear_feedback_state,
    current_annotations_as_rows,
    feedback_as_csv,
    feedback_as_json,
    feedback_history_as_rows,
    init_session_state,
    upsert_feedback_entry,
)
from .bids import (
    discover_mock_bids_tree,
    discover_real_bids_records,
    find_real_record,
    load_channels_dataframe,
    load_electrodes_dataframe,
    load_events_dataframe,
    load_real_edf_segment,
    load_run_dataframe,
    sync_mock_selection_state,
    sync_real_selection_state,
)
from .config import get_config
from .mock_data import ensure_mock_data
from .styles import APP_STYLES
from .visualization import (
    build_connectivity_heatmap,
    build_score_figure,
    build_waveform_figure,
)


def _normalize_task_label(task: str) -> str:
    return task.replace("task-", "")


def _extract_detection_windows(events_df: pd.DataFrame | None) -> list[tuple[float, float, str]]:
    if events_df is None or events_df.empty:
        return []

    trial_type = events_df.get("trial_type")
    if trial_type is None or "onset" not in events_df.columns:
        return []

    onset_series = events_df[
        trial_type.astype(str).str.contains(r"(sz|seiz)", case=False, na=False)
        & trial_type.astype(str).str.contains("onset", case=False, na=False)
    ]
    offset_series = events_df[
        trial_type.astype(str).str.contains(r"(sz|seiz)", case=False, na=False)
        & trial_type.astype(str).str.contains("offset", case=False, na=False)
    ]

    detection_windows: list[tuple[float, float, str]] = []
    if onset_series.empty:
        return detection_windows

    offsets = [float(value) for value in offset_series["onset"].tolist()]
    for onset_value in onset_series["onset"].tolist():
        onset_sec = float(onset_value)
        candidate_offsets = [offset for offset in offsets if offset > onset_sec]
        if candidate_offsets:
            offset_sec = candidate_offsets[0]
        else:
            duration_value = 0.0
            matching_row = onset_series[onset_series["onset"] == onset_value].iloc[0]
            if "duration" in matching_row and pd.notna(matching_row["duration"]):
                duration_value = float(matching_row["duration"])
            offset_sec = onset_sec + max(duration_value, 30.0)

        if offset_sec > onset_sec:
            detection_windows.append((onset_sec, offset_sec, "AI Alert: Seizure Interval"))

    return detection_windows


def _compute_display_window(
    detection_windows: list[tuple[float, float, str]],
    fallback_duration: int = 60,
    pre_padding: int = 20,
    post_padding: int = 20,
) -> tuple[float, int | None]:
    if not detection_windows:
        return 0.0, fallback_duration

    first_start = min(window[0] for window in detection_windows)
    last_end = max(window[1] for window in detection_windows)
    display_start = max(0.0, first_start - pre_padding)
    display_end = last_end + post_padding
    display_duration = max(1, int(round(display_end - display_start)))
    return display_start, display_duration


def _render_current_context_card(context_label: str) -> None:
    st.markdown(
        f"""
        <div class="panel-card">
            <div class="panel-title">Current Context</div>
            <p class="panel-subtitle">{context_label}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _algorithm_alert_color(algorithm_name: str, fc_metric: str) -> str:
    if algorithm_name == "Line Length":
        return "rgba(211, 47, 47, 0.18)"
    if algorithm_name == "Band Power":
        return "rgba(255, 143, 0, 0.20)"
    if algorithm_name == "Spectral Entropy":
        return "rgba(123, 31, 162, 0.18)"
    if algorithm_name == "Functional Connectivity (FC)":
        if fc_metric == "Coherence":
            return "rgba(0, 121, 107, 0.18)"
        if fc_metric == "PLV":
            return "rgba(2, 136, 209, 0.18)"
        return "rgba(63, 81, 181, 0.18)"
    return "rgba(211, 47, 47, 0.18)"


def main() -> None:
    config = get_config()
    default_settings = default_algorithm_settings(config)

    st.set_page_config(
        page_title="I-EEG: BIDS-Compliant Clinical Workflow",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    ensure_mock_data(config)
    mock_bids_tree = discover_mock_bids_tree(config.mock_data_root)
    real_records = discover_real_bids_records(config.real_bids_root)
    init_session_state()

    st.markdown(APP_STYLES, unsafe_allow_html=True)
    st.title("I-EEG: BIDS-Compliant Clinical Workflow")
    st.caption(
        "Dynamic BIDS explorer for clinical neuroinformatics review, anomaly triage, and feedback capture."
    )

    if not mock_bids_tree and not real_records:
        st.error("No mock or real BIDS-compatible recordings were found in the project.")
        return

    with st.sidebar:
        st.title("iEEG-BIDS Pipeline")
        st.write(
            "Load a local BIDS-style recording and review the AI-assisted seizure localization panel."
        )

        available_sources = []
        if mock_bids_tree:
            available_sources.append("Mock BIDS")
        if real_records:
            available_sources.append("OpenNeuro ds004100 (Local)")

        selected_source = st.radio(
            "Data Source",
            options=available_sources,
            key="data_source",
            index=0,
        )

        selected_dataset = ""
        selected_subject = ""
        selected_run = ""
        selected_session = ""
        selected_task = ""
        figure_title = "Clinical Multi-Channel iEEG Review"
        record_label = ""
        detection_windows: list[tuple[float, float, str]] = []
        dataframe: pd.DataFrame | None = None
        events_df: pd.DataFrame | None = None
        channels_df: pd.DataFrame | None = None
        electrodes_df: pd.DataFrame | None = None
        coordsystem_text = ""
        signal_summary = ""
        sampling_frequency = float(config.sample_rate_hz)

        algorithm_name = st.radio(
            "Algorithm Selector",
            options=[
                "Line Length",
                "Band Power",
                "Spectral Entropy",
                "Functional Connectivity (FC)",
            ],
            index=0,
        )

        st.markdown("#### Algorithm Parameters")
        window_seconds = st.slider(
            "Window Length (s)",
            min_value=0.5,
            max_value=10.0,
            value=float(default_settings.window_seconds),
            step=0.5,
        )
        step_seconds = st.slider(
            "Step Size (s)",
            min_value=0.1,
            max_value=5.0,
            value=float(default_settings.step_seconds),
            step=0.1,
        )
        alert_threshold_quantile = st.slider(
            "Alert Threshold Quantile",
            min_value=0.50,
            max_value=0.99,
            value=float(default_settings.alert_threshold_quantile),
            step=0.01,
        )

        band_low_hz = float(default_settings.band_low_hz)
        band_high_hz = float(default_settings.band_high_hz)
        fc_metric = default_settings.fc_metric
        fc_band_low_hz = float(default_settings.fc_band_low_hz)
        fc_band_high_hz = float(default_settings.fc_band_high_hz)

        if algorithm_name == "Band Power":
            band_range = st.slider(
                "Band Range (Hz)",
                min_value=0.5,
                max_value=120.0,
                value=(
                    float(default_settings.band_low_hz),
                    float(default_settings.band_high_hz),
                ),
                step=0.5,
            )
            band_low_hz, band_high_hz = float(band_range[0]), float(band_range[1])

        if algorithm_name == "Functional Connectivity (FC)":
            fc_metric = st.selectbox(
                "FC Metric",
                options=["Correlation", "Coherence", "PLV"],
                index=0,
            )
            if fc_metric in {"Coherence", "PLV"}:
                fc_band_range = st.slider(
                    "FC Band Range (Hz)",
                    min_value=0.5,
                    max_value=120.0,
                    value=(
                        float(default_settings.fc_band_low_hz),
                        float(default_settings.fc_band_high_hz),
                    ),
                    step=0.5,
                )
                fc_band_low_hz = float(fc_band_range[0])
                fc_band_high_hz = float(fc_band_range[1])

        algorithm_settings = AlgorithmSettings(
            window_seconds=float(window_seconds),
            step_seconds=float(step_seconds),
            alert_threshold_quantile=float(alert_threshold_quantile),
            band_low_hz=band_low_hz,
            band_high_hz=band_high_hz,
            fc_metric=fc_metric,
            fc_band_low_hz=fc_band_low_hz,
            fc_band_high_hz=fc_band_high_hz,
        )

        if selected_source == "Mock BIDS":
            dataset_default, _, _ = sync_mock_selection_state(mock_bids_tree, st.session_state)
            selected_dataset = st.selectbox(
                "Select Dataset",
                options=list(mock_bids_tree),
                key="selected_dataset",
                index=list(mock_bids_tree).index(dataset_default),
            )

            available_subjects = list(mock_bids_tree[selected_dataset])
            if st.session_state.get("selected_subject") not in available_subjects:
                st.session_state["selected_subject"] = available_subjects[0]
            selected_subject = st.selectbox(
                "Select Subject",
                options=available_subjects,
                key="selected_subject",
                index=available_subjects.index(st.session_state["selected_subject"]),
            )

            available_runs = mock_bids_tree[selected_dataset][selected_subject]
            if st.session_state.get("selected_run") not in available_runs:
                st.session_state["selected_run"] = available_runs[0]
            selected_run = st.selectbox(
                "Select Run",
                options=available_runs,
                key="selected_run",
                index=available_runs.index(st.session_state["selected_run"]),
            )

            selected_file = config.mock_data_root / selected_dataset / selected_subject / selected_run
            dataframe = load_run_dataframe(str(selected_file))
            figure_title = "Mock BIDS Clinical Multi-Channel iEEG Review"
            record_label = f"{selected_dataset} / {selected_subject} / {selected_run}"
            signal_summary = (
                f"Mock recording, {config.channel_count} channels, "
                f"{config.sample_rate_hz} Hz, {config.duration_seconds} seconds."
            )
            sampling_frequency = float(config.sample_rate_hz)

        else:
            selected_dataset = "OpenNeuro ds004100"
            real_subject, real_session, real_task, real_run = sync_real_selection_state(
                real_records, st.session_state
            )

            real_subjects = sorted({record.subject for record in real_records})
            selected_subject = st.selectbox(
                "Select Subject",
                options=real_subjects,
                key="real_subject",
                index=real_subjects.index(real_subject),
            )

            real_sessions = sorted(
                {record.session for record in real_records if record.subject == selected_subject}
            )
            if st.session_state.get("real_session") not in real_sessions:
                st.session_state["real_session"] = real_sessions[0]
            selected_session = st.selectbox(
                "Select Session",
                options=real_sessions,
                key="real_session",
                index=real_sessions.index(st.session_state["real_session"]),
            )

            real_tasks = sorted(
                {
                    record.task
                    for record in real_records
                    if record.subject == selected_subject
                    and record.session == selected_session
                }
            )
            if st.session_state.get("real_task") not in real_tasks:
                st.session_state["real_task"] = real_tasks[0]
            selected_task = st.selectbox(
                "Select Task",
                options=real_tasks,
                key="real_task",
                format_func=_normalize_task_label,
                index=real_tasks.index(st.session_state["real_task"]),
            )

            real_runs = sorted(
                {
                    record.run
                    for record in real_records
                    if record.subject == selected_subject
                    and record.session == selected_session
                    and record.task == selected_task
                }
            )
            if st.session_state.get("real_run") not in real_runs:
                st.session_state["real_run"] = real_runs[0]
            selected_run = st.selectbox(
                "Select Run",
                options=real_runs,
                key="real_run",
                index=real_runs.index(st.session_state["real_run"]),
            )

            selected_record = find_real_record(
                real_records,
                selected_subject,
                selected_session,
                selected_task,
                selected_run,
            )
            events_df = load_events_dataframe(selected_record.events_path)
            detection_windows = _extract_detection_windows(events_df)
            display_start_seconds, display_window_seconds = _compute_display_window(
                detection_windows
            )
            try:
                dataframe, edf_metadata = load_real_edf_segment(
                    str(selected_record.ieeg_path),
                    max_channels=config.default_real_channel_limit,
                    start_seconds=display_start_seconds,
                    window_seconds=display_window_seconds,
                )
            except RuntimeError as exc:
                st.error(str(exc))
                return

            channels_df = load_channels_dataframe(selected_record.channels_path)
            electrodes_df = load_electrodes_dataframe(selected_record.electrodes_path)
            if selected_record.coordsystem_path and selected_record.coordsystem_path.exists():
                coordsystem_text = json.dumps(
                    json.loads(selected_record.coordsystem_path.read_text()),
                    indent=2,
                )

            figure_title = "OpenNeuro ds004100 / HUP060 Clinical iEEG Review"
            record_label = (
                f"{selected_dataset} / {selected_subject} / {selected_session} / "
                f"{selected_task} / {selected_run}"
            )
            signal_summary = (
                f"EDF signal preview, {edf_metadata['displayed_channels']} of "
                f"{edf_metadata['total_channels']} channels shown, "
                f"{edf_metadata['sampling_frequency']:.0f} Hz, "
                f"displaying {edf_metadata['display_start_seconds']:.1f}s-"
                f"{edf_metadata['display_end_seconds']:.1f}s "
                f"from a {edf_metadata['total_duration_seconds']:.1f}s recording."
            )
            sampling_frequency = float(edf_metadata["sampling_frequency"])

        st.markdown("---")
        st.metric("Annotated Runs", len(st.session_state["current_annotations"]))
        if selected_source == "Mock BIDS":
            st.metric("Datasets", len(mock_bids_tree))
        else:
            st.metric("Real EDF Runs", len(real_records))
        if st.button("Clear Session Audit Data", use_container_width=True):
            clear_feedback_state()
            st.rerun()

    if dataframe is None:
        st.error("No signal data is currently loaded.")
        return

    analysis_result: AnalysisResult = run_algorithm(
        algorithm_name,
        dataframe,
        sampling_frequency,
        config,
        algorithm_settings,
    )
    algorithm_alert_windows = analysis_result.alert_windows
    reference_windows: list[dict[str, float | str]] = []
    if detection_windows:
        reference_windows = [
            {
                "start_sec": start_sec,
                "end_sec": end_sec,
                "label": "Clinical Reference: Event TSV",
            }
            for start_sec, end_sec, _label in detection_windows
        ]
    if not algorithm_alert_windows and detection_windows:
        algorithm_alert_windows = [
            {
                "start_sec": start_sec,
                "end_sec": end_sec,
                "label": "AI Alert: Event TSV Fallback",
                "score": None,
            }
            for start_sec, end_sec, _label in detection_windows
        ]

    header_col, meta_col = st.columns([3.1, 1.9])
    with header_col:
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-title">Waveform Workspace</div>
                <p class="panel-subtitle">{signal_summary}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with meta_col:
        _render_current_context_card(record_label)

    waveform_col, suspicious_col = st.columns([2.5, 1.0])
    with waveform_col:
        figure = build_waveform_figure(
            dataframe,
            config,
            alert_windows=algorithm_alert_windows,
            reference_windows=reference_windows,
            alert_color=_algorithm_alert_color(algorithm_name, algorithm_settings.fc_metric),
            title=figure_title,
        )
        st.plotly_chart(figure, use_container_width=True, config={"displaylogo": False})
    with suspicious_col:
        st.markdown("#### Top Suspicious Windows")
        if (
            analysis_result.suspicious_windows is not None
            and not analysis_result.suspicious_windows.empty
        ):
            suspicious_windows = analysis_result.suspicious_windows.copy()
            suspicious_windows["rank"] = suspicious_windows.index + 1
            suspicious_windows = suspicious_windows[
                ["rank", "window_start_sec", "window_end_sec", "window_score"]
            ].rename(
                columns={
                    "window_start_sec": "start_sec",
                    "window_end_sec": "end_sec",
                }
            )
            st.dataframe(suspicious_windows, use_container_width=True, hide_index=True)
        else:
            st.caption("No ranked suspicious windows for this algorithm.")

    st.markdown("#### Algorithm Analysis")
    st.caption(analysis_result.narrative)

    if analysis_result.score_timeseries is not None and not analysis_result.score_timeseries.empty:
        score_col, summary_col = st.columns([2.1, 1.2])
        with score_col:
            score_figure = build_score_figure(
                analysis_result.score_timeseries,
                title=f"{algorithm_name} Sliding-Window Score",
                y_axis_title=algorithm_name,
                threshold_value=analysis_result.alert_threshold_value,
            )
            st.plotly_chart(score_figure, use_container_width=True, config={"displaylogo": False})
        with summary_col:
            if analysis_result.channel_summary is not None and not analysis_result.channel_summary.empty:
                st.dataframe(
                    analysis_result.channel_summary.head(10),
                    use_container_width=True,
                    hide_index=True,
                )
    elif analysis_result.connectivity_matrix is not None:
        fc_col, fc_summary_col = st.columns([2.1, 1.2])
        with fc_col:
            fc_figure = build_connectivity_heatmap(analysis_result.connectivity_matrix)
            st.plotly_chart(fc_figure, use_container_width=True, config={"displaylogo": False})
        with fc_summary_col:
            if analysis_result.channel_summary is not None and not analysis_result.channel_summary.empty:
                st.dataframe(
                    analysis_result.channel_summary.head(10),
                    use_container_width=True,
                    hide_index=True,
                )

    if selected_source != "Mock BIDS":
        real_info_col1, real_info_col2 = st.columns(2)
        with real_info_col1:
            st.markdown("#### Real BIDS Metadata")
            metadata_rows = [
                {"field": "Dataset", "value": selected_dataset},
                {"field": "Subject", "value": selected_subject},
                {"field": "Session", "value": selected_session},
                {"field": "Task", "value": selected_task},
                {"field": "Run", "value": selected_run},
            ]
            if events_df is not None:
                metadata_rows.append({"field": "Events Sidecar", "value": "Available"})
            else:
                metadata_rows.append({"field": "Events Sidecar", "value": "Missing"})
            if channels_df is not None:
                metadata_rows.append({"field": "Channels Sidecar", "value": "Available"})
            else:
                metadata_rows.append({"field": "Channels Sidecar", "value": "Missing"})
            if electrodes_df is not None:
                metadata_rows.append({"field": "Electrodes Sidecar", "value": "Available"})
            else:
                metadata_rows.append({"field": "Electrodes Sidecar", "value": "Missing"})
            st.dataframe(pd.DataFrame(metadata_rows), use_container_width=True, hide_index=True)

        with real_info_col2:
            if events_df is not None and not events_df.empty:
                st.markdown("#### Event Annotations")
                st.dataframe(events_df, use_container_width=True, hide_index=True)
            elif channels_df is not None and not channels_df.empty:
                st.markdown("#### Channel Status Preview")
                preview_columns = [
                    column
                    for column in ["name", "sampling_frequency", "status", "status_description"]
                    if column in channels_df.columns
                ]
                st.dataframe(
                    channels_df[preview_columns].head(12),
                    use_container_width=True,
                    hide_index=True,
                )

        if electrodes_df is not None and not electrodes_df.empty:
            st.markdown("#### Electrode Coordinates Preview")
            st.dataframe(electrodes_df.head(12), use_container_width=True, hide_index=True)
        if coordsystem_text:
            with st.expander("Coordinate System JSON"):
                st.code(coordsystem_text, language="json")

    st.subheader("Human-in-the-Loop Review Panel")
    st.write(f"Review target: `{record_label}`")

    review_run_id = (
        f"{selected_session}:{selected_task}:{selected_run}" if selected_session else selected_run
    )
    button_col1, button_col2, button_col3 = st.columns([1, 1, 2.2])
    with button_col1:
        if st.button("Approve (True Positive)", type="primary", use_container_width=True):
            upsert_feedback_entry(selected_dataset, selected_subject, review_run_id, "True Positive")
    with button_col2:
        if st.button("Reject (False Positive)", use_container_width=True):
            upsert_feedback_entry(selected_dataset, selected_subject, review_run_id, "False Positive")
    with button_col3:
        st.info(
            "Current annotations are deduplicated per dataset/subject/run, while every change is preserved in the audit history."
        )

    feedback_message = st.session_state.get("feedback_message")
    if feedback_message:
        level, message = feedback_message
        getattr(st, level)(message)

    current_annotations = current_annotations_as_rows()
    feedback_history = feedback_history_as_rows()

    st.markdown("#### Current BIDS Annotations")
    if current_annotations:
        st.dataframe(
            pd.DataFrame(current_annotations)[
                ["dataset", "subject", "run", "verdict", "created_at", "updated_at"]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No annotations submitted yet.")

    st.markdown("#### Annotation Review History")
    if feedback_history:
        st.dataframe(
            pd.DataFrame(feedback_history)[
                [
                    "dataset",
                    "subject",
                    "run",
                    "previous_verdict",
                    "verdict",
                    "event_type",
                    "changed_at",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No history events yet.")

    export_col1, export_col2 = st.columns(2)
    with export_col1:
        st.download_button(
            "Export BIDS Annotations (JSON)",
            data=feedback_as_json(current_annotations, feedback_history),
            file_name="bids_annotations_audit_log.json",
            mime="application/json",
            use_container_width=True,
        )
    with export_col2:
        st.download_button(
            "Export BIDS Annotations (CSV)",
            data=feedback_as_csv(current_annotations),
            file_name="bids_annotations_current.csv",
            mime="text/csv",
            use_container_width=True,
        )
