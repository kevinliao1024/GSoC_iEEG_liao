from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import streamlit as st


def init_session_state() -> None:
    st.session_state.setdefault("current_annotations", {})
    st.session_state.setdefault("feedback_history", [])
    st.session_state.setdefault("feedback_message", None)

    if "feedback_log" in st.session_state:
        del st.session_state["feedback_log"]


def build_annotation_key(dataset: str, subject: str, run: str) -> str:
    return f"{dataset}::{subject}::{run}"


def upsert_feedback_entry(dataset: str, subject: str, run: str, verdict: str) -> bool:
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    annotation_key = build_annotation_key(dataset, subject, run)
    previous_entry = st.session_state["current_annotations"].get(annotation_key)

    if previous_entry and previous_entry["verdict"] == verdict:
        st.session_state["feedback_message"] = (
            "info",
            f"No change recorded. Current annotation is already {verdict}.",
        )
        return False

    current_entry = {
        "annotation_key": annotation_key,
        "dataset": dataset,
        "subject": subject,
        "run": run,
        "verdict": verdict,
        "updated_at": timestamp,
    }
    if previous_entry:
        current_entry["created_at"] = previous_entry.get(
            "created_at", previous_entry["updated_at"]
        )
    else:
        current_entry["created_at"] = timestamp

    st.session_state["current_annotations"][annotation_key] = current_entry
    st.session_state["feedback_history"].append(
        {
            "annotation_key": annotation_key,
            "dataset": dataset,
            "subject": subject,
            "run": run,
            "verdict": verdict,
            "changed_at": timestamp,
            "event_type": "update" if previous_entry else "create",
            "previous_verdict": previous_entry["verdict"] if previous_entry else None,
        }
    )
    st.session_state["feedback_message"] = (
        "success" if verdict == "True Positive" else "warning",
        f"Current annotation updated to {verdict}.",
    )
    return True


def clear_feedback_state() -> None:
    st.session_state["current_annotations"] = {}
    st.session_state["feedback_history"] = []
    st.session_state["feedback_message"] = ("success", "Session audit data cleared.")


def current_annotations_as_rows() -> list[dict[str, str]]:
    annotations = list(st.session_state["current_annotations"].values())
    return sorted(annotations, key=lambda item: item["updated_at"], reverse=True)


def feedback_history_as_rows() -> list[dict[str, str]]:
    return list(reversed(st.session_state["feedback_history"]))


def feedback_as_json(
    current_annotations: list[dict[str, str]], feedback_history: list[dict[str, str]]
) -> str:
    return json.dumps(
        {
            "current_annotations": current_annotations,
            "feedback_history": feedback_history,
        },
        indent=2,
    )


def feedback_as_csv(log: list[dict[str, str]]) -> bytes:
    if not log:
        return pd.DataFrame(
            columns=[
                "annotation_key",
                "dataset",
                "subject",
                "run",
                "verdict",
                "created_at",
                "updated_at",
            ]
        ).to_csv(index=False).encode("utf-8")
    return pd.DataFrame(log).to_csv(index=False).encode("utf-8")
