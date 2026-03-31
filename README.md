# I-EEG: BIDS-Compliant Clinical Workflow

Streamlit proof-of-concept for exploring BIDS-like intracranial EEG recordings, visualizing anomaly overlays, and capturing clinician-in-the-loop annotations.

## Project Structure

```text
iEEG_GSoC/
├── app.py
├── bids_mock_data/
├── docs/
├── src/
│   └── ieeg_bids_app/
│       ├── audit.py
│       ├── bids.py
│       ├── config.py
│       ├── main.py
│       ├── mock_data.py
│       ├── styles.py
│       └── visualization.py
├── tests/
├── requirements.txt
└── .gitignore
```

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Included Data

- `bids_mock_data/`: auto-generated lightweight mock BIDS-style EEG data
- `sub-HUP060/`: local reference BIDS subject folder from OpenNeuro `ds004100`

## Data Modes

- `Mock BIDS`: CSV-backed demo data generated locally for fast UI development
- `OpenNeuro ds004100 (Local)`: real BIDS-style iEEG discovery from local EDF files under `sub-*/ses-*/ieeg/`

The real-data mode currently reads local EDF recordings with `pyedflib`, detects seizure intervals from matching `events.tsv` sidecars when available, and previews electrode or channel metadata when present.

## Next Recommended Steps

- Persist annotations to disk instead of session only
- Add support for real BIDS sidecars such as `channels.tsv` and `events.tsv`
- Introduce a dedicated model inference service layer
- Add validation tests for BIDS folder parsing and export payloads
