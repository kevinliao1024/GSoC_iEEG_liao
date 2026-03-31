# Suggested Expansion Plan

This repository now uses a modular layout so the Streamlit entrypoint stays thin and domain logic has a clear home.

## Current Modules

- `config.py`: central application paths and constants
- `mock_data.py`: mock BIDS dataset generation
- `bids.py`: BIDS-like directory discovery and CSV loading
- `visualization.py`: Plotly waveform rendering and anomaly overlays
- `audit.py`: session audit state, deduplicated annotations, history export
- `main.py`: Streamlit composition layer

## Good Places For Future Features

- `src/ieeg_bids_app/persistence.py`: write annotations to JSON, CSV, or SQLite
- `src/ieeg_bids_app/models.py`: plug in detector backends such as Epileptor-DMD
- `src/ieeg_bids_app/bids_validation.py`: BIDS compliance checks
- `src/ieeg_bids_app/components/`: reusable Streamlit UI sections
- `src/ieeg_bids_app/api/`: future FastAPI service if you split frontend and backend
