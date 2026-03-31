from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ieeg_bids_app.audit import build_annotation_key


def test_build_annotation_key() -> None:
    assert (
        build_annotation_key("Omni-iEEG", "sub-01", "run-01_ieeg.csv")
        == "Omni-iEEG::sub-01::run-01_ieeg.csv"
    )
