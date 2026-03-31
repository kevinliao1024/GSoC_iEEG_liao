from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ieeg_bids_app.bids import discover_bids_tree


def test_discover_bids_tree_returns_dict_for_missing_root(tmp_path: Path) -> None:
    assert discover_bids_tree(tmp_path / "missing") == {}
