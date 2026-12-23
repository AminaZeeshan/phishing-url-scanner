"""Single place where Member C imports Member A's and Member B's code.

Nothing in member_a_data/ or member_b_models/ is modified or copied: features and
model maths always come from the original files, so training and live scans agree.
"""
from pathlib import Path
import sys

MEMBER_C_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MEMBER_C_DIR.parent
MEMBER_A_SRC = PROJECT_ROOT / "member_a_data" / "src"

for _path in (str(PROJECT_ROOT), str(MEMBER_A_SRC)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import url_features  # noqa: E402  (Member A)

# The team's handoff matrices were built WITHOUT the optional `tldextract` package
# (rebuilding them without it is byte-identical; with it, it is not). If somebody has
# tldextract installed, subdomain_count would silently differ from training, so the
# built-in suffix table is always used here.
url_features._OFFLINE_EXTRACTOR = None

from member_b_models.evaluation.feature_attribution import feature_contributions  # noqa: E402
from member_b_models.models.logistic_regression import LogisticRegression  # noqa: E402
from member_b_models.models.neural_network import MLP  # noqa: E402

__all__ = [
    "MEMBER_C_DIR", "PROJECT_ROOT", "url_features",
    "feature_contributions", "LogisticRegression", "MLP",
]
