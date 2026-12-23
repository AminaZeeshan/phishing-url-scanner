from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scanner import sidecar  # noqa: E402
from scanner.engine import Scanner  # noqa: E402


@pytest.fixture(scope="session")
def scanner():
    return Scanner()


@pytest.fixture(scope="session")
def playbook():
    return sidecar.Playbook()
