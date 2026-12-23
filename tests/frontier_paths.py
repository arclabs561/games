"""Optional, pinned integration dependencies configured by the test runner."""

import os
from pathlib import Path

EMERALD_ROOT = Path(os.environ.get("POKEEMERALD_SOURCE", "/tmp/frontier-pret"))
SHOWDOWN_ROOT = Path(os.environ.get("SHOWDOWN_SIM", "/tmp/p3-dome/pokemon-showdown/dist/sim"))
