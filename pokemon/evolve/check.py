"""Play a few battles with one program and print only errors: check.py FILE"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pokemon.evolve.rounds import check

os.nice(19)
check(Path(sys.argv[1]))
