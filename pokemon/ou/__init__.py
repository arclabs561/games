"""The Gen 3 OU player, which is kept elsewhere.

Its code is not in this repository. Where you have it, OU_HOME names its folder, and `pokemon.ou.serve` and the rest are imported
from there as if they were here.
"""

import os
from pathlib import Path

if home := os.environ.get("OU_HOME"):
    if not Path(home, "serve.py").is_file():
        raise ImportError(f"OU_HOME is {home}, which does not hold the player")
    __path__.append(home)
else:

    def __getattr__(name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        raise ImportError(f"pokemon.ou.{name} is not in this repository; OU_HOME names its folder")
