"""Settings every test needs before it imports a game."""

import os

# macOS defaults to a window backend, whose text measurements move SVG labels by a few
# hundredths of a point. The committed figures are drawn with Agg, as on Linux.
# An explicit MPLBACKEND still wins, and subprocesses inherit this one.
os.environ.setdefault("MPLBACKEND", "Agg")
