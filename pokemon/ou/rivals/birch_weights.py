"""Checks Birch's published network and writes it in the form that its C++ reads: birch_weights.py FROM.npz TO.bin"""

import hashlib
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

SHA256 = "f397aac46d728d9d1685159cc83c46786961244a488ac4f6f31327ae870c8a00"
export = import_module("birch.nn.export")
assert hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() == SHA256, "not the file we know"
with np.load(sys.argv[1]) as saved:
    held = {name: saved[name] for name in saved.files}
# Beside the weights it holds a few words about the network, such as its size.
weights = {name: x for name, x in held.items() if x.dtype.kind == "f"}
about = {name: x for name, x in held.items() if name not in weights}
config = export.net_config({"size": "cs2"}, weights)
export.write(sys.argv[2], config, weights)
print(f"{sum(x.size for x in weights.values()):,} weights, {config}, noted: {about}")
