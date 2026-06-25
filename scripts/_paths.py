"""Make the `newlang` package importable from any script in this folder.

Every runnable script starts with `import _paths` (before importing newlang),
which puts the repo's src/ directory on the import path. This avoids having to
`pip install` the package while developing.
"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
