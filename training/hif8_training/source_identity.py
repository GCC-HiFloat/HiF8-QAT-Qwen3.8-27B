"""Resolve the supporting code used by evaluation tools."""
from pathlib import Path
from .benchmark_sources import ROOT


def verify_source(relative, expected=None, *, root=None):
    """Require the requested source file without binding it to a private snapshot."""
    path = Path(root or ROOT) / relative
    if not path.is_file():
        raise FileNotFoundError(path)
