"""Utilities to locate and import CARLA PythonAPI on Windows/Linux."""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
from typing import Optional


def _append_path(path: Path) -> None:
    """Append a path to sys.path once."""
    resolved = str(path)
    if path.exists() and resolved not in sys.path:
        sys.path.append(resolved)


def _discover_carla_root(explicit_root: Optional[str] = None) -> Optional[Path]:
    candidates = []

    if explicit_root:
        candidates.append(Path(explicit_root))

    for env_name in ("CARLA_ROOT", "CARLA_HOME"):
        value = os.getenv(env_name)
        if value:
            candidates.append(Path(value))

    default_patterns = [
        r"C:\CARLA_*",
        r"D:\CARLA_*",
        r"C:\Users\Public\CARLA_*",
        r"D:\Tools\CARLA_*",
    ]
    for pattern in default_patterns:
        candidates.extend(Path(match) for match in glob.glob(pattern))

    unique_candidates = []
    seen = set()
    for candidate in candidates:
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(candidate)

    for candidate in unique_candidates:
        python_api = candidate / "PythonAPI" / "carla"
        if python_api.exists():
            return candidate
    return None


def setup_carla_paths(carla_root: Optional[str] = None) -> Path:
    """Locate CARLA installation and append required Python paths."""
    root = _discover_carla_root(carla_root)
    if root is None:
        raise RuntimeError(
            "CARLA PythonAPI not found. Set --carla-root or CARLA_ROOT to your CARLA install."
        )

    py_api_root = root / "PythonAPI" / "carla"
    dist_dir = py_api_root / "dist"
    egg_candidates = sorted(dist_dir.glob("carla-*.egg"))

    if egg_candidates:
        _append_path(egg_candidates[-1])

    _append_path(py_api_root)
    _append_path(root / "PythonAPI")

    return root


def import_carla(carla_root: Optional[str] = None):
    """Import carla as a normal library first, then fallback to CARLA_ROOT path bootstrap."""
    try:
        import carla  # type: ignore
        return carla
    except ImportError:
        pass

    setup_carla_paths(carla_root)
    try:
        import carla  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Failed to import `carla` as a library. "
            "Please install/activate a Python env with CARLA package, "
            "or set --carla-root/CARLA_ROOT to CARLA PythonAPI path, "
            "and verify Python version matches the CARLA build."
        ) from exc
    return carla
