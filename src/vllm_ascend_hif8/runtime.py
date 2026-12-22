"""Configure package-local Ascend custom OPP discovery."""

from __future__ import annotations

import os
from pathlib import Path

_OPP_ENVIRONMENT = "ASCEND_CUSTOM_OPP_PATH"
_LD_LIBRARY_ENVIRONMENT = "LD_LIBRARY_PATH"
_PACKAGE_ROOT = Path(__file__).resolve().parent


class PackagedOppUnavailable(RuntimeError):
    """Raised when the wheel has no usable package-local OPP payload."""


def packaged_vendor_roots() -> tuple[Path, ...]:
    """Return the package-local Ascend 910B vendor payload, if present."""
    vendor_root = _PACKAGE_ROOT / "vendor" / "ascend910b" / "vendors" / "vllm_ascend_hif8"
    return (vendor_root,) if vendor_root.is_dir() else ()


def configure_opp_path(*, required: bool = True) -> tuple[Path, ...]:
    """Prepend packaged vendor roots while preserving existing OPP paths.

    CANN discovers the TBE metadata through ``ASCEND_CUSTOM_OPP_PATH`` but
    resolves the accompanying ACLNN implementation with the dynamic linker.
    Add each vendor's ``op_api/lib`` directory to ``LD_LIBRARY_PATH`` at the
    same boundary so spawned vLLM workers see the complete custom-op package.
    """
    packaged = packaged_vendor_roots()
    existing = [entry for entry in os.environ.get(_OPP_ENVIRONMENT, "").split(os.pathsep) if entry]
    if required and not packaged and not existing:
        raise PackagedOppUnavailable(
            "the package-local Ascend HiFloat8 OPP payload is missing and "
            "ASCEND_CUSTOM_OPP_PATH is empty; build a wheel after building "
            "csrc/opp, or configure an external vendor path for a source-tree run"
        )

    entries: list[str] = []
    seen: set[str] = set()
    for entry in (*map(str, packaged), *existing):
        normalized = os.path.normpath(entry)
        if normalized not in seen:
            entries.append(entry)
            seen.add(normalized)
    if entries:
        os.environ[_OPP_ENVIRONMENT] = os.pathsep.join(entries)
        library_entries = [
            str(Path(entry) / "op_api" / "lib")
            for entry in entries
            if (Path(entry) / "op_api" / "lib").is_dir()
        ]
        existing_libraries = [
            entry
            for entry in os.environ.get(_LD_LIBRARY_ENVIRONMENT, "").split(os.pathsep)
            if entry
        ]
        merged_libraries: list[str] = []
        seen_libraries: set[str] = set()
        for entry in (*library_entries, *existing_libraries):
            normalized = os.path.normpath(entry)
            if normalized not in seen_libraries:
                merged_libraries.append(entry)
                seen_libraries.add(normalized)
        if merged_libraries:
            os.environ[_LD_LIBRARY_ENVIRONMENT] = os.pathsep.join(merged_libraries)
    return packaged
