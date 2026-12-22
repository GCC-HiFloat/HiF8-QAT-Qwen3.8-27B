"""Format current reports and collect per-device memory samples."""
from __future__ import annotations

import json
import re


def format_markdown(text):
    """Normalize report tables and spacing while preserving fenced examples."""
    lines = []
    fence = None
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            if fence is None:
                fence = marker[1]
            elif marker[1][0] == fence[0] and len(marker[1]) >= len(fence):
                fence = None
            lines.append(line)
            continue
        if fence is None:
            line = line.rstrip()
            if re.fullmatch(r"\|(?:\s*:?-+:?\s*\|)+", line):
                line = "| " + " | ".join(cell.strip() for cell in line.strip("|").split("|")) + " |"
            if not line and (not lines or not lines[-1]):
                continue
        lines.append(line)
    return "\n".join(lines).rstrip() + "\n"


def memory_samples(path):
    peaks, samples = {}, 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            samples += 1
            for device in row["devices"]:
                key = device["device"]
                peaks[key] = max(peaks.get(key, 0), device["hbm_used_mib"])
    if set(peaks) != set(range(16)):
        raise ValueError("Incomplete device memory telemetry")
    return peaks, samples
