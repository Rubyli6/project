from __future__ import annotations

from datetime import datetime


def normalize_time(s: str) -> str:
    s = s.strip()

    fmts = [
        "%m/%d/%Y %I:%M:%S %p",          # Windows export
        "%Y-%m-%d %H:%M:%S.%f UTC",      # Firefox
        "%Y-%m-%d %H:%M:%S UTC",
        "%Y-%m-%dT%H:%M:%S",
    ]

    for fmt in fmts:
        try:
            dt = datetime.strptime(s, fmt)
            return dt.isoformat()
        except ValueError:
            continue

    return s