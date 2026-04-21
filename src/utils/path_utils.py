from __future__ import annotations

from pathlib import PureWindowsPath


def normalize_path(p: str | None) -> str | None:
    if not p:
        return None
    return str(PureWindowsPath(p.strip()))


def basename_or_self(p: str | None) -> str | None:
    if not p:
        return None
    try:
        return PureWindowsPath(p).name
    except Exception:
        return p


def hex_pid_to_int(s: str | None):
    if not s:
        return None
    s = s.strip().lower()
    try:
        if s.startswith("0x"):
            return int(s, 16)
        return int(s)
    except ValueError:
        return None