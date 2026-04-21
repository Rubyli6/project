from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Set

from src.types import UnifiedEvent


def load_ground_truth_artifacts(scenario_csv_path: str | Path) -> Dict[str, Set[str]]:
    """
    Placeholder:
    you need to adapt this to actual ATLAS scenario.csv columns.
    Return normalized artifact sets.
    """
    import csv

    gt = {
        "process": set(),
        "file": set(),
        "domain": set(),
        "ip": set(),
    }

    with open(scenario_csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            row_text = " ".join(row).lower()

            if ".exe" in row_text:
                for tok in row_text.split():
                    if tok.endswith(".exe"):
                        gt["process"].add(tok)
                        gt["file"].add(tok)

            if "." in row_text and any(tld in row_text for tld in [".com", ".xyz", ".org", ".net"]):
                for tok in row_text.replace(",", " ").split():
                    if "." in tok and not tok.endswith(".exe"):
                        if tok.count(".") >= 1 and not tok.replace(".", "").isdigit():
                            gt["domain"].add(tok.strip())

    return gt


def label_events(events: Iterable[UnifiedEvent], gt: Dict[str, Set[str]]) -> None:
    for ev in events:
        texts = []

        texts.append((ev.subject.name or "").lower())
        texts.append((ev.subject.value or "").lower())

        if ev.object is not None:
            texts.append((ev.object.name or "").lower())
            texts.append((ev.object.value or "").lower())

        hay = " ".join(texts)

        label = 0
        for proc in gt["process"]:
            if proc in hay:
                label = 1
        for fil in gt["file"]:
            if fil in hay:
                label = 1
        for dom in gt["domain"]:
            if dom in hay:
                label = 1
        for ip in gt["ip"]:
            if ip in hay:
                label = 1

        ev.label_malicious = label