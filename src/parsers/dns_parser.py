from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator


class DNSLogParser:
    def parse(self, path: str | Path) -> Iterator[Dict]:
        for idx, line in enumerate(Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()):
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue

            yield {
                "line_no": idx + 1,
                "timestamp_raw": parts[0],
                "query": parts[1],
                "answer": parts[2],
                "raw_line": line,
            }