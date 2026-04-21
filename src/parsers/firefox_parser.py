from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterator


LINE_RE = re.compile(
    r'^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+ UTC) - '
    r'\[(?P<thread>.*?)\]: (?P<level>\S+?)/(?P<component>\S+)\s+(?P<message>.*)$'
)


class FirefoxLogParser:
    def parse(self, path: str | Path) -> Iterator[Dict]:
        for idx, line in enumerate(Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()):
            m = LINE_RE.match(line)
            if not m:
                continue
            d = m.groupdict()
            d["line_no"] = idx + 1
            yield d