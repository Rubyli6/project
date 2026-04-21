from __future__ import annotations

import random
from typing import List

from src.graph.graph_builder import NodeRecord


def sample_pois(nodes: List[NodeRecord], num_pois: int = 3) -> List[int]:
    """
    Prefer suspicious/malicious nodes if available, fallback to random process/file/domain.
    """
    candidates = [n.node_id for n in nodes if n.type in {"process", "file", "domain", "ip"}]
    if not candidates:
        return []

    random.shuffle(candidates)
    return candidates[:num_pois]