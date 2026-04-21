from __future__ import annotations

import re
from typing import List

import torch

from src.graph.graph_builder import NodeRecord, EdgeRecord


NODE_TYPES = ["process", "file", "ip", "domain", "url", "user", "host"]
NODE_TYPE_TO_ID = {t: i for i, t in enumerate(NODE_TYPES)}


def is_windows_system_path(path: str) -> int:
    s = path.lower()
    return int(s.startswith("c:\\windows") or s.startswith("c:\\program files"))


def suspicious_process_name(name: str) -> int:
    s = name.lower()
    bad = ["powershell", "cmd.exe", "rundll32", "wscript", "cscript"]
    return int(any(b in s for b in bad))


def build_node_feature_matrix(nodes: List[NodeRecord]) -> torch.Tensor:
    feats = []
    for n in nodes:
        type_id = NODE_TYPE_TO_ID.get(n.type, 0)
        name = n.name or ""
        attrs = n.attrs or {}

        path = attrs.get("path", name)
        feat = [
            float(type_id),
            float(len(name)),
            float(name.lower().endswith(".exe")),
            float(is_windows_system_path(path)),
            float(suspicious_process_name(name)),
        ]
        feats.append(feat)

    return torch.tensor(feats, dtype=torch.float)


def build_edge_index_and_attr(edges: List[EdgeRecord]):
    edge_index = torch.tensor([[e.src for e in edges], [e.dst for e in edges]], dtype=torch.long)
    edge_label = torch.tensor([e.label for e in edges], dtype=torch.long)
    return edge_index, edge_label