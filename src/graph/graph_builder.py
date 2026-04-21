from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.types import UnifiedEvent


@dataclass
class NodeRecord:
    node_id: int
    key: str
    type: str
    name: str
    attrs: dict
    label: int = 0


@dataclass
class EdgeRecord:
    src: int
    dst: int
    edge_type: str
    timestamp: str
    attrs: dict
    label: int = 0


class GraphBuilder:
    def __init__(self) -> None:
        self.node_map: Dict[str, int] = {}
        self.nodes: List[NodeRecord] = []
        self.edges: List[EdgeRecord] = []

    def build(self, events: List[UnifiedEvent]) -> Tuple[List[NodeRecord], List[EdgeRecord]]:
        for ev in events:
            s_id = self._get_or_add_node(
                key=ev.subject.value,
                ntype=ev.subject.type,
                name=ev.subject.name or ev.subject.value,
                attrs=ev.subject.attrs,
                label=ev.label_malicious or 0,
            )

            if ev.object is not None:
                o_id = self._get_or_add_node(
                    key=ev.object.value,
                    ntype=ev.object.type,
                    name=ev.object.name or ev.object.value,
                    attrs=ev.object.attrs,
                    label=ev.label_malicious or 0,
                )

                self.edges.append(
                    EdgeRecord(
                        src=s_id,
                        dst=o_id,
                        edge_type=ev.event_type,
                        timestamp=ev.timestamp,
                        attrs={
                            "source": ev.source,
                            "action": ev.action,
                            "event_id": ev.event_id,
                        },
                        label=ev.label_malicious or 0,
                    )
                )

        return self.nodes, self.edges

    def _get_or_add_node(self, key: str, ntype: str, name: str, attrs: dict, label: int) -> int:
        if key in self.node_map:
            nid = self.node_map[key]
            self.nodes[nid].label = max(self.nodes[nid].label, label)
            return nid

        nid = len(self.nodes)
        self.node_map[key] = nid
        self.nodes.append(
            NodeRecord(
                node_id=nid,
                key=key,
                type=ntype,
                name=name,
                attrs=attrs,
                label=label,
            )
        )
        return nid