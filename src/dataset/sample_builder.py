from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from torch_geometric.data import Data

from src.graph.graph_builder import NodeRecord, EdgeRecord
from src.graph.graph_features import build_node_feature_matrix, build_edge_index_and_attr


@dataclass
class GraphSampleMeta:
    scenario: str
    poi_node_id: int


def build_pyg_sample(
    scenario_name: str,
    nodes: List[NodeRecord],
    edges: List[EdgeRecord],
    poi_node_id: int,
) -> Data:
    x = build_node_feature_matrix(nodes)
    edge_index, edge_label = build_edge_index_and_attr(edges)
    y_node = torch.tensor([n.label for n in nodes], dtype=torch.long)

    poi_mask = torch.zeros(len(nodes), dtype=torch.float)
    poi_mask[poi_node_id] = 1.0

    data = Data(
        x=x,
        edge_index=edge_index,
        y_node=y_node,
        y_edge=edge_label,
        poi_mask=poi_mask,
    )
    data.scenario = scenario_name
    data.poi_node_id = poi_node_id
    return data