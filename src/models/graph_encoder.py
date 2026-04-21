from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class SimplePOIGCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.conv1 = GCNConv(in_dim + 1, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        self.node_head = nn.Linear(hidden_dim, 2)

    def forward(self, data):
        x = torch.cat([data.x, data.poi_mask.unsqueeze(-1)], dim=-1)
        x = self.conv1(x, data.edge_index)
        x = F.relu(x)
        x = self.conv2(x, data.edge_index)
        x = F.relu(x)

        node_logits = self.node_head(x)
        return node_logits