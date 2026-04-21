from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from src.dataset.pytorch_dataset import AtlasGraphDataset
from src.models.graph_encoder import SimplePOIGCN


def train():
    ds = AtlasGraphDataset("data/processed/S1/samples.pt")
    loader = DataLoader(ds, batch_size=2, shuffle=True)

    sample0 = ds[0]
    model = SimplePOIGCN(in_dim=sample0.x.shape[1], hidden_dim=64)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(20):
        total_loss = 0.0
        for batch in loader:
            optim.zero_grad()
            node_logits = model(batch)
            loss = F.cross_entropy(node_logits, batch.y_node)
            loss.backward()
            optim.step()
            total_loss += float(loss.item())

        print(f"epoch={epoch} loss={total_loss:.4f}")


if __name__ == "__main__":
    train()