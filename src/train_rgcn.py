from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import RGCNConv


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RGCNNodeClassifier(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_relations: int = 7,
        num_classes: int = 2,
    ):
        super().__init__()

        self.conv1 = RGCNConv(in_dim + 1, hidden_dim, num_relations=num_relations)
        self.conv2 = RGCNConv(hidden_dim, hidden_dim, num_relations=num_relations)
        self.conv3 = RGCNConv(hidden_dim, hidden_dim, num_relations=num_relations)

        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)

        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, data: Data) -> torch.Tensor:
        poi_feat = data.poi_mask.float().unsqueeze(-1)
        x = torch.cat([data.x, poi_feat], dim=-1)

        edge_type = data.edge_type.long()

        x = self.conv1(x, data.edge_index, edge_type)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.conv2(x, data.edge_index, edge_type)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.conv3(x, data.edge_index, edge_type)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.dropout(x)

        logits = self.head(x)
        return logits


def load_samples(path: str) -> List[Data]:
    return torch.load(path, weights_only=False)


def split_dataset(samples: List[Data], train_ratio=0.7, val_ratio=0.15):
    idx = list(range(len(samples)))
    random.shuffle(idx)

    n = len(idx)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    train_set = [samples[i] for i in train_idx]
    val_set = [samples[i] for i in val_idx]
    test_set = [samples[i] for i in test_idx]

    return train_set, val_set, test_set


def compute_class_weight(dataset: List[Data], device: torch.device, max_pos_weight: float = 20.0) -> torch.Tensor:
    pos = 0
    neg = 0
    for d in dataset:
        y = d.y
        pos += int((y == 1).sum().item())
        neg += int((y == 0).sum().item())

    pos = max(pos, 1)
    neg = max(neg, 1)

    w0 = 1.0
    raw_w1 = neg / pos
    w1 = min(max_pos_weight, raw_w1)

    return torch.tensor([w0, w1], dtype=torch.float, device=device)


def compute_metrics_from_counts(tp: int, fp: int, fn: int):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


@torch.no_grad()
def evaluate(model, loader, device, threshold: float = 0.5):
    model.eval()

    total_loss = 0.0
    total_nodes = 0
    tp = fp = fn = tn = 0

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)

        loss = F.cross_entropy(logits, batch.y)
        total_loss += float(loss.item()) * batch.num_nodes
        total_nodes += batch.num_nodes

        probs = F.softmax(logits, dim=-1)[:, 1]
        pred = (probs >= threshold).long()
        true = batch.y.long()

        tp += int(((pred == 1) & (true == 1)).sum().item())
        fp += int(((pred == 1) & (true == 0)).sum().item())
        fn += int(((pred == 0) & (true == 1)).sum().item())
        tn += int(((pred == 0) & (true == 0)).sum().item())

    precision, recall, f1 = compute_metrics_from_counts(tp, fp, fn)
    avg_loss = total_loss / max(total_nodes, 1)

    return {
        "loss": avg_loss,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "threshold": threshold,
    }


@torch.no_grad()
def collect_probs(model, loader, device):
    model.eval()
    all_probs = []
    all_true = []

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        probs = F.softmax(logits, dim=-1)[:, 1].detach().cpu()
        true = batch.y.detach().cpu()

        all_probs.append(probs)
        all_true.append(true)

    return torch.cat(all_probs), torch.cat(all_true)


@torch.no_grad()
def search_best_threshold(model, loader, device):
    probs, true = collect_probs(model, loader, device)

    best_thr = 0.5
    best_f1 = -1.0
    best_metrics = None

    for thr in [i / 100 for i in range(5, 100, 5)]:
        pred = (probs >= thr).long()

        tp = int(((pred == 1) & (true == 1)).sum().item())
        fp = int(((pred == 1) & (true == 0)).sum().item())
        fn = int(((pred == 0) & (true == 1)).sum().item())
        tn = int(((pred == 0) & (true == 0)).sum().item())

        precision, recall, f1 = compute_metrics_from_counts(tp, fp, fn)
        metrics = {
            "threshold": thr,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
            best_metrics = metrics

    return best_thr, best_metrics


def train_one_epoch(model, loader, optimizer, class_weight, device):
    model.train()

    total_loss = 0.0
    total_nodes = 0

    for batch in loader:
        batch = batch.to(device)

        optimizer.zero_grad()
        logits = model(batch)
        loss = F.cross_entropy(logits, batch.y, weight=class_weight)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * batch.num_nodes
        total_nodes += batch.num_nodes

    return total_loss / max(total_nodes, 1)


def save_json(obj: Dict, path: Path):
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pos-weight", type=float, default=20.0)
    parser.add_argument("--num-relations", type=int, default=7)
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_samples(args.samples)
    print(f"Loaded {len(samples)} samples")

    train_set, val_set, test_set = split_dataset(samples)
    print(f"Train={len(train_set)} Val={len(val_set)} Test={len(test_set)}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    in_dim = samples[0].x.shape[1]
    model = RGCNNodeClassifier(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        num_relations=args.num_relations,
    ).to(device)

    class_weight = compute_class_weight(
        train_set,
        device=device,
        max_pos_weight=args.max_pos_weight,
    )
    print("Class weight:", class_weight.tolist())

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_f1 = -1.0
    best_path = out_dir / "best_model.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, class_weight, device)
        val_metrics = evaluate(model, val_loader, device, threshold=0.5)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics,
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_p={val_metrics['precision']:.4f} | "
            f"val_r={val_metrics['recall']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "in_dim": in_dim,
                    "hidden_dim": args.hidden_dim,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "class_weight": class_weight.detach().cpu(),
                    "num_relations": args.num_relations,
                },
                best_path,
            )

    save_json({"history": history}, out_dir / "train_history.json")
    print(f"\nBest model saved to: {best_path}")

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    best_thr, val_best_metrics = search_best_threshold(model, val_loader, device)
    print("\nBest threshold from val:", best_thr)
    print("Val metrics at best threshold:")
    for k, v in val_best_metrics.items():
        print(f"{k}: {v}")

    test_metrics = evaluate(model, test_loader, device, threshold=best_thr)
    print("\n===== Test Metrics =====")
    for k, v in test_metrics.items():
        print(f"{k}: {v}")

    save_json(
        {
            "best_threshold": best_thr,
            "val_best_metrics": val_best_metrics,
            "test_metrics": test_metrics,
            "train_size": len(train_set),
            "val_size": len(val_set),
            "test_size": len(test_set),
            "max_pos_weight": args.max_pos_weight,
            "num_relations": args.num_relations,
        },
        out_dir / "final_metrics.json",
    )


if __name__ == "__main__":
    main()