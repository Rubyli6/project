from __future__ import annotations

import argparse
import random
from collections import deque
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd
import torch
from torch_geometric.data import Data
from tqdm import tqdm


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)


def k_hop_subgraph_with_distance(
    center: int,
    adj: Dict[int, Set[int]],
    k: int = 2,
    max_nodes: int = 2000,
) -> Tuple[Set[int], Dict[int, int]]:
    visited = set([center])
    dist_map = {center: 0}
    frontier = deque([(center, 0)])

    while frontier:
        node, dist = frontier.popleft()
        if dist >= k:
            continue

        for nei in adj.get(node, []):
            if nei not in visited:
                visited.add(nei)
                dist_map[nei] = dist + 1
                if len(visited) >= max_nodes:
                    return visited, dist_map
                frontier.append((nei, dist + 1))

    return visited, dist_map


NODE_TYPE_MAP = {
    "process": 0,
    "file": 1,
    "domain": 2,
    "ip": 3,
    "url": 4,
}

EDGE_TYPE_MAP = {
    "file_read": 0,
    "file_write": 1,
    "file_access": 2,
    "net_connect": 3,
    "dns_resolve": 4,
    "http_request": 5,
    "url_to_domain": 6,
}


def build_node_features(df: pd.DataFrame):
    feats = []
    for _, r in df.iterrows():
        feats.append([
            float(NODE_TYPE_MAP.get(r["type"], -1)),
            float(r["feat_name_len"]),
            float(r["feat_is_exe"]),
            float(r["feat_is_system_path"]),
            float(r["feat_is_user_path"]),
            float(r["feat_is_downloads_path"]),
            float(r["feat_is_suspicious_name"]),
            float(r["feat_degree"]),
            float(r["feat_dist_to_poi"]),
            float(r["feat_is_poi"]),
            float(r["feat_is_1hop"]),
        ])
    return torch.tensor(feats, dtype=torch.float)


def choose_negative_pois(nodes: pd.DataFrame, num_needed: int, min_degree: int = 2) -> List[int]:
    cand = nodes[
        (nodes["label_strict"] == 0) &
        (nodes["type"].isin(["process", "file", "url", "domain"])) &
        (nodes["feat_degree"] >= min_degree)
    ].copy()

    cand["priority"] = 0
    cand.loc[cand["type"] == "process", "priority"] += 3
    cand.loc[cand["type"] == "file", "priority"] += 2
    cand.loc[cand["type"] == "domain", "priority"] += 2
    cand.loc[cand["type"] == "url", "priority"] += 1

    cand["priority"] += cand["feat_is_user_path"].fillna(0)
    cand["priority"] += cand["feat_is_downloads_path"].fillna(0)
    cand["priority"] += cand["feat_is_suspicious_name"].fillna(0)

    cand = cand.sort_values(["priority", "feat_degree"], ascending=False)

    neg_ids = cand["node_id"].tolist()
    random.shuffle(neg_ids)
    return neg_ids[:num_needed]


def build_sample_for_poi(
    poi: int,
    poi_label: int,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    adj: Dict[int, Set[int]],
    k_hop: int,
    max_nodes: int,
):
    sub_nodes_set, dist_map = k_hop_subgraph_with_distance(
        poi,
        adj,
        k=k_hop,
        max_nodes=max_nodes,
    )

    sub_df = nodes[nodes["node_id"].isin(sub_nodes_set)].copy()
    sub_df = sub_df.sort_values("node_id").reset_index(drop=True)

    if len(sub_df) == 0:
        return None

    # add distance-based features
    sub_df["feat_dist_to_poi"] = sub_df["node_id"].map(lambda x: dist_map.get(int(x), k_hop + 1))
    sub_df["feat_is_poi"] = sub_df["node_id"].map(lambda x: int(int(x) == int(poi)))
    sub_df["feat_is_1hop"] = sub_df["feat_dist_to_poi"].map(lambda d: int(d == 1))

    ordered_node_ids = sub_df["node_id"].tolist()
    id_map = {nid: i for i, nid in enumerate(ordered_node_ids)}
    ordered_node_id_set = set(ordered_node_ids)

    sub_edges = edges[
        edges["src"].isin(ordered_node_id_set) &
        edges["dst"].isin(ordered_node_id_set)
    ].copy()

    if len(sub_edges) == 0:
        return None

    edge_index_list = []
    edge_type_list = []

    for _, r in sub_edges.iterrows():
        src = int(r["src"])
        dst = int(r["dst"])
        if src not in id_map or dst not in id_map:
            continue

        edge_index_list.append([id_map[src], id_map[dst]])
        edge_type_list.append(int(EDGE_TYPE_MAP.get(r["edge_type"], -1)))

    if not edge_index_list:
        return None

    edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_type_list, dtype=torch.long)

    x = build_node_features(sub_df)
    y = torch.tensor(sub_df["label_strict"].values, dtype=torch.long)

    poi_mask = torch.zeros(len(sub_df), dtype=torch.bool)
    poi_idx = id_map[int(poi)]
    poi_mask[poi_idx] = True

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_type=edge_type,
        y=y,
        poi_mask=poi_mask,
    )

    data.poi_global_id = int(poi)
    data.graph_label = int(poi_label)
    data.num_pos_nodes = int(y.sum().item())
    data.num_nodes_in_sample = int(len(sub_df))
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", required=True)
    parser.add_argument("--edges", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k-hop", type=int, default=2)
    parser.add_argument("--max-nodes", type=int, default=1000)
    parser.add_argument("--neg-ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-neg-degree", type=int, default=2)
    args = parser.parse_args()

    set_seed(args.seed)

    nodes = pd.read_parquet(args.nodes)
    edges = pd.read_parquet(args.edges)

    adj: Dict[int, Set[int]] = {}
    for _, r in edges.iterrows():
        u = int(r["src"])
        v = int(r["dst"])
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    pos_pois = nodes[nodes["label_strict"] == 1]["node_id"].tolist()
    num_neg = int(len(pos_pois) * args.neg_ratio)
    neg_pois = choose_negative_pois(nodes, num_neg, min_degree=args.min_neg_degree)

    print("Positive POIs:", len(pos_pois))
    print("Negative POIs:", len(neg_pois))

    samples: List[Data] = []

    all_pois = [(int(p), 1) for p in pos_pois] + [(int(p), 0) for p in neg_pois]
    random.shuffle(all_pois)

    for poi, poi_label in tqdm(all_pois, desc="Building samples"):
        data = build_sample_for_poi(
            poi=poi,
            poi_label=poi_label,
            nodes=nodes,
            edges=edges,
            adj=adj,
            k_hop=args.k_hop,
            max_nodes=args.max_nodes,
        )
        if data is not None:
            samples.append(data)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, out_path)

    print(f"\nSaved {len(samples)} samples to {out_path}")

    if samples:
        num_pos_graphs = sum(int(s.graph_label) for s in samples)
        num_neg_graphs = len(samples) - num_pos_graphs
        avg_nodes = sum(int(s.num_nodes_in_sample) for s in samples) / len(samples)
        avg_pos_nodes = sum(int(s.num_pos_nodes) for s in samples) / len(samples)

        print(f"Positive graph samples: {num_pos_graphs}")
        print(f"Negative graph samples: {num_neg_graphs}")
        print(f"Average nodes/sample: {avg_nodes:.2f}")
        print(f"Average positive nodes/sample: {avg_pos_nodes:.2f}")
        print("Example sample:", samples[0])
        print("Feature dim:", samples[0].x.shape[1])


if __name__ == "__main__":
    main()