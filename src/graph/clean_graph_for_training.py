from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import pandas as pd


DROP_EDGE_TYPES = {
    "proc_to_domain_hint",
}


def norm_str(x) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    if not s or s == "nan" or s == "NA":
        return None
    return s


def is_system_path(s: str) -> int:
    s = s.lower()
    return int(
        s.startswith(r"c:\windows")
        or s.startswith(r"c:\program files")
        or s.startswith(r"c:\program files (x86)")
    )


def is_user_path(s: str) -> int:
    return int(s.lower().startswith(r"c:\users"))


def is_downloads_path(s: str) -> int:
    return int(r"\downloads" in s.lower())


def suspicious_name(s: str) -> int:
    s = s.lower()
    keys = [
        "payload",
        "powershell",
        "cmd.exe",
        "rundll32",
        "winword",
        "msdt",
        "pypayload",
    ]
    return int(any(k in s for k in keys))


def add_node_features(nodes: pd.DataFrame) -> pd.DataFrame:
    nodes = nodes.copy()

    nodes["name"] = nodes["name"].fillna("")
    nodes["type"] = nodes["type"].fillna("unknown")

    nodes["feat_name_len"] = nodes["name"].apply(lambda x: len(str(x)))
    nodes["feat_is_exe"] = nodes["name"].apply(lambda x: int(str(x).lower().endswith(".exe")))
    nodes["feat_is_system_path"] = nodes["name"].apply(lambda x: is_system_path(str(x)))
    nodes["feat_is_user_path"] = nodes["name"].apply(lambda x: is_user_path(str(x)))
    nodes["feat_is_downloads_path"] = nodes["name"].apply(lambda x: is_downloads_path(str(x)))
    nodes["feat_is_suspicious_name"] = nodes["name"].apply(lambda x: suspicious_name(str(x)))

    return nodes


def clean_edges(edges: pd.DataFrame) -> pd.DataFrame:
    edges = edges.copy()

    edges = edges[~edges["edge_type"].isin(DROP_EDGE_TYPES)].copy()

    edges["timestamp"] = pd.to_datetime(edges["timestamp"], errors="coerce")
    edges["time_bucket"] = edges["timestamp"].dt.floor("1s")

    dedup_cols = ["scenario", "host", "src", "dst", "edge_type", "time_bucket"]
    edges = edges.drop_duplicates(subset=dedup_cols, keep="first").copy()

    # 可选：限制 http_request 数量，防止仍然太多
    http_mask = edges["edge_type"] == "http_request"
    http_edges = edges[http_mask].copy()
    other_edges = edges[~http_mask].copy()

    if len(http_edges) > 0:
        http_edges = (
            http_edges.sort_values(["scenario", "host", "timestamp"])
            .groupby(["scenario", "host", "src", "dst"], as_index=False, group_keys=False)
            .head(5)
        )

    edges = pd.concat([other_edges, http_edges], ignore_index=True)
    edges = edges.sort_values(["scenario", "host", "timestamp"], na_position="last").reset_index(drop=True)

    return edges


def recompute_node_degree(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    nodes = nodes.copy()

    out_deg = edges.groupby("src").size().rename("feat_out_degree")
    in_deg = edges.groupby("dst").size().rename("feat_in_degree")

    nodes = nodes.merge(out_deg, how="left", left_on="node_id", right_index=True)
    nodes = nodes.merge(in_deg, how="left", left_on="node_id", right_index=True)

    nodes["feat_out_degree"] = nodes["feat_out_degree"].fillna(0).astype(int)
    nodes["feat_in_degree"] = nodes["feat_in_degree"].fillna(0).astype(int)
    nodes["feat_degree"] = nodes["feat_out_degree"] + nodes["feat_in_degree"]

    return nodes


def save_summary(nodes: pd.DataFrame, edges: pd.DataFrame, out_dir: Path) -> None:
    summary = {
        "num_nodes": int(len(nodes)),
        "num_edges": int(len(edges)),
        "node_types": nodes["type"].value_counts().to_dict(),
        "edge_types": edges["edge_type"].value_counts().to_dict(),
    }
    with (out_dir / "clean_graph_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=str, required=True)
    parser.add_argument("--edges", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nodes = pd.read_parquet(args.nodes)
    edges = pd.read_parquet(args.edges)

    print(f"Raw nodes: {len(nodes)}")
    print(f"Raw edges: {len(edges)}")

    edges = clean_edges(edges)
    nodes = add_node_features(nodes)
    nodes = recompute_node_degree(nodes, edges)

    nodes_out = out_dir / "nodes.clean.parquet"
    edges_out = out_dir / "edges.clean.parquet"

    nodes.to_parquet(nodes_out, index=False)
    edges.to_parquet(edges_out, index=False)
    save_summary(nodes, edges, out_dir)

    print(f"Clean nodes: {len(nodes)}")
    print(f"Clean edges: {len(edges)}")
    print("\nEdge types:")
    print(edges["edge_type"].value_counts())
    print(f"\nSaved: {nodes_out}")
    print(f"Saved: {edges_out}")


if __name__ == "__main__":
    main()