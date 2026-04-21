from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd


EXE_RE = re.compile(r'([a-zA-Z0-9_\-\\/:.]+\.exe)\b', re.IGNORECASE)
IP_RE = re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b')
DOMAIN_RE = re.compile(r'\b([a-zA-Z0-9][a-zA-Z0-9\-\.]+\.[a-zA-Z]{2,})\b')


def norm_str(x) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    if not s or s in {"nan", "NA", "None"}:
        return None
    return s


def basename_win(path: str) -> str:
    path = path.replace("/", "\\")
    return path.split("\\")[-1].lower()


def normalize_artifact_token(x: str) -> str:
    return x.strip().strip('"').strip("'").lower()


def extract_gt_from_text(text: str) -> Dict[str, Set[str]]:
    text = text or ""
    out = {
        "exe_names": set(),
        "exe_paths": set(),
        "domains": set(),
        "ips": set(),
    }

    for m in EXE_RE.findall(text):
        tok = normalize_artifact_token(m)
        out["exe_paths"].add(tok)
        out["exe_names"].add(basename_win(tok))

    for m in DOMAIN_RE.findall(text):
        tok = normalize_artifact_token(m)
        # 避免把 .exe 之类误识别成域名
        if tok.endswith(".exe"):
            continue
        out["domains"].add(tok)

    for m in IP_RE.findall(text):
        out["ips"].add(normalize_artifact_token(m))

    return out


def merge_gt_dict(a: Dict[str, Set[str]], b: Dict[str, Set[str]]) -> Dict[str, Set[str]]:
    out = {}
    for k in a:
        out[k] = set(a[k]) | set(b[k])
    return out


def load_ground_truth_for_scenario(scenario_dir: Path) -> Dict[str, Set[str]]:
    """
    First version:
    search scenario directory recursively for csv/txt files and extract artifacts.
    """
    gt = {
        "exe_names": set(),
        "exe_paths": set(),
        "domains": set(),
        "ips": set(),
    }

    candidate_files = list(scenario_dir.rglob("*.csv")) + list(scenario_dir.rglob("*.txt"))

    for fp in candidate_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        cur = extract_gt_from_text(text)
        gt = merge_gt_dict(gt, cur)

    return gt


def build_all_ground_truth(data_root: Path, scenarios: List[str]) -> Dict[str, Dict[str, List[str]]]:
    all_gt = {}
    for sc in scenarios:
        sc_dir = data_root / sc
        gt = load_ground_truth_for_scenario(sc_dir)
        all_gt[sc] = {
            "exe_names": sorted(gt["exe_names"]),
            "exe_paths": sorted(gt["exe_paths"]),
            "domains": sorted(gt["domains"]),
            "ips": sorted(gt["ips"]),
        }
    return all_gt


def node_matches_gt(node_type: str, node_name: str, gt: Dict[str, Set[str]]) -> bool:
    s = (node_name or "").strip().lower()
    if not s:
        return False

    base = basename_win(s)

    if node_type == "process":
        if s in gt["exe_paths"] or base in gt["exe_names"]:
            return True

    elif node_type == "file":
        if s in gt["exe_paths"] or base in gt["exe_names"]:
            return True

    elif node_type == "domain":
        if s in gt["domains"]:
            return True

    elif node_type == "ip":
        if s in gt["ips"]:
            return True

    elif node_type == "url":
        # URL 命中域名即可弱匹配
        for d in gt["domains"]:
            if d and d in s:
                return True
        for ip in gt["ips"]:
            if ip and ip in s:
                return True

    return False


def label_nodes(nodes: pd.DataFrame, edges: pd.DataFrame, gt_all: Dict[str, Dict[str, List[str]]]) -> pd.DataFrame:
    nodes = nodes.copy()

    # 先从边中恢复每个 node 主要属于哪些 scenario
    src_map = edges.groupby("src")["scenario"].agg(lambda x: list(pd.unique(x.dropna()))).to_dict()
    dst_map = edges.groupby("dst")["scenario"].agg(lambda x: list(pd.unique(x.dropna()))).to_dict()

    node_scenarios = {}
    for nid in nodes["node_id"].tolist():
        scs = set(src_map.get(nid, [])) | set(dst_map.get(nid, []))
        node_scenarios[nid] = sorted(scs)

    labels = []
    matched_scenarios = []
    matched_artifacts = []

    gt_sets = {
        sc: {
            "exe_names": set(v["exe_names"]),
            "exe_paths": set(v["exe_paths"]),
            "domains": set(v["domains"]),
            "ips": set(v["ips"]),
        }
        for sc, v in gt_all.items()
    }

    for _, row in nodes.iterrows():
        nid = row["node_id"]
        ntype = norm_str(row.get("type")) or "unknown"
        name = norm_str(row.get("name")) or ""
        scs = node_scenarios.get(nid, [])

        label = 0
        hit_scenarios = []
        hit_art = []

        for sc in scs:
            gt = gt_sets.get(sc)
            if not gt:
                continue

            if node_matches_gt(ntype, name, gt):
                label = 1
                hit_scenarios.append(sc)

                lname = name.lower()
                base = basename_win(lname)
                if ntype in {"process", "file"}:
                    if lname in gt["exe_paths"]:
                        hit_art.append(lname)
                    elif base in gt["exe_names"]:
                        hit_art.append(base)
                elif ntype == "domain":
                    if lname in gt["domains"]:
                        hit_art.append(lname)
                elif ntype == "ip":
                    if lname in gt["ips"]:
                        hit_art.append(lname)
                elif ntype == "url":
                    for d in gt["domains"]:
                        if d in lname:
                            hit_art.append(d)
                    for ip in gt["ips"]:
                        if ip in lname:
                            hit_art.append(ip)

        labels.append(label)
        matched_scenarios.append(sorted(set(hit_scenarios)))
        matched_artifacts.append(sorted(set(hit_art)))

    nodes["label"] = labels
    nodes["label_scenarios"] = matched_scenarios
    nodes["label_artifacts"] = matched_artifacts
    return nodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--nodes", type=str, required=True)
    parser.add_argument("--edges", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    nodes = pd.read_parquet(args.nodes)
    edges = pd.read_parquet(args.edges)

    scenarios = sorted(pd.unique(edges["scenario"].dropna()))
    gt_all = build_all_ground_truth(data_root, scenarios)

    with (out_dir / "ground_truth_artifacts.json").open("w", encoding="utf-8") as f:
        json.dump(gt_all, f, ensure_ascii=False, indent=2)

    labeled_nodes = label_nodes(nodes, edges, gt_all)
    labeled_nodes.to_parquet(out_dir / "nodes.labeled.parquet", index=False)

    print("Saved:", out_dir / "nodes.labeled.parquet")
    print("Saved:", out_dir / "ground_truth_artifacts.json")

    print("\nLabel distribution:")
    print(labeled_nodes["label"].value_counts())

    print("\nPositive nodes by type:")
    print(labeled_nodes[labeled_nodes["label"] == 1]["type"].value_counts())

    print("\nSample positive nodes:")
    print(
        labeled_nodes[labeled_nodes["label"] == 1][
            ["node_id", "type", "name", "label_scenarios", "label_artifacts"]
        ].head(30)
    )


if __name__ == "__main__":
    main()