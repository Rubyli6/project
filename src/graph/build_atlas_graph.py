from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from dateutil import parser as dtparser
from tqdm import tqdm


# -----------------------------
# Utils
# -----------------------------
def norm_str(x) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    if not s or s == "NA" or s == "nan":
        return None
    return s


def norm_ts(x) -> Optional[str]:
    x = norm_str(x)
    if not x:
        return None
    try:
        return dtparser.parse(x).isoformat()
    except Exception:
        return None


def safe_int(x) -> Optional[int]:
    x = norm_str(x)
    if not x:
        return None
    try:
        if x.lower().startswith("0x"):
            return int(x, 16)
        return int(float(x))
    except Exception:
        return None


def infer_scenario_host_from_path(path: Path, data_root: Path) -> Tuple[str, str]:
    rel = path.relative_to(data_root)
    parts = rel.parts
    # M1/h1/logs/firefox.txt
    # S1/logs/firefox.txt
    scenario = parts[0] if len(parts) >= 1 else "unknown"
    if len(parts) >= 4 and parts[2] == "logs":
        host = parts[1]
    elif len(parts) >= 2 and parts[1] == "logs":
        host = scenario
    else:
        host = "unknown"
    return scenario, host


# -----------------------------
# Node / Edge store
# -----------------------------
class GraphStore:
    def __init__(self):
        self.node2id: Dict[str, int] = {}
        self.nodes: List[Dict] = []
        self.edges: List[Dict] = []

    def add_node(self, ntype: str, key: str, name: Optional[str] = None, attrs: Optional[dict] = None) -> int:
        global_key = f"{ntype}:{key}"
        if global_key in self.node2id:
            return self.node2id[global_key]

        nid = len(self.nodes)
        self.node2id[global_key] = nid
        self.nodes.append({
            "node_id": nid,
            "type": ntype,
            "key": key,
            "name": name or key,
            "attrs": attrs or {},
        })
        return nid

    def add_edge(
        self,
        src: int,
        dst: int,
        edge_type: str,
        scenario: str,
        host: str,
        timestamp: Optional[str],
        attrs: Optional[dict] = None,
    ) -> None:
        self.edges.append({
            "src": src,
            "dst": dst,
            "edge_type": edge_type,
            "scenario": scenario,
            "host": host,
            "timestamp": timestamp,
            "attrs": attrs or {},
        })


# -----------------------------
# Build from merged file events
# -----------------------------
def add_file_events(graph: GraphStore, merged_csv: Path):
    df = pd.read_csv(merged_csv, low_memory=False)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Adding merged file events"):
        scenario = norm_str(row.get("scenario")) or "unknown"
        host = norm_str(row.get("host")) or "unknown"
        ts = norm_ts(row.get("timestamp_iso"))

        pid = safe_int(row.get("process_id_int"))
        pname = norm_str(row.get("process_name"))
        fname = norm_str(row.get("object_name"))
        etype = norm_str(row.get("event_type")) or "file_access"

        if pid is None or not pname or not fname:
            continue

        pkey = f"{host}|{pid}|{pname}"
        fkey = fname

        pnode = graph.add_node(
            "process",
            pkey,
            name=pname,
            attrs={"pid": pid, "host": host, "scenario": scenario},
        )
        fnode = graph.add_node(
            "file",
            fkey,
            name=fname,
            attrs={"path": fname},
        )

        graph.add_edge(
            pnode,
            fnode,
            etype,
            scenario=scenario,
            host=host,
            timestamp=ts,
            attrs={
                "accesses": norm_str(row.get("accesses")),
                "merged_count": safe_int(row.get("merged_count")),
                "source_event_ids": norm_str(row.get("source_event_ids")),
            },
        )


# -----------------------------
# Add 5156 network events
# -----------------------------
IP_PORT_RE = re.compile(r"(?P<ip>\d+\.\d+\.\d+\.\d+)(:(?P<port>\d+))?")


def extract_5156_network_edges(parsed_security_csv: Path, graph: GraphStore):
    df = pd.read_csv(parsed_security_csv, low_memory=False)

    df = df[df["event_id"] == 5156].copy()

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Adding 5156 net events"):
        scenario = norm_str(row.get("scenario")) or "unknown"
        host = norm_str(row.get("host")) or "unknown"
        ts = norm_ts(row.get("timestamp_iso"))

        pname = norm_str(row.get("process_name"))
        pid = safe_int(row.get("process_id_int"))
        raw_msg = norm_str(row.get("raw_message")) or ""

        if pid is None or not pname:
            continue

        # 5156 raw message usually includes Source/Destination Address and Port
        dst_ip = None
        dst_port = None
        src_ip = None
        src_port = None

        for line in raw_msg.splitlines():
            s = line.strip()
            if s.startswith("Source Address:"):
                src_ip = norm_str(s.split(":", 1)[1])
            elif s.startswith("Source Port:"):
                src_port = norm_str(s.split(":", 1)[1])
            elif s.startswith("Destination Address:"):
                dst_ip = norm_str(s.split(":", 1)[1])
            elif s.startswith("Destination Port:"):
                dst_port = norm_str(s.split(":", 1)[1])

        if not dst_ip:
            continue

        pkey = f"{host}|{pid}|{pname}"
        pnode = graph.add_node(
            "process",
            pkey,
            name=pname,
            attrs={"pid": pid, "host": host, "scenario": scenario},
        )

        ipnode = graph.add_node(
            "ip",
            dst_ip,
            name=dst_ip,
            attrs={},
        )

        graph.add_edge(
            pnode,
            ipnode,
            "net_connect",
            scenario=scenario,
            host=host,
            timestamp=ts,
            attrs={
                "src_ip": src_ip,
                "src_port": src_port,
                "dst_ip": dst_ip,
                "dst_port": dst_port,
            },
        )


# -----------------------------
# Parse DNS raw files
# -----------------------------
DNS_IP_RE = re.compile(r"\b(\d+\.\d+\.\d+\.\d+)\b")
DOMAIN_RE = re.compile(r"\b([a-zA-Z0-9][a-zA-Z0-9\-\.]+\.[a-zA-Z]{2,})\b")


def add_dns_from_raw(data_root: Path, graph: GraphStore):
    dns_files = sorted(data_root.rglob("dns"))
    for path in tqdm(dns_files, desc="Adding DNS raw"):
        scenario, host = infer_scenario_host_from_path(path, data_root)

        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()

        for line in lines:
            s = line.strip()
            if not s:
                continue

            # permissive parse: find first domain and first ip on same line
            doms = DOMAIN_RE.findall(s)
            ips = DNS_IP_RE.findall(s)

            if not doms or not ips:
                continue

            domain = doms[0].lower()
            ip = ips[0]
            ts = None

            # try parse prefix timestamp if present
            parts = s.split()
            if len(parts) >= 2:
                maybe_ts = " ".join(parts[:2])
                ts = norm_ts(maybe_ts)

            dnode = graph.add_node("domain", domain, name=domain, attrs={})
            inode = graph.add_node("ip", ip, name=ip, attrs={})

            graph.add_edge(
                dnode,
                inode,
                "dns_resolve",
                scenario=scenario,
                host=host,
                timestamp=ts,
                attrs={"raw_line": s},
            )


# -----------------------------
# Parse firefox raw files
# -----------------------------
URL_RE = re.compile(r"https?://[^\s\"\'<>]+", re.IGNORECASE)


def extract_domain_from_url(url: str) -> Optional[str]:
    m = re.match(r"https?://([^/:]+)", url, re.IGNORECASE)
    if m:
        return m.group(1).lower()
    return None


def add_firefox_from_raw(data_root: Path, graph: GraphStore):
    ff_files = sorted(data_root.rglob("firefox.txt"))
    for path in tqdm(ff_files, desc="Adding firefox raw"):
        scenario, host = infer_scenario_host_from_path(path, data_root)

        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()

        firefox_proc_key = f"{host}|firefox.exe"
        pnode = graph.add_node(
            "process",
            firefox_proc_key,
            name="firefox.exe",
            attrs={"host": host, "scenario": scenario},
        )

        for line in lines:
            urls = URL_RE.findall(line)
            if not urls:
                continue

            ts = None
            # try parse leading timestamp
            if " UTC - " in line:
                prefix = line.split(" UTC - ", 1)[0] + " UTC"
                ts = norm_ts(prefix)

            for url in urls:
                unode = graph.add_node("url", url, name=url, attrs={})
                graph.add_edge(
                    pnode,
                    unode,
                    "http_request",
                    scenario=scenario,
                    host=host,
                    timestamp=ts,
                    attrs={"raw_line": line[:500]},
                )

                domain = extract_domain_from_url(url)
                if domain:
                    dnode = graph.add_node("domain", domain, name=domain, attrs={})
                    graph.add_edge(
                        pnode,
                        dnode,
                        "proc_to_domain_hint",
                        scenario=scenario,
                        host=host,
                        timestamp=ts,
                        attrs={"url": url},
                    )
                    graph.add_edge(
                        unode,
                        dnode,
                        "url_to_domain",
                        scenario=scenario,
                        host=host,
                        timestamp=ts,
                        attrs={},
                    )


# -----------------------------
# Save graph
# -----------------------------
def save_graph(graph: GraphStore, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    nodes_df = pd.DataFrame(graph.nodes)
    edges_df = pd.DataFrame(graph.edges)

    nodes_df.to_parquet(out_dir / "nodes.parquet", index=False)
    edges_df.to_parquet(out_dir / "edges.parquet", index=False)

    with (out_dir / "graph_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "num_nodes": len(graph.nodes),
                "num_edges": len(graph.edges),
                "node_types": nodes_df["type"].value_counts().to_dict() if len(nodes_df) else {},
                "edge_types": edges_df["edge_type"].value_counts().to_dict() if len(edges_df) else {},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--parsed-security-csv", type=str, required=True)
    parser.add_argument("--merged-file-events-csv", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    parsed_security_csv = Path(args.parsed_security_csv).resolve()
    merged_file_events_csv = Path(args.merged_file_events_csv).resolve()
    out_dir = Path(args.out_dir).resolve()

    graph = GraphStore()

    add_file_events(graph, merged_file_events_csv)
    extract_5156_network_edges(parsed_security_csv, graph)
    add_dns_from_raw(data_root, graph)
    add_firefox_from_raw(data_root, graph)

    save_graph(graph, out_dir)

    print("\n===== Graph Summary =====")
    print(f"Nodes: {len(graph.nodes)}")
    print(f"Edges: {len(graph.edges)}")

    nodes_df = pd.DataFrame(graph.nodes)
    edges_df = pd.DataFrame(graph.edges)

    if len(nodes_df):
        print("\nNode types:")
        print(nodes_df["type"].value_counts())

    if len(edges_df):
        print("\nEdge types:")
        print(edges_df["edge_type"].value_counts())

    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()