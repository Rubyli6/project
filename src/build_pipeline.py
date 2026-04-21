from __future__ import annotations

import json
from pathlib import Path

import torch

from src.parsers.security_parser import SecurityEventParser
from src.parsers.firefox_parser import FirefoxLogParser
from src.parsers.dns_parser import DNSLogParser

from src.normalize.event_normalizer import EventNormalizer
from src.normalize.merge_windows_events import merge_file_access_triplets
from src.normalize.labeler import load_ground_truth_artifacts, label_events

from src.graph.graph_builder import GraphBuilder
from src.graph.poi_sampler import sample_pois
from src.dataset.sample_builder import build_pyg_sample


def build_scenario(raw_dir: str, out_dir: str, scenario_name: str):
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    normalizer = EventNormalizer()

    events = []

    sec_path = raw_dir / "security_events.txt"
    if sec_path.exists():
        parser = SecurityEventParser()
        for rec in parser.parse(sec_path):
            ev = normalizer.normalize_security(rec)
            if ev is not None:
                events.append(ev)

    ff_path = raw_dir / "firefox.txt"
    if ff_path.exists():
        parser = FirefoxLogParser()
        for rec in parser.parse(ff_path):
            ev = normalizer.normalize_firefox(rec)
            if ev is not None:
                events.append(ev)

    dns_path = raw_dir / "dns.txt"
    if dns_path.exists():
        parser = DNSLogParser()
        for rec in parser.parse(dns_path):
            ev = normalizer.normalize_dns(rec)
            if ev is not None:
                events.append(ev)

    events = merge_file_access_triplets(events)

    gt_path = raw_dir / "scenario.csv"
    gt = load_ground_truth_artifacts(gt_path) if gt_path.exists() else {
        "process": set(), "file": set(), "domain": set(), "ip": set()
    }
    label_events(events, gt)

    with open(out_dir / "unified_events.jsonl", "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")

    builder = GraphBuilder()
    nodes, edges = builder.build(events)

    pois = sample_pois(nodes, num_pois=3)
    samples = [build_pyg_sample(scenario_name, nodes, edges, poi) for poi in pois]

    torch.save(samples, out_dir / "samples.pt")
    torch.save({"nodes": nodes, "edges": edges}, out_dir / "graph.pt")

    print(f"Built {scenario_name}: events={len(events)} nodes={len(nodes)} edges={len(edges)} samples={len(samples)}")


if __name__ == "__main__":
    build_scenario(
        raw_dir="data/raw/S1",
        out_dir="data/processed/S1",
        scenario_name="S1",
    )