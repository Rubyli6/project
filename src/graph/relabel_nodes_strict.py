from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd


SUSPICIOUS_EXE_HINTS = [
    "payload.exe",
    "pypayload.exe",
    "systempatch.exe",
]

SUSPICIOUS_DOMAIN_HINTS = [
    "0xalsaheel.com",
    "0xalasheel.com",
    "official-system-monitoring.xyz",
]

# 第一版显式排除的常见 benign / tainted 进程
BENIGN_OR_TAINTED_PROCESS_HINTS = [
    r"\firefox.exe",
    r"\winword.exe",
    r"\cmd.exe",
    r"\powershell.exe",
    r"\rundll32.exe",
    r"\msdt.exe",
    r"\svchost.exe",
    r"\explorer.exe",
    r"\dllhost.exe",
    r"\searchfilterhost.exe",
    r"\searchprotocolhost.exe",
    r"\searchindexer.exe",
    r"\wmiprvse.exe",
    r"\csrss.exe",
    "vmtoolsd.exe",
]


def norm_str(x) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    if not s or s in {"nan", "NA", "None"}:
        return None
    return s


def lower_name(x: str) -> str:
    return x.strip().lower().replace("/", "\\")


def basename_win(path: str) -> str:
    path = lower_name(path)
    return path.split("\\")[-1]


def is_benign_or_tainted_process(name: str) -> bool:
    s = lower_name(name)
    return any(k in s for k in BENIGN_OR_TAINTED_PROCESS_HINTS)


def match_suspicious_exe(name: str) -> bool:
    s = lower_name(name)
    base = basename_win(s)
    return any(h in s or h == base for h in SUSPICIOUS_EXE_HINTS)


def match_suspicious_domain(name: str) -> bool:
    s = lower_name(name)
    return any(h in s for h in SUSPICIOUS_DOMAIN_HINTS)


def load_prev_gt(gt_json: Path) -> Dict:
    with gt_json.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_external_ips_from_gt(gt_all: Dict) -> Set[str]:
    """
    保留每个场景里出现的公网 IP；过滤掉常见私网/本地地址。
    """
    keep = set()
    for _, g in gt_all.items():
        for ip in g.get("ips", []):
            ip = str(ip).strip()
            if (
                ip.startswith("10.")
                or ip.startswith("192.168.")
                or ip.startswith("172.16.")
                or ip.startswith("172.17.")
                or ip.startswith("172.18.")
                or ip.startswith("172.19.")
                or ip.startswith("172.2")
                or ip.startswith("127.")
                or ip == "0.0.0.0"
            ):
                continue
            keep.add(ip)
    return keep


def strict_relabel(nodes: pd.DataFrame, gt_all: Dict) -> pd.DataFrame:
    nodes = nodes.copy()

    suspicious_ips = collect_external_ips_from_gt(gt_all)

    labels = []
    reasons = []

    for _, row in nodes.iterrows():
        ntype = norm_str(row.get("type")) or "unknown"
        name = norm_str(row.get("name")) or ""
        s = lower_name(name)

        label = 0
        reason = []

        if ntype in {"process", "file"}:
            if match_suspicious_exe(s):
                if ntype == "process" and is_benign_or_tainted_process(s):
                    label = 0
                else:
                    label = 1
                    reason.append("suspicious_exe")

        elif ntype == "domain":
            if match_suspicious_domain(s):
                label = 1
                reason.append("suspicious_domain")

        elif ntype == "url":
            if match_suspicious_domain(s):
                label = 1
                reason.append("url_contains_suspicious_domain")

        elif ntype == "ip":
            if s in suspicious_ips:
                label = 1
                reason.append("external_gt_ip")

        labels.append(label)
        reasons.append(reason)

    nodes["label_strict"] = labels
    nodes["label_reason_strict"] = reasons
    return nodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=str, required=True)
    parser.add_argument("--gt-json", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    nodes = pd.read_parquet(args.nodes)
    gt_all = load_prev_gt(Path(args.gt_json))

    nodes = strict_relabel(nodes, gt_all)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    nodes.to_parquet(out, index=False)

    print("Saved:", out)
    print("\nStrict label distribution:")
    print(nodes["label_strict"].value_counts())

    print("\nStrict positives by type:")
    print(nodes[nodes["label_strict"] == 1]["type"].value_counts())

    print("\nSample strict positives:")
    print(
        nodes[nodes["label_strict"] == 1][
            ["node_id", "type", "name", "label_reason_strict"]
        ].head(50)
    )


if __name__ == "__main__":
    main()