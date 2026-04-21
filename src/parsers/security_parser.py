from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
from dateutil import parser as dtparser
from tqdm import tqdm


GENERIC_FIELD_RE = re.compile(r'^\s*([^\t:\n"]+?)\s*:\s*(.*)$')


@dataclass
class ParsedSecurityEvent:
    dataset: str
    scenario: str
    host: str
    log_path: str
    event_index: int

    keywords: Optional[str]
    source: Optional[str]
    event_id: Optional[int]
    task_category: Optional[str]

    timestamp_raw: Optional[str]
    timestamp_iso: Optional[str]

    security_id: Optional[str]
    account_name: Optional[str]
    account_domain: Optional[str]
    logon_id: Optional[str]

    object_server: Optional[str]
    object_type: Optional[str]
    object_name: Optional[str]
    handle_id: Optional[str]

    process_id_raw: Optional[str]
    process_id_int: Optional[int]
    process_name: Optional[str]

    accesses: Optional[List[str]]
    access_mask: Optional[str]
    privileges_used: Optional[str]
    restricted_sid_count: Optional[str]
    transaction_id: Optional[str]

    raw_message: str


def normalize_timestamp(ts: Optional[str]) -> Optional[str]:
    if not ts:
        return None
    try:
        dt = dtparser.parse(ts)
        return dt.isoformat()
    except Exception:
        return None


def parse_pid(pid_raw: Optional[str]) -> Optional[int]:
    if not pid_raw:
        return None
    s = pid_raw.strip().lower()
    try:
        if s.startswith("0x"):
            return int(s, 16)
        return int(s)
    except Exception:
        return None


def clean_value(v: Optional[str]) -> Optional[str]:
    if v is None:
        return None
    v = str(v).strip()
    if not v:
        return None
    return v


def infer_scenario_and_host(path: Path, data_root: Path) -> Tuple[str, str]:
    rel = path.relative_to(data_root)
    parts = rel.parts

    if len(parts) >= 2:
        scenario = parts[0]
        if len(parts) >= 4 and parts[2] == "logs":
            host = parts[1]
        elif len(parts) >= 2 and parts[1] == "logs":
            host = scenario
        else:
            host = "unknown"
    else:
        scenario = "unknown"
        host = "unknown"

    return scenario, host


def normalize_row_keys(row: Dict) -> Dict:
    out = {}
    for k, v in row.items():
        nk = k
        if isinstance(k, str):
            nk = k.replace("\ufeff", "").strip()
        out[nk] = v
    return out


def extract_body_from_row(row: Dict) -> str:
    """
    ATLAS security_events exports often place the multiline message body
    into an unnamed extra column, exposed by csv.DictReader as key None.
    """
    extra = row.get(None)

    if isinstance(extra, list) and len(extra) > 0:
        body = "\n".join(str(x) for x in extra if x is not None)
        return body.strip()

    if isinstance(extra, str):
        return extra.strip()

    for k, v in row.items():
        if k is None:
            continue
        if isinstance(v, str) and (
            "Subject:" in v
            or "Object:" in v
            or "Process Information:" in v
            or "Access Request Information:" in v
        ):
            return v.strip()

    return ""


def parse_body_fields(body: str) -> Dict[str, object]:
    body_lines = body.splitlines()

    out: Dict[str, object] = {
        "security_id": None,
        "account_name": None,
        "account_domain": None,
        "logon_id": None,
        "object_server": None,
        "object_type": None,
        "object_name": None,
        "handle_id": None,
        "process_id_raw": None,
        "process_name": None,
        "accesses": [],
        "access_mask": None,
        "privileges_used": None,
        "restricted_sid_count": None,
        "transaction_id": None,
    }

    current_key: Optional[str] = None

    key_alias = {
        "Security ID": "security_id",
        "Account Name": "account_name",
        "Account Domain": "account_domain",
        "Logon ID": "logon_id",
        "Object Server": "object_server",
        "Object Type": "object_type",
        "Object Name": "object_name",
        "Handle ID": "handle_id",
        "Process ID": "process_id_raw",
        "Process Name": "process_name",
        "Access Mask": "access_mask",
        "Privileges Used for Access Check": "privileges_used",
        "Restricted SID Count": "restricted_sid_count",
        "Transaction ID": "transaction_id",
    }

    for raw_line in body_lines:
        line = raw_line.rstrip("\r")
        stripped = line.strip()

        if not stripped:
            current_key = None
            continue

        m = GENERIC_FIELD_RE.match(line)
        if m:
            key = m.group(1).strip()
            value = m.group(2).strip()
            current_key = key

            if key == "Accesses":
                if value:
                    out["accesses"].append(value)
                continue

            if key in key_alias:
                out[key_alias[key]] = value
                continue

        if current_key == "Accesses":
            if stripped:
                out["accesses"].append(stripped)

    out["raw_message"] = body
    return out


def parse_security_file(path: Path, data_root: Path) -> List[ParsedSecurityEvent]:
    scenario, host = infer_scenario_and_host(path, data_root)
    dataset_name = data_root.name

    parsed: List[ParsedSecurityEvent] = []

    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quotechar='"')
        for idx, row in enumerate(reader, start=1):
            row = normalize_row_keys(row)

            timestamp_raw = clean_value(row.get("Date and Time"))
            body = extract_body_from_row(row)

            keywords = clean_value(row.get("Keywords"))
            source = clean_value(row.get("Source"))
            event_id_raw = clean_value(row.get("Event ID"))
            task_category = clean_value(row.get("Task Category"))

            body_fields = parse_body_fields(body)

            process_id_raw = clean_value(body_fields.get("process_id_raw"))  # type: ignore[arg-type]
            process_id_int = parse_pid(process_id_raw)

            ev = ParsedSecurityEvent(
                dataset=dataset_name,
                scenario=scenario,
                host=host,
                log_path=str(path),
                event_index=idx,

                keywords=keywords,
                source=source,
                event_id=int(event_id_raw) if event_id_raw and event_id_raw.isdigit() else None,
                task_category=task_category,

                timestamp_raw=timestamp_raw,
                timestamp_iso=normalize_timestamp(timestamp_raw),

                security_id=clean_value(body_fields.get("security_id")),           # type: ignore[arg-type]
                account_name=clean_value(body_fields.get("account_name")),         # type: ignore[arg-type]
                account_domain=clean_value(body_fields.get("account_domain")),     # type: ignore[arg-type]
                logon_id=clean_value(body_fields.get("logon_id")),                 # type: ignore[arg-type]

                object_server=clean_value(body_fields.get("object_server")),       # type: ignore[arg-type]
                object_type=clean_value(body_fields.get("object_type")),           # type: ignore[arg-type]
                object_name=clean_value(body_fields.get("object_name")),           # type: ignore[arg-type]
                handle_id=clean_value(body_fields.get("handle_id")),               # type: ignore[arg-type]

                process_id_raw=process_id_raw,
                process_id_int=process_id_int,
                process_name=clean_value(body_fields.get("process_name")),         # type: ignore[arg-type]

                accesses=body_fields.get("accesses") if isinstance(body_fields.get("accesses"), list) else [],
                access_mask=clean_value(body_fields.get("access_mask")),           # type: ignore[arg-type]
                privileges_used=clean_value(body_fields.get("privileges_used")),   # type: ignore[arg-type]
                restricted_sid_count=clean_value(body_fields.get("restricted_sid_count")),  # type: ignore[arg-type]
                transaction_id=clean_value(body_fields.get("transaction_id")),     # type: ignore[arg-type]

                raw_message=body_fields.get("raw_message", ""),                    # type: ignore[arg-type]
            )
            parsed.append(ev)

    return parsed


def discover_security_files(data_root: Path) -> List[Path]:
    return sorted(data_root.rglob("security_events.txt"))


def save_jsonl(records: Iterable[ParsedSecurityEvent], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")


def save_csv(records: List[ParsedSecurityEvent], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(r) for r in records]).to_csv(out_path, index=False)


def save_per_file_outputs(
    records: List[ParsedSecurityEvent],
    src_path: Path,
    data_root: Path,
    out_root: Path,
) -> None:
    rel = src_path.relative_to(data_root)
    stem_dir = out_root / rel.parent
    save_jsonl(records, stem_dir / "security_events.parsed.jsonl")
    save_csv(records, stem_dir / "security_events.parsed.csv")


def print_summary(df: pd.DataFrame) -> None:
    print("\n===== Summary =====")
    print(f"Total parsed events: {len(df)}")

    if len(df) == 0:
        return

    print("\nBy scenario:")
    print(df["scenario"].value_counts(dropna=False).sort_index())

    print("\nTop event IDs:")
    print(df["event_id"].value_counts(dropna=False).head(20))

    print("\nTop process names:")
    print(df["process_name"].fillna("NA").value_counts().head(20))

    print("\nTop object types:")
    print(df["object_type"].fillna("NA").value_counts().head(20))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--out-root", type=str, required=True)
    parser.add_argument("--aggregate-name", type=str, default="all_security_events")
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    security_files = discover_security_files(data_root)
    if not security_files:
        raise FileNotFoundError(f"No security_events.txt found under {data_root}")

    all_records: List[ParsedSecurityEvent] = []

    for path in tqdm(security_files, desc="Parsing security files"):
        records = parse_security_file(path, data_root)
        save_per_file_outputs(records, path, data_root, out_root)
        all_records.extend(records)

    agg_jsonl = out_root / f"{args.aggregate_name}.jsonl"
    agg_csv = out_root / f"{args.aggregate_name}.csv"

    save_jsonl(all_records, agg_jsonl)
    save_csv(all_records, agg_csv)

    df = pd.DataFrame([asdict(r) for r in all_records])
    print_summary(df)

    print("\nSaved:")
    print(f"  Aggregated JSONL: {agg_jsonl}")
    print(f"  Aggregated CSV:   {agg_csv}")
    print(f"  Per-file outputs under: {out_root}")


if __name__ == "__main__":
    main()