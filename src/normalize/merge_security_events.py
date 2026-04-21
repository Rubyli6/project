from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd


FILE_EVENTS = {4656, 4663, 4658}


def normalize_accesses(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    return s


def infer_access_type(accesses: str) -> str:
    s = accesses.lower()
    if "writedata" in s or "appenddata" in s or "write" in s:
        return "file_write"
    if "readdata" in s or "listdirectory" in s or "read" in s:
        return "file_read"
    if "delete" in s:
        return "file_delete"
    return "file_access"


def merge_file_events(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 只保留文件类三元事件
    df = df[
        df["event_id"].isin(FILE_EVENTS) &
        (df["object_type"] == "File") &
        df["process_id_int"].notna() &
        df["object_name"].notna()
    ].copy()

    # 时间字段
    df["timestamp_iso"] = pd.to_datetime(df["timestamp_iso"], errors="coerce")
    df = df[df["timestamp_iso"].notna()].copy()

    # 秒级 bucket，足够先压缩大部分重复事件
    df["time_bucket"] = df["timestamp_iso"].dt.floor("1s")

    # accesses 统一成字符串
    df["accesses_norm"] = df["accesses"].apply(normalize_accesses)

    group_cols = [
        "scenario",
        "host",
        "time_bucket",
        "process_id_int",
        "process_name",
        "object_name",
        "object_type",
    ]

    merged_rows: List[dict] = []

    for keys, g in df.groupby(group_cols, dropna=False, sort=False):
        scenario, host, time_bucket, pid, pname, oname, otype = keys

        event_ids = sorted(set(int(x) for x in g["event_id"].dropna().tolist()))
        raw_indices = g["event_index"].dropna().astype(int).tolist()

        all_accesses = []
        for x in g["accesses_norm"].tolist():
            if not x:
                continue
            all_accesses.append(x)

        access_joined = " | ".join(sorted(set(all_accesses)))
        merged_rows.append(
            {
                "scenario": scenario,
                "host": host,
                "timestamp_iso": time_bucket.isoformat(),
                "process_id_int": int(pid),
                "process_name": pname,
                "object_name": oname,
                "object_type": otype,
                "accesses": access_joined,
                "event_type": infer_access_type(access_joined),
                "source_event_ids": ",".join(map(str, event_ids)),
                "merged_count": len(g),
                "raw_event_indices": ",".join(map(str, raw_indices[:50])),
            }
        )

    merged = pd.DataFrame(merged_rows)
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=str, required=True)
    parser.add_argument("--output-csv", type=str, required=True)
    parser.add_argument("--output-parquet", type=str, default=None)
    args = parser.parse_args()

    in_path = Path(args.input_csv)
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    print(f"Reading: {in_path}")
    df = pd.read_csv(in_path, low_memory=False)

    print(f"Raw rows: {len(df)}")
    merged = merge_file_events(df)
    print(f"Merged rows: {len(merged)}")

    merged.to_csv(out_csv, index=False)
    print(f"Saved CSV: {out_csv}")

    if args.output_parquet:
        out_parquet = Path(args.output_parquet)
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(out_parquet, index=False)
        print(f"Saved Parquet: {out_parquet}")

    print("\nTop merged event types:")
    print(merged["event_type"].value_counts().head(20))

    print("\nTop suspicious-ish processes after merge:")
    suspicious = merged[
        merged["process_name"].str.contains(
            "payload|powershell|cmd.exe|rundll32|winword|msdt",
            case=False,
            na=False,
        )
    ]
    print(suspicious["process_name"].value_counts().head(20))


if __name__ == "__main__":
    main()