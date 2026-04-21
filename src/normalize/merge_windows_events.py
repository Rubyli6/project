from __future__ import annotations

from collections import defaultdict
from typing import Iterable, List

from src.types import UnifiedEvent


def merge_file_access_triplets(events: Iterable[UnifiedEvent], max_group_sec: float = 1.0) -> List[UnifiedEvent]:
    """
    Simplified merge:
    group by subject pid + object path + near timestamp.
    Keep earliest timestamp and union raw ids.
    """
    bucket = defaultdict(list)

    for ev in events:
        if ev.source != "security":
            bucket[("passthrough", ev.event_id)].append(ev)
            continue

        subj = ev.subject.value
        obj = ev.object.value if ev.object else "none"
        time_key = ev.timestamp[:19]   # coarse second bucket
        bucket[(subj, obj, ev.event_type, time_key)].append(ev)

    merged: List[UnifiedEvent] = []
    for _, group in bucket.items():
        if len(group) == 1:
            merged.append(group[0])
            continue

        group = sorted(group, key=lambda x: x.timestamp)
        head = group[0]
        raw_ids = []
        for g in group:
            raw_ids.extend(g.raw_event_ids)

        head.raw_event_ids = sorted(set(raw_ids))
        head.attrs["merged_count"] = len(group)
        merged.append(head)

    return merged