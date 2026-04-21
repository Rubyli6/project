from __future__ import annotations

import hashlib
from typing import Dict, Iterable, Iterator, Optional

from src.types import EntityRef, UnifiedEvent
from src.utils.time_utils import normalize_time
from src.utils.path_utils import normalize_path, basename_or_self, hex_pid_to_int


class EventNormalizer:
    def normalize_security(self, record: Dict) -> Optional[UnifiedEvent]:
        ts = normalize_time(record["timestamp_raw"])
        pid = hex_pid_to_int(record.get("process_id_raw"))

        process_name = normalize_path(record.get("process_name"))
        object_name = normalize_path(record.get("object_name"))
        object_type = (record.get("object_type") or "").lower()

        event_id = record["event_id"]
        accesses = [a.lower() for a in record.get("accesses", [])]

        if event_id in {4656, 4663, 4658} and object_type == "file":
            if any("readdata" in a or "listdirectory" in a for a in accesses):
                event_type = "file_read"
                action = "read"
            elif any("writedata" in a for a in accesses):
                event_type = "file_write"
                action = "write"
            else:
                event_type = "file_access"
                action = "access"

            return UnifiedEvent(
                event_id=self._mk_event_id("security", ts, process_name or "", object_name or "", str(event_id)),
                source="security",
                raw_event_ids=[str(event_id)],
                timestamp=ts,
                host=record.get("account_name"),
                event_type=event_type,
                subject=EntityRef(
                    type="process",
                    value=f"process:{pid}" if pid is not None else f"process:{process_name}",
                    name=basename_or_self(process_name),
                    pid=pid,
                    attrs={"path": process_name},
                ),
                object=EntityRef(
                    type="file",
                    value=f"file:{object_name}",
                    name=basename_or_self(object_name),
                    attrs={"path": object_name},
                ),
                action=action,
                attrs={"event_id": event_id, "accesses": accesses},
                raw=record,
            )

        return None

    def normalize_firefox(self, record: Dict) -> Optional[UnifiedEvent]:
        ts = normalize_time(record["ts"])
        component = record["component"]
        message = record["message"]

        return UnifiedEvent(
            event_id=self._mk_event_id("firefox", ts, component, str(record["line_no"])),
            source="firefox",
            raw_event_ids=[str(record["line_no"])],
            timestamp=ts,
            host=None,
            event_type="browser_debug",
            subject=EntityRef(
                type="process",
                value="process:firefox.exe",
                name="firefox.exe",
            ),
            object=None,
            action="debug_log",
            attrs={
                "thread": record["thread"],
                "level": record["level"],
                "component": component,
                "message": message,
            },
            raw=record,
        )

    def normalize_dns(self, record: Dict) -> Optional[UnifiedEvent]:
        ts = normalize_time(record["timestamp_raw"])
        query = record["query"].strip().lower()
        answer = record["answer"].strip()

        return UnifiedEvent(
            event_id=self._mk_event_id("dns", ts, query, answer),
            source="dns",
            raw_event_ids=[str(record["line_no"])],
            timestamp=ts,
            host=None,
            event_type="dns_resolve",
            subject=EntityRef(type="domain", value=f"domain:{query}", name=query),
            object=EntityRef(type="ip", value=f"ip:{answer}", name=answer),
            action="resolve",
            attrs={},
            raw=record,
        )

    def _mk_event_id(self, *parts: str) -> str:
        h = hashlib.md5("||".join(parts).encode("utf-8")).hexdigest()
        return h