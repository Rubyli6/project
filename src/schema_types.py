from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class EntityRef:
    type: str                  # process/file/ip/domain/url/user/host
    value: str                 # normalized string id
    name: Optional[str] = None
    pid: Optional[int] = None
    attrs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class UnifiedEvent:
    event_id: str
    source: str                # security/firefox/dns
    raw_event_ids: List[str]

    timestamp: str             # ISO 8601 string
    host: Optional[str]

    event_type: str            # process_create, file_read, net_connect, dns_resolve ...
    subject: EntityRef         # usually process/user
    object: Optional[EntityRef]

    action: str
    outcome: Optional[str] = None

    attrs: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)

    label_malicious: Optional[int] = None  # filled later

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d