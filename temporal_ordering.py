"""
Phase 3: Temporal Ordering.

Sorts extracted events using timestamp parsing and derives temporal relations.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional, Tuple

from dateutil import parser as date_parser


class TemporalOrderer:
    """Orders events by parsed timestamps and annotates temporal relations."""

    @staticmethod
    def _parse_timestamp(timestamp_text: str) -> Tuple[Optional[datetime], bool]:
        if not timestamp_text or not timestamp_text.strip():
            return None, False
        try:
            parsed = date_parser.parse(timestamp_text, fuzzy=True)
            return parsed, True
        except Exception:
            return None, True

    @staticmethod
    def _relation(previous_dt: Optional[datetime], current_dt: Optional[datetime]) -> str:
        if previous_dt is None or current_dt is None:
            return "subsequent"
        if current_dt < previous_dt:
            return "before"
        if current_dt > previous_dt:
            return "after"
        return "during"

    def order_events(self, events: List[Dict[str, str]]) -> List[Dict[str, str]]:
        enriched = []
        for idx, event in enumerate(events):
            parsed_dt, had_timestamp_field = self._parse_timestamp(event.get("timestamp", ""))
            enriched.append((idx, parsed_dt, had_timestamp_field, event))

        enriched.sort(
            key=lambda item: (
                item[1] is None,
                item[1] if item[1] is not None else datetime.max,
                item[0],
            )
        )

        ordered: List[Dict[str, str]] = []
        previous_dt: Optional[datetime] = None
        for order_index, (_, current_dt, _, event) in enumerate(enriched, start=1):
            item = dict(event)
            item["order"] = str(order_index)
            item["normalized_timestamp"] = current_dt.isoformat() if current_dt else ""
            item["temporal_relation"] = (
                "start" if order_index == 1 else self._relation(previous_dt, current_dt)
            )
            ordered.append(item)
            previous_dt = current_dt if current_dt is not None else previous_dt

        return ordered
