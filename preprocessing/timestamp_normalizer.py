import re
from datetime import datetime, timezone

try:
    from dateutil import parser as dateutil_parser
    DATEUTIL_AVAILABLE = True
except ImportError:
    DATEUTIL_AVAILABLE = False


class TimestampNormalizer:
    """
    Normalizes date/time strings to ISO 8601 format (YYYY-MM-DDTHH:MM:SSZ).
    Handles GDELT seendate format and spaCy-extracted date strings.
    """

    # GDELT native format: 20260414T173000Z
    _GDELT_PATTERN = re.compile(
        r"^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$"
    )

    @staticmethod
    def normalize(date_str: str) -> str:
        """
        Convert a date string to ISO 8601.
        Returns the original string if parsing fails.
        """
        if not date_str or not date_str.strip():
            return ""

        date_str = date_str.strip()

        # Handle GDELT native format: 20260414T173000Z
        m = TimestampNormalizer._GDELT_PATTERN.match(date_str)
        if m:
            y, mo, d, h, mi, s = m.groups()
            return f"{y}-{mo}-{d}T{h}:{mi}:{s}Z"

        # Use dateutil for everything else
        if DATEUTIL_AVAILABLE:
            try:
                dt = dateutil_parser.parse(date_str, default=datetime(2000, 1, 1))
                return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            except (ValueError, OverflowError):
                pass

        return date_str
