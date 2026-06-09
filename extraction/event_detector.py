import re


class EventDetector:

    EVENT_KEYWORDS = {
        "Natural Disaster": [
            "earthquake",
            "flood",
            "tsunami",
            "cyclone",
            "hurricane",
            "wildfire",
            "volcano"
        ],

        "Conflict": [
            "war",
            "attack",
            "bombing",
            "protest",
            "riot"
        ],

        "Politics": [
            "election",
            "vote",
            "parliament",
            "government"
        ]
    }

    @staticmethod
    def detect_events(text):

        text_lower = text.lower()

        events = []

        for event_type, keywords in EventDetector.EVENT_KEYWORDS.items():

            for keyword in keywords:

                pattern = r"\b" + re.escape(keyword) + r"\b"

                if re.search(pattern, text_lower):

                    events.append({
                        "event_type": event_type,
                        "trigger": keyword
                    })

        return events