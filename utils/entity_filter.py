class EntityFilter:

    BAD_DATES = {
        "today",
        "that day",
        "this date",
        "years-long"
    }

    @staticmethod
    def clean_entities(entities):

        filtered = []

        seen = set()

        for entity in entities:

            text = entity["text"].strip()

            if len(text) < 2:
                continue

            if text.lower().startswith("@"):
                continue

            if text.lower() in EntityFilter.BAD_DATES:
                continue

            if text in seen:
                continue

            seen.add(text)

            filtered.append(entity)

        return filtered