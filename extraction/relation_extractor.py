from utils.entity_filter import EntityFilter


class RelationExtractor:

    @staticmethod
    def build_event_objects(events, entities):

        cleaned_entities = EntityFilter.clean_entities(entities)

        locations = []
        dates = []
        organizations = []
        persons = []

        for entity in cleaned_entities:

            label = entity["label"]

            if label in ["GPE", "LOC"]:
                locations.append(entity["text"])

            elif label == "DATE":
                dates.append(entity["text"])

            elif label == "ORG":
                organizations.append(entity["text"])

            elif label == "PERSON":
                persons.append(entity["text"])

        event_objects = []

        for event in events:

            event_objects.append({
                "event_type": event["event_type"],
                "trigger": event["trigger"],
                "locations": list(set(locations)),
                "dates": list(set(dates)),
                "organizations": list(set(organizations)),
                "persons": list(set(persons))
            })

        return event_objects