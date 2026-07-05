import time

try:
    from geopy.geocoders import Nominatim
    from geopy.exc import GeocoderTimedOut, GeocoderServiceError
    GEOPY_AVAILABLE = True
except ImportError:
    GEOPY_AVAILABLE = False


class GeoEnricher:
    """
    Enriches extracted location names with coordinates (lat, lon, country_code)
    using the free OpenStreetMap Nominatim geocoding API via geopy.

    Results are cached in-memory to avoid re-querying the same location.
    """

    _cache: dict = {}
    _geocoder = None

    @classmethod
    def _get_geocoder(cls):
        if cls._geocoder is None and GEOPY_AVAILABLE:
            cls._geocoder = Nominatim(user_agent="briefly-llm-research/1.0")
        return cls._geocoder

    @classmethod
    def geocode(cls, location_name: str) -> dict:
        """
        Returns a dict with lat, lon, country_code for a location name.
        Returns an empty dict if geocoding fails or geopy is not installed.
        """
        import os
        if os.environ.get("OFFLINE_GEO", "true").lower() == "true":
            return {}

        if not GEOPY_AVAILABLE:
            return {}

        key = location_name.strip().lower()
        if key in cls._cache:
            return cls._cache[key]

        geocoder = cls._get_geocoder()
        if geocoder is None:
            return {}

        try:
            time.sleep(1.0)  # Nominatim rate limit: 1 request/second
            location = geocoder.geocode(location_name, timeout=10)
            if location:
                result = {
                    "lat": round(location.latitude, 5),
                    "lon": round(location.longitude, 5),
                    "display_name": location.address
                }
            else:
                result = {}

            cls._cache[key] = result
            return result

        except (GeocoderTimedOut, GeocoderServiceError):
            cls._cache[key] = {}
            return {}

    @classmethod
    def enrich_locations(cls, locations: list) -> list:
        """
        Takes a list of location name strings.
        Returns a list of dicts: { "name": ..., "lat": ..., "lon": ..., ... }
        """
        enriched = []
        for loc in locations:
            geo = cls.geocode(loc)
            entry = {"name": loc}
            entry.update(geo)
            enriched.append(entry)
        return enriched
