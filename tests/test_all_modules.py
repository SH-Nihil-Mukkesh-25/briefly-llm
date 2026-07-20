import sys
import os
import traceback

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Ensure root directory is in python path
# Use insert(0,...) so the project root takes priority over any conflicting
# 'utils.py' file that may exist in site-packages (shadowing our utils/ package).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"

def run_test(name, test_func):
    print(f"Testing {name:.<45}", end="", flush=True)
    try:
        test_func()
        print(f" {GREEN}[PASS]{RESET}")
        return True
    except Exception as e:
        print(f" {RED}[FAIL]{RESET}")
        print(f"{RED}Error: {e}{RESET}")
        traceback.print_exc()
        return False

# --- Test Functions ---

def test_cleaner():
    from preprocessing.cleaner import TextCleaner
    raw_text = "Check out https://example.com   for details!   "
    cleaned = TextCleaner.clean_text(raw_text)
    assert cleaned == "Check out for details!", f"Got: '{cleaned}'"

def test_tokenizer():
    from preprocessing.tokenizer import SentenceTokenizer
    text = "Hello world. This is a test sentence."
    sentences = SentenceTokenizer.split_sentences(text)
    assert len(sentences) == 2
    assert sentences[0] == "Hello world."
    assert sentences[1] == "This is a test sentence."

def test_timestamp_normalizer():
    from preprocessing.timestamp_normalizer import TimestampNormalizer
    # Test GDELT format
    gdelt_date = "20260414T173000Z"
    iso_date = TimestampNormalizer.normalize(gdelt_date)
    assert iso_date == "2026-04-14T17:30:00Z", f"Got: {iso_date}"
    
    # Test standard date parsing
    any_date = "April 14, 2026 5:30 PM"
    iso_any = TimestampNormalizer.normalize(any_date)
    # The output format depends on dateutil, but should be YYYY-MM-DDTHH:MM:SSZ
    assert "2026-04-14" in iso_any, f"Got: {iso_any}"

def test_sentiment_analyzer():
    from preprocessing.sentiment_analyzer import SentimentAnalyzer
    res_pos = SentimentAnalyzer.analyze("This project is absolutely amazing and runs perfectly!")
    assert res_pos["label"] == "POSITIVE", f"Got: {res_pos}"
    
    res_neg = SentimentAnalyzer.analyze("This is a horrible failure and everything is broken.")
    assert res_neg["label"] == "NEGATIVE", f"Got: {res_neg}"

def test_ner_extractor():
    from extraction.ner import NERExtractor
    text = "Apple Inc. was founded by Steve Jobs in California."
    entities = NERExtractor.extract_entities(text)
    
    # Check if we got California (GPE) and Apple Inc. (ORG) or Steve Jobs (PERSON)
    labels = [ent["label"] for ent in entities]
    texts = [ent["text"] for ent in entities]
    
    assert any(l in ["ORG", "GPE", "PERSON"] for l in labels), f"No matching entities in: {entities}"
    assert "California" in texts or "Steve Jobs" in texts or "Apple Inc." in texts

def test_event_detector():
    from extraction.event_detector import EventDetector
    text = "The city was rocked by a major earthquake today, causing widespread panic."
    events = EventDetector.detect_events(text)
    assert len(events) > 0
    assert events[0]["event_type"] == "Natural Disaster"
    assert events[0]["trigger"] == "earthquake"

def test_timeml_extractor():
    from extraction.timeml_extractor import TimeMLExtractor
    text = "The incident happened on April 14, 2026. The storm was years-long."
    timex_list = TimeMLExtractor.extract(text)
    
    # We expect April 14, 2026 to be a DATE and years-long to be a DURATION
    types = [t["type"] for t in timex_list]
    texts = [t["text"] for t in timex_list]
    
    assert "DATE" in types, f"DATE missing in {timex_list}"
    assert "DURATION" in types, f"DURATION missing in {timex_list}"

def test_relation_extractor():
    from extraction.relation_extractor import RelationExtractor
    events = [{"event_type": "Natural Disaster", "trigger": "earthquake"}]
    entities = [
        {"text": "Ottawa", "label": "GPE"},
        {"text": "April 14, 2026", "label": "DATE"},
        {"text": "today", "label": "DATE"}, # should be filtered
        {"text": "Red Cross", "label": "ORG"},
    ]
    event_objs = RelationExtractor.build_event_objects(events, entities)
    assert len(event_objs) == 1
    ev = event_objs[0]
    assert ev["trigger"] == "earthquake"
    assert "Ottawa" in ev["locations"]
    assert "Red Cross" in ev["organizations"]
    assert "April 14, 2026" in ev["dates"]
    assert "today" not in ev["dates"], "today should have been filtered by EntityFilter!"

def test_flan_summarizer():
    from extraction.flan_summarizer import FlanSummarizer
    event_obj = {
        "trigger": "earthquake",
        "locations": ["Ottawa", "Canada"],
        "dates": ["April 14, 2026"],
        "organizations": ["Earthquakes Canada"]
    }
    summary = FlanSummarizer.summarize_event(event_obj)
    assert isinstance(summary, str)
    assert len(summary) > 0

def test_event_embedder():
    from embeddings.embedder import EventEmbedder
    embedder = EventEmbedder("minilm")
    vec = embedder.encode("This is a test sentence.")
    assert len(vec) == 384, f"MiniLM embedding should be 384-dimensional, got {len(vec)}"
    
    event_obj = {
        "trigger": "earthquake",
        "locations": ["Ottawa"],
        "dates": ["April 14, 2026"]
    }
    vec_ctx = embedder.encode_event_context(event_obj)
    assert len(vec_ctx) == 384

def test_geo_enricher():
    from ingestion.geo_enricher import GeoEnricher
    # We query Ottawa
    geo = GeoEnricher.geocode("Ottawa")
    # If the network or geocoding is available, let's verify.
    # Otherwise, it might return empty if Nominatim is rate-limiting or offline.
    if geo:
        assert "lat" in geo
        assert "lon" in geo
        assert isinstance(geo["lat"], float)

def test_gdelt_downloader():
    from ingestion.gdelt_downloader import fetch_gdelt_news
    # GDELT may rate-limit or fail, but our downloader has a fallback.
    # Let's test that it returns a valid response structure.
    res = fetch_gdelt_news("earthquake", max_records=2)
    assert "articles" in res
    assert isinstance(res["articles"], list)

def main():
    print("=" * 60)
    print("      Briefly-LLM: Pipeline Component Verification Suite")
    print("=" * 60)
    
    tests = [
        ("Text Cleaner", test_cleaner),
        ("Sentence Tokenizer", test_tokenizer),
        ("Timestamp Normalizer", test_timestamp_normalizer),
        ("DistilBERT Sentiment", test_sentiment_analyzer),
        ("spaCy Named Entity Recognition", test_ner_extractor),
        ("Event Keyword Detector", test_event_detector),
        ("TimeML / TIMEX3 Temporal Extractor", test_timeml_extractor),
        ("Event-Entity Relation Builder", test_relation_extractor),
        ("FLAN-T5 Small Event Summarizer", test_flan_summarizer),
        ("Sentence-Transformers Embedder", test_event_embedder),
        ("OSM Nominatim Geocode Enricher", test_geo_enricher),
        ("GDELT API Downloader (w/ local fallback)", test_gdelt_downloader),
    ]
    
    passed = 0
    failed = 0
    
    for name, func in tests:
        if run_test(name, func):
            passed += 1
        else:
            failed += 1
            
    print("=" * 60)
    if failed == 0:
        print(f"{GREEN}ALL {passed} TESTS PASSED! Your data pipeline & SLM extraction modules are fully functional.{RESET}")
        sys.exit(0)
    else:
        print(f"{RED}{failed} TESTS FAILED. Please review the errors printed above.{RESET}")
        sys.exit(1)

if __name__ == "__main__":
    main()
