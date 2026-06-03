import trafilatura


def extract_article(url: str):
    """
    Download article content from URL.
    """

    try:
        downloaded = trafilatura.fetch_url(url)

        if downloaded is None:
            return None

        text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=False
        )

        return text

    except Exception as e:
        print(f"Extraction Error: {e}")
        return None