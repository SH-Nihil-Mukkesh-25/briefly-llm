"""
URL Ingestion and Content Extraction Module.

This module provides functionality to fetch web pages, validate them, and extract
their main article content while stripping out navbars, ads, scripts, and footers.
It uses `requests` for fast, static scraping and falls back to `playwright` for
JavaScript-heavy pages. `readability-lxml` is used for precise article extraction.

Dependencies required:
    pip install requests beautifulsoup4 playwright readability-lxml lxml
    playwright install chromium
"""

import logging
import re
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor

import requests
from bs4 import BeautifulSoup
from readability import Document
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

# Configure module logger
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

class ScraperConfig:
    """Configuration settings for web scraping."""
    TIMEOUT = 10
    USER_AGENT = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
    # Heuristics indicating the page heavily relies on JS to render text
    JS_MARKERS = ["enable javascript", "javascript is required", "requires javascript"]


def is_valid_url(url: str) -> bool:
    """Basic structural validation of a URL."""
    return url.startswith("http://") or url.startswith("https://")


def clean_text(html_content: str) -> str:
    """
    Cleans raw HTML content to produce normalized text.
    Removes extra whitespace, normalizes paragraphs, and removes junk characters.
    """
    if not html_content:
        return ""
    
    # Use BeautifulSoup to strip remaining HTML tags safely
    soup = BeautifulSoup(html_content, "lxml")
    
    # Remove any stray script or style tags that made it through
    for element in soup(["script", "style"]):
        element.decompose()
        
    text = soup.get_text(separator="\n")
    
    # Remove junk characters (e.g., zero-width spaces)
    text = text.replace('\u200b', '').replace('\ufeff', '')
    
    # Normalize excessive newlines to double newlines (paragraphs)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Strip whitespace from each line and rebuild
    lines = [line.strip() for line in text.split('\n')]
    
    cleaned_lines = []
    for line in lines:
        if line:
            cleaned_lines.append(line)
        elif cleaned_lines and cleaned_lines[-1] != "":
             # Preserve paragraph breaks, but only single empty lines
            cleaned_lines.append("")
            
    return "\n".join(cleaned_lines).strip()


def extract_main_article(html: str) -> str:
    """
    Extracts the main article content using readability-lxml to filter out
    boilerplate like navbars, ads, and footers.
    """
    if not html:
        return ""
        
    try:
        doc = Document(html)
        main_html = doc.summary()
        return clean_text(main_html)
    except Exception as e:
        logger.warning(f"Readability extraction failed: {e}. Falling back to basic BS4 parsing.")
        return clean_text(html)


def _run_playwright_fetch(url: str) -> Optional[str]:
    """
    Internal function that runs Playwright in a clean thread context.
    Must be called from a separate thread to avoid asyncio conflicts with Streamlit.
    """
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(user_agent=ScraperConfig.USER_AGENT)
            page = context.new_page()
            
            # Wait until network idle to ensure JS rendering completes
            page.goto(url, timeout=ScraperConfig.TIMEOUT * 1000, wait_until="networkidle")
            content = page.content()
            
            browser.close()
            return content
    except PlaywrightTimeoutError:
        logger.error(f"Playwright navigation timeout for URL: {url}")
        return None
    except Exception as e:
        logger.error(f"Playwright encountered an error fetching {url}: {e}")
        return None


def fetch_with_playwright(url: str) -> Optional[str]:
    """
    Executes a headless browser using Playwright to fetch content for JS-heavy pages.
    Runs in a separate thread to avoid asyncio event loop conflicts with Streamlit.
    """
    logger.info(f"Attempting Playwright fallback for: {url}")
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_run_playwright_fetch, url)
            return future.result(timeout=ScraperConfig.TIMEOUT * 3)
    except Exception as e:
        logger.error(f"Playwright thread execution failed for {url}: {e}")
        return None


def fetch_static_content(url: str) -> Optional[str]:
    """
    Fetches URL content using requests. Checks for valid HTTP status and text/html content-type.
    """
    headers = {"User-Agent": ScraperConfig.USER_AGENT}
    
    try:
        response = requests.get(url, headers=headers, timeout=ScraperConfig.TIMEOUT)
        response.raise_for_status()
        
        # Content-Type Validation
        content_type = response.headers.get("Content-Type", "")
        if "text/html" not in content_type.lower():
            logger.warning(f"Skipping {url}: non-HTML content type '{content_type}'")
            return None
            
        return response.text
        
    except requests.exceptions.Timeout:
        logger.warning(f"Requests timeout for URL: {url}")
    except requests.exceptions.HTTPError as e:
        logger.warning(f"HTTP error for {url}: {e}")
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to fetch {url}: {e}")
        
    return None


def needs_js_fallback(html: str) -> bool:
    """
    Heuristic check to decide if a page requires JavaScript logic to render properly.
    """
    if not html:
        return True
    
    # Check if html is suspiciously small (e.g., barebones React app root)
    if len(html) < 1500:
        return True
        
    html_lower = html.lower()
    for marker in ScraperConfig.JS_MARKERS:
        if marker in html_lower:
            return True
            
    return False


def process_url(url: str) -> Dict[str, str]:
    """
    Pipeline to fetch, validate, and clean content for a single URL.
    """
    if not is_valid_url(url):
        logger.error(f"Invalid URL format: {url}")
        return {"url": url, "content": ""}

    logger.info(f"Processing URL: {url}")
    html_content = fetch_static_content(url)
    
    # Trigger Playwright fallback if standard requests failed or JS is required
    if not html_content or needs_js_fallback(html_content):
        html_content = fetch_with_playwright(url)
        
    if not html_content:
        logger.error(f"Could not retrieve content for {url}")
        return {"url": url, "content": ""}
        
    cleaned_content = extract_main_article(html_content)
    
    return {
        "url": url,
        "content": cleaned_content
    }


def process_urls(urls: List[str]) -> List[Dict[str, str]]:
    """
    Main entry point function. Accepts a list of URLs and returns extracted content mapping.
    
    Args:
        urls: A list of URL strings.
        
    Returns:
        List of dictionaries with keys "url" and "content".
    """
    results = []
    for url in urls:
        result = process_url(url)
        results.append(result)
        
    return results


if __name__ == "__main__":
    # Example usage for testing purposes
    sample_urls = [
        "https://en.wikipedia.org/wiki/Web_scraping",
    ]
    
    extracted_data = process_urls(sample_urls)
    
    for item in extracted_data:
        print(f"URL: {item['url']}")
        print(f"Extracted Text Length: {len(item['content'])} chars")
        if item['content']:
            print("Preview:")
            print(item['content'][:300] + "...\n")
        else:
            print("Failed to extract content.")
