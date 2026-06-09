"""Kigali Today news scraper for Kinyarwanda content."""

import json
import logging
import time
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


class KigaliTodayScraper:
    """Scrapes Kinyarwanda news content from KigaliToday.com."""

    def __init__(self, output_dir: str, config: dict[str, Any]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "BwengeAi/0.1 (Kinyarwanda AI Research)"
        })

        kt_config = config.get("kigalitoday", {})
        self.base_url = kt_config.get("base_url", "https://www.kigalitoday.com")
        self.categories = kt_config.get("categories", ["amakuru", "ubukungu", "imikino"])
        self.rate_limit = kt_config.get("rate_limit", 2.0)

    def fetch_page(self, url: str) -> BeautifulSoup | None:
        """Fetch a page and return parsed HTML."""
        try:
            time.sleep(self.rate_limit)
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            return BeautifulSoup(response.text, "lxml")
        except Exception as e:
            logger.error(f"Failed to fetch {url}: {e}")
            return None

    def get_article_links(self, category: str, max_pages: int = 5) -> list[str]:
        """Get article links from a category page."""
        links = []

        for page in range(1, max_pages + 1):
            if page == 1:
                url = f"{self.base_url}/{category}"
            else:
                url = f"{self.base_url}/{category}?page={page}"

            soup = self.fetch_page(url)
            if not soup:
                break

            for a_tag in soup.find_all("a", href=True):
                href = a_tag["href"]
                if "/article/" in href or "/news/" in href:
                    if not href.startswith("http"):
                        href = f"{self.base_url}{href}"
                    if href not in links:
                        links.append(href)

            logger.info(f"  Category '{category}' page {page}: {len(links)} links total")

        return links

    def scrape_article(self, url: str) -> dict[str, Any] | None:
        """Scrape a single article."""
        soup = self.fetch_page(url)
        if not soup:
            return None

        article = {"url": url, "source": "kigalitoday"}

        title_tag = soup.find("h1") or soup.find("title")
        if title_tag:
            article["title"] = title_tag.get_text(strip=True)

        article["text"] = self._extract_article_text(soup)

        if not article["text"] or len(article["text"]) < 100:
            return None

        date_tag = soup.find("time") or soup.find("span", class_=lambda x: x and "date" in str(x).lower())
        if date_tag:
            article["date"] = date_tag.get("datetime", date_tag.get_text(strip=True))

        article["length"] = len(article["text"])

        return article

    def _extract_article_text(self, soup: BeautifulSoup) -> str:
        """Extract article text content."""
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        article = soup.find("article") or soup.find("div", class_=lambda x: x and "content" in str(x).lower())

        if article:
            paragraphs = article.find_all("p")
        else:
            paragraphs = soup.find_all("p")

        texts = []
        for p in paragraphs:
            text = p.get_text(strip=True)
            if text and len(text) > 20:
                texts.append(text)

        return "\n\n".join(texts)

    def collect_category(self, category: str, max_articles: int = 100) -> list[dict[str, Any]]:
        """Collect articles from a category."""
        logger.info(f"Collecting articles from Kigali Today category: {category}")

        links = self.get_article_links(category, max_pages=10)
        logger.info(f"  Found {len(links)} article links")

        articles = []
        for url in links[:max_articles]:
            article = self.scrape_article(url)
            if article:
                articles.append(article)
                logger.debug(f"  Scraped: {article.get('title', 'untitled')[:50]}")

        return articles

    def collect_all(self) -> list[dict[str, Any]]:
        """Collect articles from all configured categories."""
        logger.info("Starting Kigali Today collection...")

        all_articles = []

        for category in self.categories:
            articles = self.collect_category(category, max_articles=50)
            all_articles.extend(articles)
            logger.info(f"  Category '{category}': {len(articles)} articles collected")

        output_path = self.output_dir / "kigalitoday_articles.jsonl"
        with open(output_path, "w", encoding="utf-8") as f:
            for article in all_articles:
                f.write(json.dumps(article, ensure_ascii=False) + "\n")

        summary = {
            "source": "kigalitoday",
            "categories": self.categories,
            "total_articles": len(all_articles),
            "output_path": str(output_path),
            "total_characters": sum(a.get("length", 0) for a in all_articles),
        }

        summary_path = self.output_dir / "kigalitoday_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.info(f"Collected {len(all_articles)} articles from Kigali Today")
        return all_articles
