"""Main webpage content extraction using Trafilatura primary and BeautifulSoup/stdlib fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import List

_BLOCK_PATTERNS = re.compile(
    r"(access denied|attention required|verify you are human|captcha|cloudflare|"
    r"just a moment\.\.\.|please enable javascript|pardon our interruption|"
    r"robot or human|403 forbidden|subscribe to continue reading|bot detection)",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class ExtractedContent:
    """Structured content extracted from raw HTML."""

    title: str
    meta_description: str
    headings: str
    body_text: str
    method: str  # "trafilatura" | "beautifulsoup" | "html_parser" | "empty"
    is_blocked: bool
    is_empty: bool


class _SimpleHTMLTextExtractor(HTMLParser):
    """Stdlib HTML fallback extracting title, meta description, headings, and body text."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self._in_heading = False
        self.title_parts: List[str] = []
        self.heading_parts: List[str] = []
        self.body_parts: List[str] = []
        self.meta_description = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if t == "title":
            self._in_title = True
        elif t in {"h1", "h2", "h3"}:
            self._in_heading = True
        elif t == "meta":
            ad = {k.lower(): (v or "") for k, v in attrs}
            if ad.get("name", "").lower() == "description" or ad.get("property", "").lower() == "og:description":
                if not self.meta_description and ad.get("content"):
                    self.meta_description = ad["content"]

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t == "title":
            self._in_title = False
        elif t in {"h1", "h2", "h3"}:
            self._in_heading = False

    def handle_data(self, data: str) -> None:
        txt = _WHITESPACE_RE.sub(" ", data).strip()
        if not txt:
            return
        if self._in_title:
            self.title_parts.append(txt)
        elif self._skip_depth == 0:
            if self._in_heading:
                self.heading_parts.append(txt)
            self.body_parts.append(txt)


def _clean_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text or "").strip()


def _detect_access_block(title: str, body: str) -> bool:
    sample = f"{title} {body[:1200]}"
    if len(body) < 1200 and _BLOCK_PATTERNS.search(sample):
        return True
    return False


def extract_content(html: str, min_body_chars: int = 80) -> ExtractedContent:
    """Extract clean article content from HTML with layered fallbacks."""
    if not html or not html.strip():
        return ExtractedContent("", "", "", "", "empty", False, True)

    title = ""
    meta_desc = ""
    headings = ""
    body_text = ""
    method = "empty"

    # Extract title/meta/headings cleanly via BeautifulSoup if installed, else stdlib HTMLParser
    try:
        from bs4 import BeautifulSoup  # type: ignore

        soup = BeautifulSoup(html, "html.parser")
        if soup.title and soup.title.string:
            title = _clean_text(soup.title.string)
        meta_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)}) or soup.find(
            "meta", attrs={"property": re.compile(r"^og:description$", re.I)}
        )
        if meta_tag and meta_tag.get("content"):
            meta_desc = _clean_text(str(meta_tag["content"]))
        h_texts = [_clean_text(h.get_text(" ")) for h in soup.find_all(["h1", "h2", "h3"])[:12]]
        headings = " | ".join(h for h in h_texts if h)

        # Primary body extraction: Trafilatura
        try:
            import trafilatura  # type: ignore

            extracted = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=False,
                no_fallback=False,
            )
            if extracted and len(_clean_text(extracted)) >= min_body_chars:
                body_text = _clean_text(extracted)
                method = "trafilatura"
        except Exception:
            pass

        if not body_text:
            for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "aside", "form"]):
                tag.decompose()
            main = soup.find("article") or soup.find("main") or soup.body or soup
            body_text = _clean_text(main.get_text(" "))
            if body_text:
                method = "beautifulsoup"
    except Exception:
        # Try Trafilatura directly even if BS4 is missing
        try:
            import trafilatura  # type: ignore

            extracted = trafilatura.extract(html, include_comments=False, include_tables=False)
            if extracted and len(_clean_text(extracted)) >= min_body_chars:
                body_text = _clean_text(extracted)
                method = "trafilatura"
        except Exception:
            pass

        parser = _SimpleHTMLTextExtractor()
        try:
            parser.feed(html)
        except Exception:
            pass
        title = _clean_text(" ".join(parser.title_parts))
        meta_desc = _clean_text(parser.meta_description)
        headings = _clean_text(" | ".join(parser.heading_parts[:12]))
        if not body_text:
            body_text = _clean_text(" ".join(parser.body_parts))
            if body_text:
                method = "html_parser"

    is_blocked = _detect_access_block(title, body_text)
    is_empty = (len(body_text) < min_body_chars and len(title) < 20)
    if is_empty and not is_blocked:
        method = "empty"

    return ExtractedContent(
        title=title[:300],
        meta_description=meta_desc[:400],
        headings=headings[:500],
        body_text=body_text[:20000],
        method=method,
        is_blocked=is_blocked,
        is_empty=is_empty,
    )
