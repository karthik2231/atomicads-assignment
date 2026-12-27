"""Persistent SQLite cache for webpage responses, extractions, and origin-aware robots.txt.

Explicitly persists and retrieves provenance metadata (`policy_version`,
`extraction_version`, `robots_outcome`) so legacy records remain clearly
distinguishable from records collected under the current crawler policy.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

CURRENT_POLICY_VERSION = "v2_conservative_robots_explicit_redirects"
CURRENT_EXTRACTION_VERSION = "v2_dominant_topic_clean"
LEGACY_POLICY_VERSION = "legacy_v1"


@dataclass
class CachedCrawlEntry:
    original_url: str
    final_url: str
    http_status: Optional[int]
    crawl_status: str
    failure_category: str
    fetched_at: float
    content_hash: str
    title: str
    headings: str
    extracted_text: str
    extraction_method: str
    crawl_reason: str
    policy_version: str = CURRENT_POLICY_VERSION
    extraction_version: str = CURRENT_EXTRACTION_VERSION
    robots_outcome: str = "legacy_unknown"


class CrawlCache:
    """Thread-safe SQLite cache storing fetched pages and origin-aware robots.txt rules."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS crawl_cache (
                    original_url TEXT PRIMARY KEY,
                    final_url TEXT,
                    http_status INTEGER,
                    crawl_status TEXT NOT NULL,
                    failure_category TEXT,
                    fetched_at REAL NOT NULL,
                    content_hash TEXT,
                    title TEXT,
                    headings TEXT,
                    extracted_text TEXT,
                    extraction_method TEXT,
                    crawl_reason TEXT,
                    policy_version TEXT NOT NULL DEFAULT 'legacy_v1',
                    extraction_version TEXT NOT NULL DEFAULT 'legacy_v1',
                    robots_outcome TEXT NOT NULL DEFAULT 'legacy_unknown'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS robots_cache (
                    domain TEXT PRIMARY KEY,
                    robots_txt TEXT,
                    status_code INTEGER,
                    fetched_at REAL NOT NULL,
                    policy_version TEXT NOT NULL DEFAULT 'legacy_v1'
                )
                """
            )
            # Safe additive migrations preserving all existing cached rows as legacy_v1
            for table, col, default in (
                ("crawl_cache", "policy_version", "'legacy_v1'"),
                ("crawl_cache", "extraction_version", "'legacy_v1'"),
                ("crawl_cache", "robots_outcome", "'legacy_unknown'"),
                ("robots_cache", "policy_version", "'legacy_v1'"),
            ):
                try:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} TEXT DEFAULT {default}")
                except sqlite3.OperationalError:
                    pass

    @staticmethod
    def hash_content(text: str) -> str:
        return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()[:24]

    def get_page(self, original_url: str) -> Optional[CachedCrawlEntry]:
        """Retrieve a cached page record with its exact stored provenance metadata."""
        cur = self._conn.execute(
            """
            SELECT original_url, final_url, http_status, crawl_status, failure_category,
                   fetched_at, content_hash, title, headings, extracted_text,
                   extraction_method, crawl_reason,
                   policy_version, extraction_version, robots_outcome
            FROM crawl_cache
            WHERE original_url = ?
            """,
            (original_url,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return CachedCrawlEntry(
            original_url=row[0],
            final_url=row[1] or "",
            http_status=row[2],
            crawl_status=row[3],
            failure_category=row[4] or "",
            fetched_at=float(row[5]),
            content_hash=row[6] or "",
            title=row[7] or "",
            headings=row[8] or "",
            extracted_text=row[9] or "",
            extraction_method=row[10] or "",
            crawl_reason=row[11] or "",
            policy_version=row[12] or LEGACY_POLICY_VERSION,
            extraction_version=row[13] or LEGACY_POLICY_VERSION,
            robots_outcome=row[14] or "legacy_unknown",
        )

    def put_page(self, entry: CachedCrawlEntry) -> None:
        """Persist a crawl entry including its explicit policy, extraction, and robots metadata."""
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO crawl_cache (
                    original_url, final_url, http_status, crawl_status, failure_category,
                    fetched_at, content_hash, title, headings, extracted_text,
                    extraction_method, crawl_reason,
                    policy_version, extraction_version, robots_outcome
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.original_url,
                    entry.final_url,
                    entry.http_status,
                    entry.crawl_status,
                    entry.failure_category,
                    entry.fetched_at or time.time(),
                    entry.content_hash,
                    entry.title,
                    entry.headings,
                    entry.extracted_text,
                    entry.extraction_method,
                    entry.crawl_reason,
                    entry.policy_version or LEGACY_POLICY_VERSION,
                    entry.extraction_version or LEGACY_POLICY_VERSION,
                    entry.robots_outcome or "legacy_unknown",
                ),
            )

    def get_robots(
        self,
        origin_or_domain: str,
        max_age_seconds: float = 86400.0,
        require_policy_version: Optional[str] = None,
    ) -> Optional[tuple[str, int, str]]:
        """Retrieve cached robots.txt entry keyed by full origin (or legacy domain).

        Returns (robots_txt, status_code, policy_version) or None if missing/expired/mismatched.
        """
        key = origin_or_domain.lower()
        cur = self._conn.execute(
            "SELECT robots_txt, status_code, fetched_at, policy_version FROM robots_cache WHERE domain = ?",
            (key,),
        )
        row = cur.fetchone()
        if not row:
            return None
        if (time.time() - float(row[2])) > max_age_seconds:
            return None
        stored_pv = row[3] or LEGACY_POLICY_VERSION
        if require_policy_version is not None and stored_pv != require_policy_version:
            return None
        return (row[0] or "", int(row[1] or 0), stored_pv)

    def put_robots(
        self,
        origin_or_domain: str,
        robots_txt: str,
        status_code: int,
        policy_version: str = CURRENT_POLICY_VERSION,
    ) -> None:
        """Store robots.txt entry with origin key and explicit policy version."""
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO robots_cache (domain, robots_txt, status_code, fetched_at, policy_version)
                VALUES (?, ?, ?, ?, ?)
                """,
                (origin_or_domain.lower(), robots_txt or "", int(status_code), time.time(), policy_version),
            )

    def close(self) -> None:
        self._conn.close()
