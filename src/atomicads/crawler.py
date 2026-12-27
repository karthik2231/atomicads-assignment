"""Selective, respectful, rate-limited web crawler with explicit redirect handling,
conservative robots.txt compliance, SQLite cache, and per-log reconciliation."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

from .cache import CURRENT_EXTRACTION_VERSION, CURRENT_POLICY_VERSION, CachedCrawlEntry, CrawlCache
from .content_extractor import extract_content
from .preprocessing import extract_domain
from .scoring import ScoredRecord

logger = logging.getLogger(__name__)


@dataclass
class CrawlCandidate:
    """URL selected as eligible for selective crawling."""

    record: ScoredRecord
    sampled_count: int
    reason: str
    priority: float
    log_type: str  # "match" | "miss"


@dataclass
class CrawlStats:
    """Reconciled summary statistics from a selective crawl run."""

    evaluated: int = 0
    selected: int = 0
    selected_match: int = 0
    selected_miss: int = 0
    deferred_budget: int = 0
    deferred_match: int = 0
    deferred_miss: int = 0
    attempted: int = 0
    attempted_match: int = 0
    attempted_miss: int = 0
    new_network_requests: int = 0
    cache_hits: int = 0
    fetched_ok: int = 0
    usable_extractions: int = 0
    rescored_ok: int = 0
    rescored_ok_match: int = 0
    rescored_ok_miss: int = 0
    rescored_failed: int = 0
    rescored_failed_match: int = 0
    rescored_failed_miss: int = 0
    robots_blocked: int = 0
    timeouts: int = 0
    http_errors: int = 0
    network_errors: int = 0
    empty_extractions: int = 0
    blocked_content: int = 0
    unsafe_urls: int = 0
    non_html: int = 0
    too_large: int = 0
    redirect_limit: int = 0
    band_changes: int = 0
    elapsed_seconds: float = 0.0
    uncached_elapsed_seconds: float = 0.0
    crawl_percentage: float = 0.0
    failure_rate: float = 0.0
    enabled: bool = False
    reasons_breakdown: Dict[str, int] = field(default_factory=dict)


def select_crawl_candidates(
    records: Sequence[ScoredRecord],
    sampled_counts: Sequence[int],
    log_type: str,
    crawler_cfg: Dict[str, object],
    global_max_count: Optional[int] = None,
) -> List[CrawlCandidate]:
    """Select ONLY ambiguous/low-evidence URLs that genuinely need crawling.

    Uses a shared traffic-priority scale (global_max_count) across match and miss
    logs so one log does not systematically starve the other.
    """
    sel_cfg = crawler_cfg.get("selection") or {}
    border_min = int(sel_cfg.get("borderline_min", 35))
    border_max = int(sel_cfg.get("borderline_max", 72))
    max_conf = float(sel_cfg.get("max_confidence_for_crawl", 0.68))
    min_tok = int(sel_cfg.get("min_tokens_for_no_crawl", 2))
    w_traffic = float(sel_cfg.get("traffic_weight", 0.35))
    w_unc = float(sel_cfg.get("uncertainty_weight", 0.65))

    max_count = max(1, global_max_count if global_max_count is not None else (max(sampled_counts) if sampled_counts else 1))
    candidates: List[CrawlCandidate] = []

    for rec, cnt in zip(records, sampled_counts):
        # Never crawl high-confidence clear decisions or hard exclusions just to satisfy a quota
        if rec.hard_excluded and rec.confidence >= 0.70:
            continue
        if (rec.score >= 78 or rec.score <= 28) and rec.confidence >= 0.72 and not rec.is_opaque:
            continue

        triggers: List[str] = []
        if rec.is_opaque:
            triggers.append("opaque_url")
        if rec.informative_token_count < min_tok:
            triggers.append("few_tokens")
        if border_min <= rec.score <= border_max and rec.confidence < max_conf:
            triggers.append("borderline_score")
        if rec.has_conflict:
            triggers.append("topic_conflict")
        if rec.domain_reliance:
            triggers.append("domain_reliance")

        if not triggers:
            continue

        uncertainty = max(0.0, 1.0 - rec.confidence)
        ambiguity_bonus = 1.0 - min(1.0, abs(rec.score - 55.0) / 45.0)
        traffic_norm = min(1.0, (cnt / max_count) ** 0.35)
        priority = w_unc * (0.65 * uncertainty + 0.35 * ambiguity_bonus) + w_traffic * traffic_norm
        if rec.is_opaque:
            priority += 0.10
        candidates.append(
            CrawlCandidate(
                record=rec,
                sampled_count=int(cnt),
                reason=",".join(triggers),
                priority=round(priority, 5),
                log_type=log_type,
            )
        )

    candidates.sort(key=lambda c: (-c.priority, -c.sampled_count, c.record.url))
    return candidates


def allocate_crawl_budget(
    match_cands: Sequence[CrawlCandidate],
    miss_cands: Sequence[CrawlCandidate],
    budget: int,
    match_budget_share: float = 0.40,
) -> List[CrawlCandidate]:
    """Allocate crawl budget across both logs without forcing high-confidence crawls."""
    if budget <= 0:
        return []
    match_quota = min(len(match_cands), max(0, int(round(budget * match_budget_share))))
    miss_quota = min(len(miss_cands), max(0, budget - match_quota))

    chosen_match = list(match_cands[:match_quota])
    chosen_miss = list(miss_cands[:miss_quota])

    # Backfill unused quota from the other log if still eligible
    remaining = budget - (len(chosen_match) + len(chosen_miss))
    if remaining > 0 and len(match_cands) > len(chosen_match):
        extra = list(match_cands[len(chosen_match) : len(chosen_match) + remaining])
        chosen_match.extend(extra)
        remaining -= len(extra)
    if remaining > 0 and len(miss_cands) > len(chosen_miss):
        extra = list(miss_cands[len(chosen_miss) : len(chosen_miss) + remaining])
        chosen_miss.extend(extra)

    combined = chosen_match + chosen_miss
    combined.sort(key=lambda c: (-c.priority, -c.sampled_count, c.record.url))
    return combined


def is_safe_http_url(url: str) -> Tuple[bool, str]:
    """Validate URL scheme and reject literal local/private/loopback/reserved IP targets."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False, f"unsupported_scheme:{parsed.scheme}"
    host = parsed.hostname
    if not host:
        return False, "missing_host"
    if host.lower() in {"localhost", "127.0.0.1", "::1"} or host.lower().endswith(".local"):
        return False, "local_host"
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "private_or_reserved_ip"
    except ValueError:
        pass
    return True, "ok"


def _resolve_is_safe_ip(host: str) -> Tuple[bool, str]:
    """Check resolved DNS A/AAAA records before connecting (best-effort DNS-level check;
    does not fully prevent DNS rebinding without pinning socket IP)."""
    try:
        infos = socket.getaddrinfo(host, None)
        if not infos:
            return False, "dns_no_records"
        for info in infos:
            ip_str = info[4][0]
            ip = ipaddress.ip_address(ip_str)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False, f"resolved_private_ip:{ip_str}"
        return True, "ok"
    except Exception as exc:
        return False, f"dns_resolution_failed:{type(exc).__name__}"


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable automatic redirects so every hop is explicitly validated and rate-limited."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


class SelectiveCrawler:
    """Async per-domain rate-limited selective crawler with explicit redirect validation
    and conservative robots.txt compliance."""

    def __init__(
        self,
        cache: CrawlCache,
        crawler_cfg: Dict[str, object],
        fetcher: Optional[Callable[[str, float, int, str], Tuple[int, str, str, str]]] = None,
        ip_resolver: Optional[Callable[[str], Tuple[bool, str]]] = None,
    ) -> None:
        self.cache = cache
        self.budget = int(crawler_cfg.get("budget", 250))
        self.match_budget_share = float(crawler_cfg.get("match_budget_share", 0.40))
        self.max_concurrency = int(crawler_cfg.get("max_concurrency", 10))
        self.per_domain_delay = float(crawler_cfg.get("per_domain_delay_seconds", 1.0))
        self.timeout = float(crawler_cfg.get("timeout_seconds", 8.0))
        self.max_bytes = int(crawler_cfg.get("max_response_bytes", 2_000_000))
        self.max_redirects = int(crawler_cfg.get("max_redirects", 4))
        self.user_agent = str(
            crawler_cfg.get("user_agent", "AtomicAdsContextualBot/1.0 (+research-assignment)")
        )
        # Conservative default: disallow when robots.txt permissions cannot be established
        self.robots_unknown_policy = str(crawler_cfg.get("robots_unknown_policy", "disallow")).lower()
        # Version-aware cache provenance enforcement: legacy_v1 records never silently bypass current policy
        self.allow_legacy_cache = bool(crawler_cfg.get("allow_legacy_cache", False))
        self._domain_last_request: Dict[str, float] = {}
        self._domain_locks: Dict[str, asyncio.Lock] = {}
        self._robots_locks: Dict[str, asyncio.Lock] = {}
        # Optional injectable sync fetcher for unit tests:
        # (url, timeout, max_bytes, ua) -> (status, location_or_final_url, content_type, body)
        self._custom_fetcher = fetcher
        self._ip_resolver = ip_resolver or _resolve_is_safe_ip

    def _get_domain_lock(self, domain: str) -> asyncio.Lock:
        lock = self._domain_locks.get(domain)
        if lock is None:
            lock = asyncio.Lock()
            self._domain_locks[domain] = lock
        return lock

    def _get_robots_lock(self, domain: str) -> asyncio.Lock:
        lock = self._robots_locks.get(domain)
        if lock is None:
            lock = asyncio.Lock()
            self._robots_locks[domain] = lock
        return lock

    async def _rate_limit(self, domain: str) -> None:
        lock = self._get_domain_lock(domain)
        async with lock:
            now = time.monotonic()
            last = self._domain_last_request.get(domain, 0.0)
            wait = self.per_domain_delay - (now - last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._domain_last_request[domain] = time.monotonic()

    def _sync_http_get_single_hop(self, url: str) -> Tuple[int, str, str, str]:
        """Execute ONE HTTP request WITHOUT auto-following redirects."""
        if self._custom_fetcher is not None:
            return self._custom_fetcher(url, self.timeout, self.max_bytes, self.user_agent)

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9",
            },
        )
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=self.timeout) as resp:  # nosec B310
                status = int(getattr(resp, "status", 200))
                final_url = str(resp.geturl())
                ctype = str(resp.headers.get("Content-Type", ""))
                raw = resp.read(self.max_bytes + 1)
                if len(raw) > self.max_bytes:
                    return status, final_url, ctype, "__TOO_LARGE__"
                body = raw.decode("utf-8", errors="replace")
                return status, final_url, ctype, body
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            location = str(exc.headers.get("Location", "")) if exc.headers else ""
            if status in {301, 302, 303, 307, 308} and location:
                return status, location, "", ""
            raise

    @staticmethod
    def _origin_key(url: str) -> str:
        p = urlparse(url)
        scheme = (p.scheme or "https").lower()
        host = (p.hostname or "").lower()
        port = p.port
        if port and not ((scheme == "https" and port == 443) or (scheme == "http" and port == 80)):
            return f"{scheme}://{host}:{port}"
        return f"{scheme}://{host}"

    async def _check_robots(self, origin: str, target_url: str) -> Tuple[bool, str, int]:
        """Conservative origin-aware robots.txt check with per-origin lock."""
        made_reqs = 0
        # Support both full origin keys ('https://example.com') and legacy bare domains
        origin_key = origin if "://" in origin else f"https://{origin}"
        rlock = self._get_robots_lock(origin_key)
        async with rlock:
            cached = self.cache.get_robots(origin_key, require_policy_version=CURRENT_POLICY_VERSION)
            if cached is not None:
                robots_txt, status_code, _ = cached
            else:
                robots_url = f"{origin_key}/robots.txt"
                domain = urlparse(robots_url).hostname or origin_key
                safe, safe_reason = is_safe_http_url(robots_url)
                if not safe:
                    return False, f"robots_unsafe:{safe_reason}", 0
                if self._custom_fetcher is None:
                    ip_ok, ip_reason = await asyncio.to_thread(self._ip_resolver, domain)
                    if not ip_ok:
                        return False, f"robots_unsafe:{ip_reason}", 0

                await self._rate_limit(domain)
                made_reqs += 1
                try:
                    status_code, loc, _, body = await asyncio.to_thread(self._sync_http_get_single_hop, robots_url)
                    if status_code in {301, 302, 303, 307, 308}:
                        if not loc:
                            status_code, body = 0, ""
                        else:
                            next_url = urljoin(robots_url, loc)
                            s2, _ = is_safe_http_url(next_url)
                            nd = extract_domain(next_url)
                            ip2 = True if self._custom_fetcher is not None else (await asyncio.to_thread(self._ip_resolver, nd))[0]
                            if s2 and ip2:
                                await self._rate_limit(nd)
                                made_reqs += 1
                                status_code, _, _, body = await asyncio.to_thread(self._sync_http_get_single_hop, next_url)
                                if status_code in {301, 302, 303, 307, 308}:
                                    status_code, body = 0, ""
                            else:
                                status_code, body = 403, ""
                    if body == "__TOO_LARGE__":
                        robots_txt = "__TOO_LARGE__"
                        status_code = 413
                    else:
                        robots_txt = body
                    self.cache.put_robots(origin_key, robots_txt, status_code, policy_version=CURRENT_POLICY_VERSION)
                except urllib.error.HTTPError as exc:
                    status_code = int(exc.code)
                    robots_txt = ""
                    self.cache.put_robots(origin_key, robots_txt, status_code, policy_version=CURRENT_POLICY_VERSION)
                except Exception:
                    status_code = 0
                    robots_txt = ""
                    self.cache.put_robots(origin_key, robots_txt, status_code, policy_version=CURRENT_POLICY_VERSION)

        # Evaluate status conservatively — only 200, 404, 410 can ever authorize crawling
        if robots_txt == "__TOO_LARGE__" or status_code == 413:
            return False, "robots_oversized_disallow", made_reqs
        if status_code in {404, 410}:
            return True, f"robots_missing_http_{status_code}", made_reqs
        if status_code in {401, 403}:
            return False, f"robots_denied_http_{status_code}", made_reqs
        if status_code != 200:
            if self.robots_unknown_policy == "disallow":
                return False, f"robots_unavailable_http_{status_code}", made_reqs
            return True, f"robots_unknown_allow_http_{status_code}", made_reqs

        if not robots_txt.strip():
            return True, "robots_empty_200", made_reqs

        rp = RobotFileParser()
        rp.parse(robots_txt.splitlines())
        allowed = rp.can_fetch(self.user_agent, target_url)
        return allowed, "robots_allowed" if allowed else "robots_disallowed", made_reqs

    async def fetch_one(self, candidate: CrawlCandidate) -> tuple[CachedCrawlEntry, bool, int]:
        """Fetch and extract a single URL with explicit per-hop validation.

        Returns (entry, was_cache_hit, network_requests_made).
        """
        orig = candidate.record.url
        cached = self.cache.get_page(orig)
        if cached is not None:
            is_current_policy = (cached.policy_version == CURRENT_POLICY_VERSION)
            is_current_extract = (cached.extraction_version == CURRENT_EXTRACTION_VERSION)
            if (is_current_policy and is_current_extract) or self.allow_legacy_cache:
                return cached, True, 0
            # Legacy or outdated-extraction cache record: do NOT silently treat as current-policy compliant
            logger.debug(
                "Bypassing legacy cache entry for %s (policy=%s, extract=%s)",
                orig,
                cached.policy_version,
                cached.extraction_version,
            )

        url = orig if orig.startswith(("http://", "https://")) else f"https://{orig}"
        net_reqs = 0
        visited: set[str] = set()

        for hop in range(self.max_redirects + 1):
            if url in visited:
                entry = CachedCrawlEntry(
                    orig, url, None, "redirect_limit", "redirect_loop", time.time(), "", "", "", "", "none", candidate.reason
                )
                self.cache.put_page(entry)
                return entry, False, net_reqs
            visited.add(url)

            safe, safe_reason = is_safe_http_url(url)
            if not safe:
                entry = CachedCrawlEntry(
                    orig, url, None, "unsafe_url", safe_reason, time.time(), "", "", "", "", "none", candidate.reason
                )
                self.cache.put_page(entry)
                return entry, False, net_reqs

            domain = extract_domain(url)
            if self._custom_fetcher is None:
                ip_ok, ip_reason = await asyncio.to_thread(self._ip_resolver, domain)
                if not ip_ok:
                    entry = CachedCrawlEntry(
                        orig, url, None, "unsafe_url", ip_reason, time.time(), "", "", "", "", "none", candidate.reason
                    )
                    self.cache.put_page(entry)
                    return entry, False, net_reqs

            origin_key = self._origin_key(url)
            allowed, rob_reason, rob_reqs = await self._check_robots(origin_key, url)
            net_reqs += rob_reqs
            if not allowed:
                entry = CachedCrawlEntry(
                    orig, url, None, "robots_blocked", rob_reason, time.time(), "", "", "", "", "none", candidate.reason,
                    policy_version=CURRENT_POLICY_VERSION, extraction_version=CURRENT_EXTRACTION_VERSION, robots_outcome=rob_reason,
                )
                self.cache.put_page(entry)
                return entry, False, net_reqs

            await self._rate_limit(domain)
            net_reqs += 1
            try:
                status, loc_or_final, ctype, body = await asyncio.to_thread(self._sync_http_get_single_hop, url)
            except urllib.error.HTTPError as exc:
                entry = CachedCrawlEntry(
                    orig, url, int(exc.code), "http_error", f"http_{exc.code}", time.time(), "", "", "", "", "none", candidate.reason
                )
                self.cache.put_page(entry)
                return entry, False, net_reqs
            except (TimeoutError, socket.timeout):
                entry = CachedCrawlEntry(
                    orig, url, None, "timeout", "timeout", time.time(), "", "", "", "", "none", candidate.reason
                )
                self.cache.put_page(entry)
                return entry, False, net_reqs
            except Exception as exc:
                entry = CachedCrawlEntry(
                    orig, url, None, "network_error", type(exc).__name__, time.time(), "", "", "", "", "none", candidate.reason
                )
                self.cache.put_page(entry)
                return entry, False, net_reqs

            # Explicit redirect handling: loop and validate the next hop BEFORE connecting
            if status in {301, 302, 303, 307, 308} and loc_or_final:
                if hop >= self.max_redirects:
                    entry = CachedCrawlEntry(
                        orig, url, status, "redirect_limit", f"exceeded_{self.max_redirects}_redirects", time.time(), "", "", "", "", "none", candidate.reason
                    )
                    self.cache.put_page(entry)
                    return entry, False, net_reqs
                url = urljoin(url, loc_or_final)
                continue

            if status >= 400:
                entry = CachedCrawlEntry(
                    orig, loc_or_final or url, status, "http_error", f"http_{status}", time.time(), "", "", "", "", "none", candidate.reason
                )
                self.cache.put_page(entry)
                return entry, False, net_reqs

            if body == "__TOO_LARGE__":
                entry = CachedCrawlEntry(
                    orig, loc_or_final or url, status, "too_large", "max_response_bytes", time.time(), "", "", "", "", "none", candidate.reason
                )
                self.cache.put_page(entry)
                return entry, False, net_reqs

            if ctype and "html" not in ctype.lower() and "text/plain" not in ctype.lower():
                entry = CachedCrawlEntry(
                    orig, loc_or_final or url, status, "non_html", ctype[:60], time.time(), "", "", "", "", "none", candidate.reason
                )
                self.cache.put_page(entry)
                return entry, False, net_reqs

            extracted = extract_content(body)
            has_usable_text = bool((extracted.body_text or "").strip())
            if extracted.is_blocked:
                crawl_status = "blocked_content"
                fail_cat = "access_block_or_captcha"
            elif extracted.is_empty or not has_usable_text:
                crawl_status = "empty_extraction"
                fail_cat = "empty_or_boilerplate"
            else:
                crawl_status = "ok"
                fail_cat = ""

            entry = CachedCrawlEntry(
                original_url=orig,
                final_url=loc_or_final or url,
                http_status=status,
                crawl_status=crawl_status,
                failure_category=fail_cat,
                fetched_at=time.time(),
                content_hash=self.cache.hash_content(extracted.body_text),
                title=extracted.title,
                headings=extracted.headings,
                extracted_text=extracted.body_text,
                extraction_method=extracted.method,
                crawl_reason=candidate.reason,
                policy_version=CURRENT_POLICY_VERSION,
                extraction_version=CURRENT_EXTRACTION_VERSION,
                robots_outcome=rob_reason,
            )
            self.cache.put_page(entry)
            return entry, False, net_reqs

        entry = CachedCrawlEntry(
            orig, url, None, "redirect_limit", f"exceeded_{self.max_redirects}_redirects", time.time(), "", "", "", "", "none", candidate.reason
        )
        self.cache.put_page(entry)
        return entry, False, net_reqs

    async def crawl_batch_async(
        self,
        to_crawl: Sequence[CrawlCandidate],
        total_eligible_match: int = 0,
        total_eligible_miss: int = 0,
    ) -> tuple[Dict[str, CachedCrawlEntry], CrawlStats]:
        t0 = time.perf_counter()
        sel_match = total_eligible_match or sum(1 for c in to_crawl if c.log_type == "match")
        sel_miss = total_eligible_miss or sum(1 for c in to_crawl if c.log_type == "miss")
        att_match = sum(1 for c in to_crawl if c.log_type == "match")
        att_miss = sum(1 for c in to_crawl if c.log_type == "miss")

        stats = CrawlStats(
            enabled=True,
            selected=sel_match + sel_miss,
            selected_match=sel_match,
            selected_miss=sel_miss,
            deferred_budget=max(0, (sel_match + sel_miss) - len(to_crawl)),
            deferred_match=max(0, sel_match - att_match),
            deferred_miss=max(0, sel_miss - att_miss),
        )
        for c in to_crawl:
            for r in c.reason.split(","):
                stats.reasons_breakdown[r] = stats.reasons_breakdown.get(r, 0) + 1

        sem = asyncio.Semaphore(max(1, self.max_concurrency))
        results: Dict[str, CachedCrawlEntry] = {}
        uncached_durations: List[float] = []

        async def _worker(cand: CrawlCandidate) -> None:
            async with sem:
                tw0 = time.perf_counter()
                entry, was_hit, net_reqs = await self.fetch_one(cand)
                dur = time.perf_counter() - tw0
                if net_reqs > 0 or not was_hit:
                    uncached_durations.append(dur)
                results[cand.record.url] = entry
                stats.attempted += 1
                stats.new_network_requests += net_reqs
                if cand.log_type == "match":
                    stats.attempted_match += 1
                else:
                    stats.attempted_miss += 1
                if was_hit:
                    stats.cache_hits += 1

                st = entry.crawl_status
                has_text = bool((entry.extracted_text or "").strip())
                if st == "ok" and has_text:
                    stats.fetched_ok += 1
                    stats.usable_extractions += 1
                elif st == "ok" and not has_text:
                    # Reconcile legacy cache rows where title passed but body text was empty
                    stats.fetched_ok += 1
                    stats.empty_extractions += 1
                elif st == "robots_blocked":
                    stats.robots_blocked += 1
                elif st == "timeout":
                    stats.timeouts += 1
                elif st == "http_error":
                    stats.http_errors += 1
                elif st == "network_error":
                    stats.network_errors += 1
                elif st == "empty_extraction":
                    stats.fetched_ok += 1
                    stats.empty_extractions += 1
                elif st == "blocked_content":
                    stats.blocked_content += 1
                elif st == "unsafe_url":
                    stats.unsafe_urls += 1
                elif st == "non_html":
                    stats.non_html += 1
                elif st == "too_large":
                    stats.too_large += 1
                elif st == "redirect_limit":
                    stats.redirect_limit += 1

        await asyncio.gather(*(_worker(c) for c in to_crawl))
        elapsed = round(time.perf_counter() - t0, 3)
        stats.elapsed_seconds = elapsed
        # Sum of uncached request wall durations divided by effective concurrency gives honest active time
        stats.uncached_elapsed_seconds = round(sum(uncached_durations), 3) if uncached_durations else 0.0
        if stats.attempted > 0:
            stats.failure_rate = round((stats.attempted - stats.usable_extractions) / stats.attempted, 4)
        return results, stats

    def crawl_batch(
        self,
        to_crawl: Sequence[CrawlCandidate],
        total_eligible_match: int = 0,
        total_eligible_miss: int = 0,
    ) -> tuple[Dict[str, CachedCrawlEntry], CrawlStats]:
        # Clear loop-bound asyncio locks between separate asyncio.run() calls
        # while preserving _domain_last_request timestamps for rate limiting.
        self._domain_locks.clear()
        self._robots_locks.clear()
        return asyncio.run(self.crawl_batch_async(to_crawl, total_eligible_match, total_eligible_miss))
