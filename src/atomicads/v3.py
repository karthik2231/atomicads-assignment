"""V3 campaign evidence layer. Works on fresh hybrid scores or frozen V2 diagnostics.

The base score remains available for audit. Rule evidence is drawn from URL paths
(and explicit page titles on fresh runs), never from annotation labels.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
import re
import time
from urllib.parse import unquote

import yaml

from .cache import CrawlCache
from .crawler import SelectiveCrawler
from .preprocessing import URLPreprocessor, ParsedURL
from .scoring import HybridRelevanceScorer, ScoredRecord, classify_band

POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "v3_policy.yaml"
STATE_ZIP = re.compile(r"^realestateandhomes-detail/[^/]+_([^_/]+)_([a-z]{2})_(\d{5})(?:_[a-z0-9-]+)?(?:/|$)", re.I)
FOREIGN_COUNTRIES = set("uk england scotland wales ireland france italy germany spain canada ontario quebec australia india mexico japan china russia europe singapore dubai".split())
FOREIGN_MULTI = ("united kingdom", "new zealand", "british columbia", "hong kong", "south africa")


def normalized(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", unquote(text).lower()))


def has(text: str, phrase: str) -> bool:
    return f" {normalized(phrase)} " in f" {text} "


class V3Preprocessor(URLPreprocessor):
    """Recognize state+ZIP in actual US property detail paths, case independently."""
    def parse(self, raw_url: str) -> ParsedURL:
        parsed = super().parse(raw_url)
        is_realtor = parsed.base_domain == "realtor.com"
        if not is_realtor:
            parsed.flags = [f for f in parsed.flags if f not in ("realtor_search", "realtor_detail")]
        if is_realtor and "realtor_detail" in parsed.flags:
            match = STATE_ZIP.search(unquote(parsed.path))
            if match and match.group(2).lower() in self.us_state_codes:
                # Full country terms override or contradict US cues. City names can be shared.
                path = normalized(match.group(1))
                countries = sorted(c for c in FOREIGN_COUNTRIES if has(path, c))
                countries += [c for c in FOREIGN_MULTI if has(path, c)]
                state = match.group(2).upper()
                parsed.geo_status = "unknown" if countries else "us"
                parsed.geo_evidence = (f"Contradictory location: {state} ZIP pattern and {countries[0]}"
                                       if countries else f"US state code + ZIP pattern ({state} {match.group(3)})")
                parsed.flags = [f for f in parsed.flags if f not in ("us_geo", "non_us_geo")]
                if parsed.geo_status == "us":
                    parsed.flags.append("us_geo")
        return parsed


@dataclass(frozen=True)
class Evidence:
    rule: str
    direction: str
    bound: int
    description: str


def listing_score(parsed: ParsedURL) -> tuple[int, str]:
    """Score a US listing URL by how well its filters fit new houses and townhomes."""
    parts = [unquote(p).lower() for p in parsed.path_segments[1:]]
    types = {t for p in parts if p.startswith("type-") for t in p[5:].split(",")}
    price_caps = [int(p.rsplit("-", 1)[1]) for p in parts if re.fullmatch(r"price-(na|\d+)-\d+", p)]
    if "shw-nc" in parts:
        return 92, "US new-construction listings"
    if "show-foreclosure" in parts:
        return 55, "US foreclosure listings, not new construction"
    if types and types <= {"land", "farm", "farms-ranches", "mfd-mobile-home"}:
        return 55, "US land, farm or mobile-home listings, not the advertised product"
    if price_caps and min(price_caps) <= 100000:
        return 60, "US listings capped at $100,000 or less, unlikely to be new homes"
    if types & {"single-family-home", "townhome"}:
        return 82, "US house or townhome listings; matches the product type"
    if types:
        return 66, "US condo or multi-family listings, not the advertised product"
    if "realtor_detail" in parsed.flags:
        return 74, "US single property page; new or resale unknown"
    return 76, "US home search by location; new or resale unknown"


class CampaignEvidenceLayer:
    def __init__(self, policy_path: Path = POLICY_PATH):
        self.config = yaml.safe_load(policy_path.read_text(encoding="utf-8"))

    def detect(self, parsed: ParsedURL, title: str = "") -> Evidence | None:
        # Apply structured sections to paths only; topic phrases to the slug
        # and (when supplied) actual page title. Avoid navigation/body chatter.
        segments = [unquote(x).lower() for x in parsed.path_segments]
        slug = normalized(parsed.path_segments[-1]) if parsed.path_segments else ""
        path = normalized(parsed.path)
        heading = normalized(title)
        subject = heading or slug
        shield = any(has(subject, p) for p in self.config["housing_phrases"])
        # Room-specific styling within a design section is residential, even
        # if a sports/food theme appears in the headline.
        if any(s in {"home-design", "interior-design", "decorating-ideas", "design-decorate", "kitchen-design"} for s in segments[:-1]):
            shield |= any(has(subject, p) for p in ("bedroom", "bathroom", "living room", "kitchen", "decorating", "decor", "countertops", "cabinetry", "cabinets", "flooring", "paint"))
        housing_subject = any(has(subject, p) for p in self.config["property_types"])
        rental = any(has(path, p) or has(heading, p) for p in self.config["rental_phrases"])
        # Explicit page title about an excluded topic overrides a generic housing path.
        listing = "realtor_search" in parsed.flags or "realtor_detail" in parsed.flags
        if not shield and not housing_subject and not (listing and parsed.geo_status == "us"):
            for name, spec in self.config["rules"].items():
                hit = next((p for p in spec.get("sections", []) if p in segments), None)
                if not hit:
                    hit = next((p for p in spec.get("phrases", []) if has(subject, p) or (not heading and has(path,p))), None)
                if not hit and spec.get("any_of"):
                    # Each group must match, with at least one cue in the subject.
                    found = [next((p for p in group if has(path,p) or has(subject,p)), None)
                             for group in spec["any_of"]]
                    if all(found) and any(has(subject,p) for p in found):
                        hit = ", ".join(found)
                if hit:
                    return Evidence(name, "cap", 30, f"{name.replace('_',' ')} evidence ({hit})")
        if rental or parsed.geo_status != "us":
            return None
        if "realtor_search" in parsed.flags or "realtor_detail" in parsed.flags:
            score, why = listing_score(parsed)
            return Evidence("us_property_page", "set", score, why)
        # Real-estate editorial page: require an identified residential property
        # and either sale language, an explicit sale-oriented section, or lot + price-like slug.
        editorial = any(s in ("unique-homes", "homes-for-sale", "real-estate-listings") for s in segments[:-1])
        sale = any(has(subject, p) for p in ("for sale", "on the market", "asking price", "listed for"))
        price_like = bool(re.search(r"[-_]\d{5,7}$", segments[-1])) if segments else False
        lot = any(has(subject,p) for p in ("acre","acres","acreage","lot"))
        if housing_subject and (sale or editorial or (price_like and lot)):
            return Evidence("residential_property_editorial", "floor", 74,
                            "US residential property editorial with sale/lot/listing context")
        return None

    def apply(self, record: ScoredRecord, parsed: ParsedURL, title: str = "", *, corrected_false_foreign: bool = False) -> Evidence | None:
        rule = self.detect(parsed, title)
        if rule is None:
            return None
        # Preserve clear exclusions and non-US restrictions. A positive URL cue
        # cannot undo them, especially if retrieved page content says otherwise.
        if rule.direction in ("floor", "set") and (record.hard_excluded or (record.score < 40 and not corrected_false_foreign) or parsed.geo_status != "us"):
            return None
        # Replayed content can disagree with URL structure. Do not overrule a
        # strongly opposite content decision without inspecting the page text.
        if record.scored_from == "crawl" and ((rule.direction == "cap" and record.score >= 70) or
                                                 (rule.direction in ("floor", "set") and record.score < 40)):
            return None
        old = record.score
        if rule.direction == "set":
            new = rule.bound
        else:
            new = min(old, rule.bound) if rule.direction == "cap" else max(old, rule.bound)
        if new == old:
            return None
        record.score = new
        record.band = classify_band(new)
        # Keep baseline confidence and component scores unchanged. Rule evidence
        # is textual; it is not an empirically calibrated probability.
        if rule.direction == "cap":
            record.top_neg_topic = rule.rule.replace("_", " ")
        else:
            record.top_pos_topic = "residential home buying and selling"
        record.reason = f"V3 {'title/URL' if title else 'URL'} evidence: {rule.description}. Base score {old}; adjusted to {new}."
        if record.scored_from == "crawl":
            record.reason += " Prior retrieved-content score retained as a component."
        elif record.scored_from == "crawl_failed":
            record.reason += " Earlier crawl failed; URL evidence only."
        return rule


class V3HybridScorer(HybridRelevanceScorer):
    def __init__(self, campaign_config, settings, device_override=None):
        super().__init__(campaign_config, settings, device_override=device_override)
        self.policy = CampaignEvidenceLayer()

    def score_urls(self, parsed_urls):
        records = super().score_urls(parsed_urls)
        for record, parsed in zip(records, parsed_urls):
            decided = self.policy.apply(record, parsed)
            if decided is None and parsed.geo_status == "us" and record.score >= 70 and "realtor_detail" in parsed.flags:
                record.reason = f"US residential property detail ({parsed.geo_evidence}); current sale status unverified."
        return records

    def rescore_with_content(self, record, parsed, title, headings, body_text):
        super().rescore_with_content(record, parsed, title, headings, body_text)
        self.policy.apply(record, parsed, title)
        return record


def retryable(entry) -> bool:
    # No retry on robots, access denial, rate limit, CAPTCHA, or unsafe targets.
    return entry.crawl_status in {"timeout", "network_error"} or (
        entry.crawl_status == "http_error" and entry.http_status in {500, 502, 504})


class RecoveryCache(CrawlCache):
    def discard_transient(self, entry):
        if retryable(entry):
            with self._conn:
                self._conn.execute("DELETE FROM crawl_cache WHERE original_url=? AND fetched_at=?",
                                   (entry.original_url, entry.fetched_at))


class RetryingCrawler(SelectiveCrawler):
    """Bounded retry of transient page failures, honoring the base robots/rate policy."""
    def __init__(self, cache, crawler_cfg, **kwargs):
        super().__init__(cache, crawler_cfg, **kwargs)
        self.max_retries = max(0, min(2, int(crawler_cfg.get("max_retries", 1))))
        self.retry_after = max(300., float(crawler_cfg.get("transient_cache_ttl_seconds", 3600)))
        self.retry_delay = max(1., float(crawler_cfg.get("retry_delay_seconds", 2)))

    async def fetch_one(self, candidate):
        entry, hit, requests = await super().fetch_one(candidate)
        # Newly failed fetches can retry immediately after backoff. Old cached
        # failures are retried only after expiry; a recent failure is respected.
        for attempt in range(self.max_retries):
            if not retryable(entry) or (hit and time.time() - entry.fetched_at < self.retry_after):
                break
            self.cache.discard_transient(entry)
            await asyncio.sleep(self.retry_delay * (2 ** attempt))
            entry, later_hit, more = await super().fetch_one(candidate)
            hit = hit and later_hit
            requests += more
        return entry, hit, requests
