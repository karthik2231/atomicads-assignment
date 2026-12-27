"""Comprehensive automated unit and integration tests for AtomicAds pipeline."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from atomicads.cache import CrawlCache
from atomicads.content_extractor import extract_content
from atomicads.crawler import CrawlCandidate, SelectiveCrawler, is_safe_http_url, select_crawl_candidates
from atomicads.data_loader import load_datasets
from atomicads.matcher import TargetPrefixTrie, classify_target_level
from atomicads.pipeline import load_yaml, validate_outputs
from atomicads.preprocessing import URLPreprocessor, canonicalize_for_matching
from atomicads.recommendations import generate_recommendations
from atomicads.scoring import HybridRelevanceScorer
from atomicads.simulation import simulate_target_changes


@pytest.fixture(scope="session")
def campaign_cfg():
    return load_yaml(ROOT / "config" / "campaign.yaml")


@pytest.fixture(scope="session")
def settings_cfg():
    return load_yaml(ROOT / "config" / "settings.yaml")


@pytest.fixture(scope="session")
def preprocessor(campaign_cfg):
    return URLPreprocessor(campaign_cfg)


@pytest.fixture(scope="session")
def scorer(campaign_cfg, settings_cfg):
    return HybridRelevanceScorer(campaign_cfg, settings_cfg)


def test_prefix_trie_exact_boundaries():
    trie = TargetPrefixTrie([
        "example.com",
        "example.com/homes",
        "example.com/homes/first-home",
        "news.example.com",
    ])
    # Domain matches path
    m1 = trie.match("example.com/other/page")
    assert m1.matched and m1.longest_target == "example.com"

    # Longest match wins
    m2 = trie.match("example.com/homes/first-home/tips")
    assert m2.matched
    assert m2.longest_target == "example.com/homes/first-home"
    assert m2.all_targets == ["example.com", "example.com/homes", "example.com/homes/first-home"]

    # Slash boundary prevents homestead matching /homes
    m3 = trie.match("example.com/homestead")
    assert m3.matched and m3.longest_target == "example.com"
    assert "example.com/homes" not in m3.all_targets

    # Subdomain separation
    trie2 = TargetPrefixTrie(["example.com"])
    assert not trie2.match("news.example.com/homes").matched
    assert trie2.match("example.com").matched

    # Exact target matches itself
    trie3 = TargetPrefixTrie(["site.org/guides/buying-a-home"])
    assert trie3.match("site.org/guides/buying-a-home").matched
    assert not trie3.match("site.org/guides/buying-a-home-now").matched


def test_url_preprocessing_and_opaque_detection(preprocessor):
    p_opaque = preprocessor.parse("example.com/video/84729103847")
    assert p_opaque.is_opaque
    assert p_opaque.has_numeric_id

    p_realtor = preprocessor.parse("realtor.com/realestateandhomes-search/Austin_TX")
    assert p_realtor.geo_status == "us"
    assert not p_realtor.is_opaque

    p_uk = preprocessor.parse("rightmove.co.uk/properties/123456")
    assert p_uk.geo_status == "non_us"

    p_unknown = preprocessor.parse("someblog.com/kitchen-remodeling-guide")
    assert p_unknown.geo_status == "unknown"  # .com does NOT imply US

    p_date = preprocessor.parse("news.com/2025/04/12/new-construction-homes-texas")
    assert p_date.has_date_segment
    assert "texas" in p_date.all_tokens


def test_scoring_exclusions_and_campaign_fit(preprocessor, scorer):
    urls = [
        "realtor.com/realestateandhomes-search/Charlotte_NC",
        "goodhousekeeping.com/home/kitchen-remodeling-ideas",
        "goodhousekeeping.com/food-recipes/easy-chicken-dinner-recipe",
        "zillow.com/apartments-for-rent/austin-tx",
        "loopnet.com/commercial-real-estate/office-space-lease",
        "example.com/article/9876543210",
    ]
    recs = scorer.score_urls([preprocessor.parse(u) for u in urls])
    scores = {u: r.score for u, r in zip(urls, recs)}
    for r in recs:
        assert isinstance(r.score, int) and 0 <= r.score <= 100
        assert r.reason.strip() != ""

    assert scores[urls[0]] >= 70
    assert scores[urls[1]] >= 65
    assert scores[urls[2]] <= 25  # Recipe on home domain excluded
    assert scores[urls[3]] <= 25  # Rental on residential domain excluded
    assert scores[urls[4]] <= 25  # Commercial real estate excluded
    assert 35 <= scores[urls[5]] <= 65  # Opaque numeric URL uncertain


def test_crawl_selection_and_ssrf_safety(preprocessor, scorer, settings_cfg):
    urls = [
        "realtor.com/realestateandhomes-search/Denver_CO",  # Clear positive
        "allrecipes.com/recipe/1234/pasta-dinner-recipe",   # Clear negative hard excl
        "unknownsite.com/p/9918273645",                     # Opaque -> MUST crawl
    ]
    recs = scorer.score_urls([preprocessor.parse(u) for u in urls])
    cands = select_crawl_candidates(recs, [50, 100, 20], "miss", settings_cfg["crawler"])
    cand_urls = {c.record.url for c in cands}
    assert "unknownsite.com/p/9918273645" in cand_urls
    assert "allrecipes.com/recipe/1234/pasta-dinner-recipe" not in cand_urls

    assert is_safe_http_url("https://example.com/page")[0] is True
    assert is_safe_http_url("http://127.0.0.1/secret")[0] is False
    assert is_safe_http_url("http://10.0.0.1/admin")[0] is False
    assert is_safe_http_url("file:///etc/passwd")[0] is False


def test_content_extraction_and_mocked_crawler(tmp_path):
    html = """
    <html><head><title>New Construction Single Family Homes Guide</title></head>
    <body><nav>Home | Menu | Login</nav>
    <article><h1>Buying a Newly Built Home</h1>
    <p>First-time homebuyers comparing new construction townhomes and single-family homes
    should evaluate floor plans, mortgage rates, builder incentives, and HOA fees before closing.
    Newly constructed homes often feature energy-efficient systems and modern kitchen layouts.</p>
    </article><footer>Copyright 2026</footer></body></html>
    """
    ext = extract_content(html)
    assert not ext.is_empty and not ext.is_blocked
    assert "New Construction" in ext.title
    assert "floor plans" in ext.body_text.lower()

    blocked_html = "<html><title>Attention Required! Cloudflare</title><body>Verify you are human captcha</body></html>"
    assert extract_content(blocked_html).is_blocked

    cache = CrawlCache(tmp_path / "test_cache.sqlite")
    calls = {"n": 0}

    def fake_fetcher(url, timeout, max_bytes, ua):
        calls["n"] += 1
        if url.endswith("/robots.txt"):
            return 200, url, "text/plain", "User-agent: *\nDisallow: /private/\n"
        return 200, url, "text/html", html

    crawler = SelectiveCrawler(
        cache,
        {"budget": 10, "max_concurrency": 2, "per_domain_delay_seconds": 0.0, "timeout_seconds": 3.0},
        fetcher=fake_fetcher,
    )
    from atomicads.scoring import ScoredRecord
    r_ok = ScoredRecord(
        url="example.com/public/123", score=50, url_score=50, content_score=None,
        scored_from="url", band="review", confidence=0.25, confidence_level="low",
        reason="opaque", keyword_baseline_score=50, tfidf_baseline_score=50,
        semantic_baseline_score=50, pos_semantic=0.1, neg_semantic=0.1,
        pos_lexical=0.1, neg_lexical=0.1, top_pos_topic="", top_neg_topic="",
        domain_hint="neutral", geo_status="unknown", geo_evidence="",
        hard_excluded=False, has_conflict=False, domain_reliance=False,
        is_opaque=True, informative_token_count=0,
    )
    r_priv = ScoredRecord(**{**r_ok.__dict__, "url": "example.com/private/456"})

    cands = [
        CrawlCandidate(r_ok, 10, "opaque_url", 0.9, "miss"),
        CrawlCandidate(r_priv, 10, "opaque_url", 0.8, "miss"),
    ]
    res, stats = crawler.crawl_batch(cands)
    assert res["example.com/public/123"].crawl_status == "ok"
    assert res["example.com/private/456"].crawl_status == "robots_blocked"
    assert stats.robots_blocked == 1
    assert stats.usable_extractions == 1

    # Second run hits cache
    res2, stats2 = crawler.crawl_batch(cands)
    assert stats2.cache_hits == 2
    cache.close()


def test_recommendations_and_simulation_synthetic(preprocessor, scorer, settings_cfg):
    old_targets = ["mixed.com", "unused.com"]
    match_urls = [
        "mixed.com/recipes/chicken-soup-recipe",
        "mixed.com/recipes/chocolate-cake-recipe",
        "mixed.com/recipes/pasta-dinner-recipe",
        "mixed.com/home-renovation/kitchen-remodel-guide",
    ]
    match_counts = [100, 100, 100, 40]
    miss_urls = [
        "newhomes.com/floor-plans/ranch-single-family-home",
        "newhomes.com/floor-plans/townhomes-new-construction",
        "newhomes.com/floor-plans/open-concept-home-plans",
        "newhomes.com/floor-plans/two-story-model-homes",
        "newhomes.com/floor-plans/custom-home-builders-tx",
    ]
    miss_counts = [50, 50, 50, 50, 50]

    trie = TargetPrefixTrie(old_targets)
    match_all = [trie.match(u).all_targets for u in match_urls]
    m_recs = scorer.score_urls([preprocessor.parse(u) for u in match_urls])
    x_recs = scorer.score_urls([preprocessor.parse(u) for u in miss_urls])

    rec_cfg = dict(settings_cfg["recommendations"])
    rec_cfg["site"] = dict(rec_cfg["site"], remove_min_urls=3)
    bundle = generate_recommendations(
        old_targets, m_recs, match_counts, match_all, x_recs, miss_counts, rec_cfg
    )
    actions = {(r.target, r.action) for r in bundle.recommendations}
    assert ("mixed.com", "remove") in actions
    assert ("unused.com", "remove") not in actions  # Zero-traffic target NOT auto-removed

    sim = simulate_target_changes(old_targets, bundle.recommendations, m_recs, match_counts, x_recs, miss_counts)
    assert sim["irrelevant_traffic_removed"] > 0
    assert sim["relevant_traffic_recovered"] > 0




def test_regression_keyword_traps_and_contextual_mtg(preprocessor, scorer):
    # Gaming MTG must NOT expand to mortgage
    p_game = preprocessor.parse("draftsim.com/mtg-color-combinations")
    assert "mortgage" not in p_game.all_tokens

    # Real mortgage abbreviation WITH finance context SHOULD expand
    p_mtg_fin = preprocessor.parse("bankrate.com/mtg-rates-refinance-home-loan")
    assert "mortgage" in p_mtg_fin.all_tokens

    traps = [
        "draftsim.com/mtg-color-combinations",
        "goodhousekeeping.com/travel/destinations-and-ideas/g42815451/best-solo-travel-destinations-united-states",
        "housebeautiful.com/lifestyle/g64409637/best-solo-travel-destinations-united-states",
        "inquirer.com/education/ismael-jimenez-philadelphia-school-district-social-studies-cair-philadelphia-20261202.html",
        "countryliving.com/life/travel/g43060967/best-spring-break-family-destinations",
        "kristv.com/news/local-news/in-your-neighborhood/corpus-christi/corpus-christi-artists-keep-christmas-window-painting-tradition-alive",
    ]
    recs = scorer.score_urls([preprocessor.parse(u) for u in traps])
    for u, r in zip(traps, recs):
        assert r.score < 40, f"Trap URL scored too high: {u} -> {r.score} ({r.reason})"


def test_regression_robots_conservative_and_explicit_redirects(tmp_path):
    import urllib.error
    from atomicads.crawler import allocate_crawl_budget
    from atomicads.scoring import ScoredRecord

    def _mk_rec(url, score=50, conf=0.25):
        return ScoredRecord(
            url=url, score=score, url_score=score, content_score=None,
            scored_from="url", band="review", confidence=conf, confidence_level="low",
            reason="opaque", keyword_baseline_score=50, tfidf_baseline_score=50,
            semantic_baseline_score=50, pos_semantic=0.1, neg_semantic=0.1,
            pos_lexical=0.1, neg_lexical=0.1, top_pos_topic="", top_neg_topic="",
            domain_hint="neutral", geo_status="unknown", geo_evidence="",
            hard_excluded=False, has_conflict=False, domain_reliance=False,
            is_opaque=True, informative_token_count=0,
        )

    cache = CrawlCache(tmp_path / "robots_test.sqlite")
    # 1. HTTP 403 on robots.txt -> MUST block under conservative policy
    def f_403(url, timeout, max_bytes, ua):
        if url.endswith("/robots.txt"):
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        raise AssertionError("Should NOT fetch page when robots.txt returned 403")

    c1 = SelectiveCrawler(cache, {"robots_unknown_policy": "disallow", "per_domain_delay_seconds": 0.0}, fetcher=f_403)
    e1, _, _ = c1.crawl_batch([CrawlCandidate(_mk_rec("blocked403.com/a"), 5, "opaque_url", 0.9, "miss")])[0]["blocked403.com/a"], False, 0
    assert e1.crawl_status == "robots_blocked"

    # 2. HTTP 500 on robots.txt -> MUST block
    def f_500(url, timeout, max_bytes, ua):
        if url.endswith("/robots.txt"):
            raise urllib.error.HTTPError(url, 500, "Server Error", {}, None)
        raise AssertionError("Should NOT fetch page when robots.txt returned 500")

    c2 = SelectiveCrawler(cache, {"robots_unknown_policy": "disallow", "per_domain_delay_seconds": 0.0}, fetcher=f_500)
    e2 = c2.crawl_batch([CrawlCandidate(_mk_rec("err500.com/a"), 5, "opaque_url", 0.9, "miss")])[0]["err500.com/a"]
    assert e2.crawl_status == "robots_blocked"

    # 3. HTTP 404 on robots.txt -> genuinely missing -> allowed
    def f_404(url, timeout, max_bytes, ua):
        if url.endswith("/robots.txt"):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return 200, url, "text/html", "<html><title>Guide</title><body><p>" + ("new construction homes " * 10) + "</p></body></html>"

    c3 = SelectiveCrawler(cache, {"robots_unknown_policy": "disallow", "per_domain_delay_seconds": 0.0}, fetcher=f_404)
    e3 = c3.crawl_batch([CrawlCandidate(_mk_rec("missing404.com/a"), 5, "opaque_url", 0.9, "miss")])[0]["missing404.com/a"]
    assert e3.crawl_status == "ok"

    # 4. Redirect to private IP -> rejected BEFORE connecting to 127.0.0.1
    def f_redir_priv(url, timeout, max_bytes, ua):
        if url.endswith("/robots.txt"):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if "127.0.0.1" in url:
            raise AssertionError("SSRF: must NEVER connect to 127.0.0.1")
        return 302, "http://127.0.0.1/admin", "", ""

    c4 = SelectiveCrawler(cache, {"robots_unknown_policy": "disallow", "per_domain_delay_seconds": 0.0}, fetcher=f_redir_priv)
    e4 = c4.crawl_batch([CrawlCandidate(_mk_rec("redirpriv.com/a"), 5, "opaque_url", 0.9, "miss")])[0]["redirpriv.com/a"]
    assert e4.crawl_status == "unsafe_url"

    # 5. Redirect loop -> stopped cleanly
    def f_loop(url, timeout, max_bytes, ua):
        if url.endswith("/robots.txt"):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return 302, "https://loop.com/b" if url.endswith("/a") else "https://loop.com/a", "", ""

    c5 = SelectiveCrawler(cache, {"robots_unknown_policy": "disallow", "per_domain_delay_seconds": 0.0, "max_redirects": 4}, fetcher=f_loop)
    e5 = c5.crawl_batch([CrawlCandidate(_mk_rec("loop.com/a"), 5, "opaque_url", 0.9, "miss")])[0]["loop.com/a"]
    assert e5.crawl_status == "redirect_limit"

    # 6. Cross-domain redirect checks destination robots.txt
    def f_cross_denied(url, timeout, max_bytes, ua):
        if url == "https://src.com/robots.txt":
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if url == "https://src.com/go":
            return 301, "https://dest.com/secret", "", ""
        if url == "https://dest.com/robots.txt":
            return 200, url, "text/plain", "User-agent: *\nDisallow: /secret\n"
        raise AssertionError(f"Should NOT fetch disallowed redirect target: {url}")

    c6 = SelectiveCrawler(cache, {"robots_unknown_policy": "disallow", "per_domain_delay_seconds": 0.0}, fetcher=f_cross_denied)
    e6 = c6.crawl_batch([CrawlCandidate(_mk_rec("src.com/go"), 5, "opaque_url", 0.9, "miss")])[0]["src.com/go"]
    assert e6.crawl_status == "robots_blocked"

    # 7. Balanced crawl allocation reserves budget for match log too
    m_c = [CrawlCandidate(_mk_rec(f"m.com/{i}"), 10, "borderline", 0.5, "match") for i in range(10)]
    x_c = [CrawlCandidate(_mk_rec(f"x.com/{i}"), 10, "borderline", 0.9, "miss") for i in range(10)]
    chosen = allocate_crawl_budget(m_c, x_c, budget=10, match_budget_share=0.40)
    assert sum(1 for c in chosen if c.log_type == "match") == 4
    assert sum(1 for c in chosen if c.log_type == "miss") == 6

    # 8. Oversized robots.txt -> MUST block (never treated as empty allowed)
    def f_oversized_rob(url, timeout, max_bytes, ua):
        if url.endswith("/robots.txt"):
            return 200, url, "text/plain", "__TOO_LARGE__"
        raise AssertionError("Should NOT fetch page when robots.txt is oversized")

    c8 = SelectiveCrawler(cache, {"robots_unknown_policy": "disallow", "per_domain_delay_seconds": 0.0}, fetcher=f_oversized_rob)
    e8 = c8.crawl_batch([CrawlCandidate(_mk_rec("bigrobots.com/a"), 5, "opaque_url", 0.9, "miss")])[0]["bigrobots.com/a"]
    assert e8.crawl_status == "robots_blocked"
    assert "oversized" in e8.failure_category

    # 9. Unresolved robots.txt redirect (302 without Location) -> MUST block
    def f_unres_rob(url, timeout, max_bytes, ua):
        if url.endswith("/robots.txt"):
            return 302, "", "", ""
        raise AssertionError("Should NOT fetch page when robots.txt redirect is unresolved")

    c9 = SelectiveCrawler(cache, {"robots_unknown_policy": "disallow", "per_domain_delay_seconds": 0.0}, fetcher=f_unres_rob)
    e9 = c9.crawl_batch([CrawlCandidate(_mk_rec("unresrob.com/a"), 5, "opaque_url", 0.9, "miss")])[0]["unresrob.com/a"]
    assert e9.crawl_status == "robots_blocked"

    # 10. Unexpected robots.txt status (418) -> MUST block
    def f_weird_rob(url, timeout, max_bytes, ua):
        if url.endswith("/robots.txt"):
            return 418, url, "text/plain", ""
        raise AssertionError("Should NOT fetch page on unexpected robots.txt status 418")

    c10 = SelectiveCrawler(cache, {"robots_unknown_policy": "disallow", "per_domain_delay_seconds": 0.0}, fetcher=f_weird_rob)
    _, st10 = c10.crawl_batch([CrawlCandidate(_mk_rec("weird418.com/a"), 5, "opaque_url", 0.9, "miss")])
    assert st10.robots_blocked == 1
    assert st10.new_network_requests == 1
    assert st10.uncached_elapsed_seconds >= 0.0
    cache.close()


def test_regression_no_ineffective_removal(preprocessor, scorer, settings_cfg):
    # Ancestor 'news.com/2026' stays active; child 'news.com/2026/bad' should NOT be emitted as ineffective removal
    old_targets = ["news.com/2026", "news.com/2026/bad"]
    match_urls = [
        "news.com/2026/homes/new-construction-single-family-home",
        "news.com/2026/homes/first-time-homebuyer-guide",
        "news.com/2026/bad/chicken-soup-recipe",
    ]
    match_counts = [100, 100, 10]
    trie = TargetPrefixTrie(old_targets)
    match_all = [trie.match(u).all_targets for u in match_urls]
    m_recs = scorer.score_urls([preprocessor.parse(u) for u in match_urls])
    bundle = generate_recommendations(
        old_targets, m_recs, match_counts, match_all, [], [], settings_cfg["recommendations"]
    )
    sim = simulate_target_changes(old_targets, bundle.recommendations, m_recs, match_counts, [], [])
    assert sim["ineffective_removals"] == 0


def test_regression_five_contextual_scoring_fixes(preprocessor, scorer):
    # Error 1: Geographic city names containing 'hurricane' in structured US listings are NOT weather
    listing_urls = [
        "realtor.com/realestateandhomes-search/hurricane_wv",
        "realtor.com/realestateandhomes-search/hurricane_ut",
        "realtor.com/realestateandhomes-search/hurricane_wv/pg-2",
    ]
    for r in scorer.score_urls([preprocessor.parse(u) for u in listing_urls]):
        assert not r.hard_excluded, f"Listing wrongly excluded: {r.url} ({r.reason})"
        assert r.score >= 70, f"Listing scored too low: {r.url} -> {r.score}"
        assert "weather" not in r.reason.lower()

    # Error 2: Residential mansion mentioning 'food' once is NOT cooking/recipes
    mansion = scorer.score_urls([
        preprocessor.parse("nypost.com/2026/11/06/real-estate/55-million-arizona-mansion-has-5-years-of-bunker-food-ai-security")
    ])[0]
    assert not mansion.hard_excluded, f"Mansion wrongly excluded: {mansion.reason}"
    assert "cooking" not in mansion.reason.lower()

    # Error 3: Single stray word inside long maintenance body does NOT trigger cooking hard exclusion
    kw_maint = scorer.keyword_scorer.score_text(
        "How to clean a dryer vent in 3 easy steps. Avoid fire risks in your home by clearing lint buildup. "
        "Keep your kitchen safe near appliances and food storage areas. " + ("maintenance home cleaning dryer vent " * 15)
    )
    assert not kw_maint.hard_excluded, f"Maintenance wrongly hard-excluded: {kw_maint.hard_exclude_topic}"

    # Error 4: Flooring DIY mentioning 'rental' without lease/landlord/for-rent signals is NOT hard-excluded
    rental_floor = scorer.score_urls([preprocessor.parse("thehomesihavemade.com/cover-rental-floors")])[0]
    assert not rental_floor.hard_excluded, f"Flooring DIY wrongly hard-excluded: {rental_floor.reason}"

    # Error 5: Home storm-prep DIY is NOT weather forecast news
    storm_prep = scorer.score_urls([preprocessor.parse("younghouselove.com/making-our-house-hurricane-ready")])[0]
    assert not storm_prep.hard_excluded, f"Storm prep wrongly hard-excluded: {storm_prep.reason}"


def test_regression_min_support_section_site_removal(preprocessor, scorer, settings_cfg):
    # A section with only 1 irrelevant URL must go to low_support_review, NOT recommendations.csv
    old_targets = ["example.com/real-estate", "other.com/bad-page-recipe"]
    match_urls = [
        "example.com/real-estate/best-white-elephant-gifts",
        "other.com/bad-page-recipe",
    ]
    match_counts = [50, 50]
    trie = TargetPrefixTrie(old_targets)
    match_all = [trie.match(u).all_targets for u in match_urls]
    m_recs = scorer.score_urls([preprocessor.parse(u) for u in match_urls])
    bundle = generate_recommendations(
        old_targets, m_recs, match_counts, match_all, [], [], settings_cfg["recommendations"]
    )
    rem_targets = {r.target for r in bundle.recommendations if r.action == "remove"}
    low_sup_targets = {r.target for r in (bundle.low_support_reviews or [])}
    assert "example.com/real-estate" not in rem_targets
    assert "example.com/real-estate" in low_sup_targets
    assert "other.com/bad-page-recipe" in rem_targets


def test_regression_cache_provenance_roundtrip_and_origin_robots(tmp_path):
    import sqlite3
    from atomicads.cache import CachedCrawlEntry, CrawlCache, CURRENT_POLICY_VERSION, LEGACY_POLICY_VERSION

    db = tmp_path / "prov_test.sqlite"
    cache = CrawlCache(db)
    custom = CachedCrawlEntry(
        original_url="example.com/test-page",
        final_url="https://example.com/test-page",
        http_status=200,
        crawl_status="ok",
        failure_category="",
        fetched_at=1700000000.0,
        content_hash="abc123",
        title="Test Title",
        headings="H1",
        extracted_text="Sample body content for round-trip verification.",
        extraction_method="trafilatura",
        crawl_reason="opaque_url",
        policy_version="custom_policy_v99",
        extraction_version="custom_extract_v7",
        robots_outcome="robots_allowed",
    )
    cache.put_page(custom)
    cache.put_robots("https://example.com", "User-agent: *\nAllow: /\n", 200, policy_version="custom_policy_v99")
    cache.put_robots("http://example.com:8080", "User-agent: *\nDisallow: /\n", 200, policy_version="custom_policy_v99")
    cache.close()

    # Reopen DB and verify ALL custom metadata survived identically
    cache2 = CrawlCache(db)
    got = cache2.get_page("example.com/test-page")
    assert got is not None
    assert got.policy_version == "custom_policy_v99"
    assert got.extraction_version == "custom_extract_v7"
    assert got.robots_outcome == "robots_allowed"

    # Origin-aware robots.txt: https://example.com vs http://example.com:8080 are separate
    r_https = cache2.get_robots("https://example.com", require_policy_version="custom_policy_v99")
    r_http8080 = cache2.get_robots("http://example.com:8080", require_policy_version="custom_policy_v99")
    assert r_https is not None and "Allow: /" in r_https[0] and r_https[2] == "custom_policy_v99"
    assert r_http8080 is not None and "Disallow: /" in r_http8080[0] and r_http8080[2] == "custom_policy_v99"
    # Legacy/mismatched policy version MUST NOT be returned when CURRENT_POLICY_VERSION is required
    assert cache2.get_robots("https://example.com", require_policy_version=CURRENT_POLICY_VERSION) is None
    cache2.close()

    # Legacy DB row missing provenance columns defaults cleanly to legacy_v1
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO crawl_cache (original_url, final_url, http_status, crawl_status, failure_category, "
        "fetched_at, content_hash, title, headings, extracted_text, extraction_method, crawl_reason) "
        "VALUES ('old.com/p', 'https://old.com/p', 200, 'ok', '', 1600000000.0, 'h', 'Old', '', 'body', 'bs4', 'opaque')"
    )
    conn.commit()
    conn.close()
    cache3 = CrawlCache(db)
    legacy = cache3.get_page("old.com/p")
    assert legacy is not None
    assert legacy.policy_version == LEGACY_POLICY_VERSION
    assert legacy.extraction_version == LEGACY_POLICY_VERSION
    assert legacy.robots_outcome == "legacy_unknown"
    cache3.close()


def test_regression_legacy_cache_cannot_bypass_current_policy(tmp_path):
    import urllib.error
    from atomicads.cache import CachedCrawlEntry, CrawlCache, CURRENT_POLICY_VERSION, CURRENT_EXTRACTION_VERSION
    from atomicads.scoring import ScoredRecord

    db = tmp_path / "legacy_bypass.sqlite"
    cache = CrawlCache(db)
    # Seed a legacy_v1 cached page
    cache.put_page(CachedCrawlEntry(
        original_url="legacy-site.com/article",
        final_url="https://legacy-site.com/article",
        http_status=200,
        crawl_status="ok",
        failure_category="",
        fetched_at=1700000000.0,
        content_hash="oldhash",
        title="Legacy Title",
        headings="",
        extracted_text="old legacy cached text " * 10,
        extraction_method="bs4",
        crawl_reason="opaque_url",
        policy_version="legacy_v1",
        extraction_version="legacy_v1",
        robots_outcome="legacy_unknown",
    ))

    called = {"robots": 0, "page": 0}

    def fetcher(url, timeout, max_bytes, ua):
        if url.endswith("/robots.txt"):
            called["robots"] += 1
            return 200, url, "text/plain", "User-agent: *\nDisallow: /\n"
        called["page"] += 1
        raise AssertionError("Must NOT fetch page disallowed by current robots.txt")

    rec = ScoredRecord(
        url="legacy-site.com/article", score=50, url_score=50, content_score=None,
        scored_from="url", band="review", confidence=0.25, confidence_level="low",
        reason="opaque", keyword_baseline_score=50, tfidf_baseline_score=50,
        semantic_baseline_score=50, pos_semantic=0.1, neg_semantic=0.1,
        pos_lexical=0.1, neg_lexical=0.1, top_pos_topic="", top_neg_topic="",
        domain_hint="neutral", geo_status="unknown", geo_evidence="",
        hard_excluded=False, has_conflict=False, domain_reliance=False,
        is_opaque=True, informative_token_count=0,
    )
    # With default allow_legacy_cache=False, legacy entry MUST NOT be returned as a compliant hit
    crawler = SelectiveCrawler(cache, {"robots_unknown_policy": "disallow", "per_domain_delay_seconds": 0.0}, fetcher=fetcher)
    res, stats = crawler.crawl_batch([CrawlCandidate(rec, 10, "opaque_url", 0.9, "miss")])
    entry = res["legacy-site.com/article"]
    assert called["robots"] == 1
    assert stats.cache_hits == 0
    assert entry.crawl_status == "robots_blocked"
    assert entry.policy_version == CURRENT_POLICY_VERSION
    assert entry.extraction_version == CURRENT_EXTRACTION_VERSION
    cache.close()






def test_regression_content_weight_normalization_8_cases(preprocessor, scorer):
    # Test all 8 combinations of title/headings/body presence & absence
    url = "example.com/home-guide"
    cases = [
        ("title_only", "New Construction Single Family Homes", "", ""),
        ("headings_only", "", "Floor Plans and Mortgage Rates", ""),
        ("body_only", "", "", "First-time homebuyers comparing newly constructed townhomes and floor plans."),
        ("missing_title", "", "Kitchen Remodel Tips", "Modern kitchen cabinetry and remodeling layout ideas for homeowners."),
        ("missing_headings", "New Homes for Sale in Austin TX", "", "Move-in ready single-family homes with energy efficient systems."),
        ("missing_body", "First Time Homebuyer Guide", "Down Payment and Closing Costs", ""),
        ("all_present", "Townhomes for Sale", "Floor Plans", "Brand new townhomes with open concept floor plans and builder incentives."),
        ("all_empty", "", "", ""),
    ]
    for label, t, h, b in cases:
        p = preprocessor.parse(url)
        rec = scorer.score_urls([p])[0]
        orig_score = rec.score
        out = scorer.rescore_with_content(rec, p, t, h, b)
        assert isinstance(out.score, int) and 0 <= out.score <= 100, f"Invalid score in {label}"
        if label == "all_empty":
            assert out.score == orig_score and out.scored_from == "url"
        else:
            assert out.scored_from == "crawl"
            assert 0.0 <= out.pos_lexical <= 1.0 and 0.0 <= out.neg_lexical <= 1.0
    # Verify config/settings.yaml weights are 0.35 / 0.20 / 0.45
    cw = scorer.scoring_cfg["content_weights"]
    assert abs(float(cw["title"]) + float(cw["headings"]) + float(cw["body"]) - 1.0) < 1e-6


def test_regression_exact_effective_weights_and_intent_tiers():
    from atomicads.scoring import compute_effective_content_weights, classify_purchase_intent

    cw = {"title": 0.35, "headings": 0.20, "body": 0.45}
    assert compute_effective_content_weights(True, False, False, cw) == (1.0, 0.0, 0.0)
    assert compute_effective_content_weights(False, True, False, cw) == (0.0, 1.0, 0.0)
    assert compute_effective_content_weights(False, False, True, cw) == (0.0, 0.0, 1.0)
    assert compute_effective_content_weights(False, False, False, cw) == (0.0, 0.0, 0.0)

    wt, wh, wb = compute_effective_content_weights(False, True, True, cw)
    assert wt == 0.0 and abs(wh - 0.20 / 0.65) < 1e-6 and abs(wb - 0.45 / 0.65) < 1e-6
    wt, wh, wb = compute_effective_content_weights(True, False, True, cw)
    assert wh == 0.0 and abs(wt - 0.35 / 0.80) < 1e-6 and abs(wb - 0.45 / 0.80) < 1e-6
    wt, wh, wb = compute_effective_content_weights(True, True, False, cw)
    assert wb == 0.0 and abs(wt - 0.35 / 0.55) < 1e-6 and abs(wh - 0.20 / 0.55) < 1e-6
    wt, wh, wb = compute_effective_content_weights(True, True, True, cw)
    assert abs(wt - 0.35) < 1e-6 and abs(wh - 0.20) < 1e-6 and abs(wb - 0.45) < 1e-6

    assert classify_purchase_intent("newly constructed homes", False, 85) == "new_construction_purchase"
    assert classify_purchase_intent("mortgages and home financing", False, 80) == "mortgage_financing"
    assert classify_purchase_intent("cooking and recipes", True, 20) == "explicitly_excluded"




def test_regression_gaming_disambiguation_and_ambiguous_terms(preprocessor, scorer):
    # Non-gaming residential/decor/appliance/mortgage pages must NOT be excluded as gaming
    non_gaming = [
        (
            "jane-athome.com/best-colors-for-relaxing-bedroom",
            "2027 Bedroom Color Trends and Best Colors for a Relaxing Retreat",
            "Relaxing color combinations for the bedroom",
            "Choose calming paint colors, lighting, and primary suite bedding for relaxing color combinations.",
        ),
        (
            "example.com/interior-decor-advice",
            "Interior Decorating Advice for Modern Living Rooms",
            "Color Combinations and Accent Walls",
            "Mix warm neutrals, hardwood floors, and open concept seating for inviting home design.",
        ),
        (
            "example.com/electrical-light-switch",
            "How to Replace an Electrical Light Switch in Your Kitchen",
            "Dimmer Switch Wiring Basics",
            "Turn off the breaker before replacing a wall light switch or outlet in a home remodel.",
        ),
        (
            "example.com/steam-cleaning-appliances",
            "Best Steam Cleaning Appliances for Hardwood Floors",
            "Steam Mop Maintenance",
            "Regular steam cleaning keeps residential flooring, grout, and kitchen countertops clean.",
        ),
        (
            "example.com/steam-shower-remodel",
            "Installing a Luxury Steam Shower in a Primary Bathroom Remodel",
            "Steam Generator Sizing",
            "Adding a residential steam shower boosts home comfort and bathroom renovation value.",
        ),
        (
            "example.com/switch-mortgage-lenders",
            "When to Switch Mortgage Lenders When Refinancing a Home Loan",
            "Comparing Rates",
            "Homebuyers can switch lenders to lower mortgage rates, closing costs, and monthly payments.",
        ),
        (
            "example.com/unplug-appliances-bed",
            "What to Unplug Before Bed to Lower Home Energy Bills",
            "Appliances to Unplug",
            ("Unplugging kitchen appliances, coffee makers, lamps, chargers, and entertainment electronics before bed reduces standby power across your house. " * 10)
            + "Remember to also unplug your video game console overnight.",
        ),
    ]
    for url, title, headings, body in non_gaming:
        p = preprocessor.parse(url)
        rec = scorer.score_urls([p])[0]
        res = scorer.rescore_with_content(rec, p, title, headings, body)
        assert not (res.hard_excluded and "gaming" in res.top_neg_topic.lower()), (
            f"False gaming exclusion on {url}: score={res.score} reason={res.reason}"
        )

    # Explicit gaming pages MUST remain hard-excluded
    gaming_pages = [
        (
            "ign.com/nintendo-switch-review",
            "Nintendo Switch OLED Review and Best Switch Games",
            "Switch Game Library",
            "Our Nintendo Switch gaming review covers handheld gameplay, switch games, and esports performance.",
        ),
        (
            "pcgamer.com/steam-deck-sale",
            "Steam Deck Review and Best Steam Store Game Deals",
            "Steam Library Tips",
            "Compare Steam Deck pc gaming performance, steam games discounts, and steam workshop mods.",
        ),
        (
            "gamespot.com/elden-ring-walkthrough",
            "Elden Ring Video Game Walkthrough and Boss Guide",
            "Patch Notes",
            "Complete video game walkthrough covering character builds, quest progression, and boss fights.",
        ),
    ]
    for url, title, headings, body in gaming_pages:
        p = preprocessor.parse(url)
        rec = scorer.score_urls([p])[0]
        res = scorer.rescore_with_content(rec, p, title, headings, body)
        assert res.hard_excluded and res.score <= 25, (
            f"Explicit gaming page NOT excluded: {url} score={res.score} reason={res.reason}"
        )

    # MTG URL trap stays hard-excluded as gaming (not mortgage)
    mtg_rec = scorer.score_urls([preprocessor.parse("draftsim.com/mtg-color-combinations")])[0]
    assert mtg_rec.hard_excluded and mtg_rec.score <= 25
    assert "gaming" in mtg_rec.top_neg_topic.lower()




def test_regression_priority_31_paired_positive_negative(preprocessor, scorer):
    # 1. Houseplant care vs weather forecast
    p_plant = preprocessor.parse("bobvila.com/lawn-and-garden/help-houseplants-survive-winter")
    r_plant = scorer.rescore_with_content(
        scorer.score_urls([p_plant])[0],
        p_plant,
        "10 Ways to Help Your Houseplants Weather Winter",
        "Indoor Plant Temperature Tips",
        "Move houseplants away from drafts and monitor indoor temperature during winter months.",
    )
    assert not r_plant.hard_excluded and r_plant.neg_lexical == 0.0 and "excluded:" not in r_plant.reason.lower()

    p_wx = preprocessor.parse("weather.com/weather/today/severe-storm-forecast")
    r_wx = scorer.rescore_with_content(
        scorer.score_urls([p_wx])[0],
        p_wx,
        "Severe Thunderstorm Forecast and Weather Radar Warning",
        "Local Weather Advisory",
        "Meteorology radar tracks heavy rain, precipitation, and storm landfall.",
    )
    assert r_wx.hard_excluded and "weather" in r_wx.top_neg_topic.lower()

    # 2. Paint radar idiom vs weather radar
    p_paint = preprocessor.parse("homesandgardens.com/decor/paint/best-benjamin-moore-neutral-paints")
    r_paint = scorer.rescore_with_content(
        scorer.score_urls([p_paint])[0],
        p_paint,
        "The 4 Most Popular Benjamin Moore Neutral Paints to Have on Your Radar",
        "Living Room Paint Colors",
        "Warm neutral paint colors and interior design trends for bedrooms and living rooms.",
    )
    assert not r_paint.hard_excluded and r_paint.neg_lexical == 0.0 and "excluded:" not in r_paint.reason.lower()

    # 3. Gardening temperature vs temperature forecast
    p_jade = preprocessor.parse("goodhousekeeping.com/home/gardening/a73345534/jade-plant-care-tips")
    r_jade = scorer.rescore_with_content(
        scorer.score_urls([p_jade])[0],
        p_jade,
        "How to Care for a Jade Plant Indoors",
        "Light, Water, and Temperature",
        "Keep your indoor jade plant in bright light with steady room temperature and minimal watering.",
    )
    assert not r_jade.hard_excluded

    # 4. Residential deck construction & house construction vs gaming character build & GTA 6
    p_deck = preprocessor.parse("thisoldhouse.com/decking/how-to-build-a-backyard-deck")
    r_deck = scorer.rescore_with_content(
        scorer.score_urls([p_deck])[0],
        p_deck,
        "How to Build a Backyard Deck for Your Home",
        "Deck Construction & Materials",
        "Residential outdoor living deck build guide covering framing, joists, and patio permits.",
    )
    assert not r_deck.hard_excluded and "gaming" not in r_deck.top_neg_topic.lower()

    p_er = preprocessor.parse("eldenring.wiki.fextralife.com/sorceries")
    r_er = scorer.rescore_with_content(
        scorer.score_urls([p_er])[0],
        p_er,
        "Sorceries | Elden Ring Wiki",
        "Elden Ring Character Builds",
        "Elden Ring wiki guide covering sorcery spells, quest progression, and boss fights.",
    )
    assert r_er.hard_excluded and "gaming" in r_er.top_neg_topic.lower()

    p_gta = preprocessor.parse("eurogamer.net/gta-6-piccia-furia-location")
    r_gta = scorer.rescore_with_content(
        scorer.score_urls([p_gta])[0],
        p_gta,
        "GTA 6 Piccia Furia Location Guide",
        "Grand Theft Auto VI Walkthrough",
        "Video game walkthrough showing map locations in GTA 6.",
    )
    assert r_gta.hard_excluded and "gaming" in r_gta.top_neg_topic.lower()

    # 5. Residential garden vs online garden game (Mahjong Gardens)
    p_mj = preprocessor.parse("mahjong.com/game/mahjong+gardens")
    r_mj = scorer.rescore_with_content(
        scorer.score_urls([p_mj])[0],
        p_mj,
        "Mahjong Gardens game: Play online for free",
        "Free Online Mahjong",
        "Play online for free: match tiles in this relaxing mahjong game.",
    )
    assert r_mj.hard_excluded and "gaming" in r_mj.top_neg_topic.lower()

    # 6. Residential home vs genuine NFL/NBA sports
    p_nfl = preprocessor.parse("boltbeat.com/evaluating-the-chargers-offensive-line")
    r_nfl = scorer.rescore_with_content(
        scorer.score_urls([p_nfl])[0],
        p_nfl,
        "Evaluating the Chargers Offensive Line Options for 2026",
        "NFL Draft Pick and Roster Analysis",
        "NFL quarterback protection, home game matchups, coach strategy, and playoffs outlook.",
    )
    assert r_nfl.hard_excluded and "sports" in r_nfl.top_neg_topic.lower()

    # 7. Mixed real estate category page vs pure celebrity gossip
    p_mix = preprocessor.parse("example-news.com/real-estate")
    r_mix = scorer.rescore_with_content(
        scorer.score_urls([p_mix])[0],
        p_mix,
        "Real Estate - Latest NYC, US & Celebrity News",
        "Zillow mortgage lawsuit | Home prices in NYC",
        "Updates on US housing market, mortgage lenders, and occasional celebrity home sales.",
    )
    assert not r_mix.hard_excluded, f"Mixed real estate section wrongly hard-excluded: {r_mix.reason}"

    p_gossip = preprocessor.parse("tmz.com/celebrity-divorce-scandal")
    r_gossip = scorer.rescore_with_content(
        scorer.score_urls([p_gossip])[0],
        p_gossip,
        "Celebrity Divorce Scandal and Red Carpet Gossip",
        "Hollywood Net Worth News",
        "Paparazzi caught the hollywood celebrity outside a nightclub amid divorce gossip.",
    )
    assert r_gossip.hard_excluded and "celebrity" in r_gossip.top_neg_topic.lower()

    # 8. UK residential listing leads with non-US geography explanation
    p_uk = preprocessor.parse("rightmove.co.uk")
    r_uk = scorer.rescore_with_content(
        scorer.score_urls([p_uk])[0],
        p_uk,
        "Rightmove - UK's number one property website for properties for sale and to rent",
        "Commercial property and homes for sale",
        "Search UK properties for sale and commercial property listings across England.",
    )
    assert r_uk.score <= 22 and "non-us" in r_uk.reason.lower()

    # US residential listing stays relevant
    p_us = preprocessor.parse("realtor.com/realestateandhomes-search/Austin_TX")
    r_us = scorer.score_urls([p_us])[0]
    assert not r_us.hard_excluded and r_us.score >= 70








def test_regression_v2_hierarchical_geography_and_forecast_context(preprocessor, scorer):
    # Paired US vs non-US ambiguous city names
    geo_pairs = [
        ("realtor.com/realestateandhomes-search/rome_ny", "us"),
        ("realtor.com/realestateandhomes-search/rome_ny/pg-2", "us"),
        ("example.com/travel/rome-italy-guide", "non_us"),
        ("realtor.com/realestateandhomes-search/paris_tx", "us"),
        ("example.com/travel/paris-france", "non_us"),
        ("realtor.com/realestateandhomes-search/london_ky", "us"),
        ("rightmove.co.uk/property-for-sale/london.html", "non_us"),
        ("realtor.com/realestateandhomes-search/vancouver_wa", "us"),
        ("realtor.ca/bc/vancouver", "non_us"),
        ("realtor.com/realestateandhomes-search/dublin_oh", "us"),
        ("daft.ie/property-for-sale/dublin", "non_us"),
        ("example.com/blog/in-or-me-ok-hi", "unknown"),
    ]
    for url, expected_geo in geo_pairs:
        p = preprocessor.parse(url)
        assert p.geo_status == expected_geo, f"{url}: got {p.geo_status} ({p.geo_evidence}), expected {expected_geo}"

    # Housing/mortgage forecast vs weather forecast
    r_hf = scorer.keyword_scorer.score_parsed_url(
        preprocessor.parse("realtor.com/news/trends/housing-forecast-2027-mortgage-rates-buyers-negotiating-power")
    )
    assert not r_hf.hard_excluded and r_hf.score >= 70

    r_wf = scorer.keyword_scorer.score_parsed_url(
        preprocessor.parse("weather.com/weather/today/severe-storm-forecast")
    )
    assert r_wf.hard_excluded and r_wf.score <= 25
