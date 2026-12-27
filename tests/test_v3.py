from pathlib import Path
import sys
from types import SimpleNamespace
import asyncio
import tempfile

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from atomicads.v3 import V3Preprocessor, CampaignEvidenceLayer, RecoveryCache, RetryingCrawler
from atomicads.crawler import CrawlCandidate
from atomicads.cache import CachedCrawlEntry

@pytest.fixture(scope="module")
def parser():
    return V3Preprocessor(yaml.safe_load((ROOT/"config/campaign.yaml").read_text()))

@pytest.fixture(scope="module")
def policy():
    return CampaignEvidenceLayer()

@pytest.mark.parametrize("slug,state", [
    ("10-main-st_paris_tx_75460_m12345-12345","TX"),
    ("5-italy-rd_dublin_oh_43017_m12345-12345","OH"),
    ("20-elm-st_london_KY_40741_m12345-12345","KY"),
    ("8-elm-st_rome_ny_13440_m12345-12345","NY"),
])
def test_structured_geo(parser,slug,state):
    p = parser.parse("realtor.com/realestateandhomes-detail/"+slug)
    assert p.geo_status=="us" and state in p.geo_evidence

def test_geographic_conflict_and_nonlisting(parser):
    assert parser.parse("realtor.com/realestateandhomes-detail/10-main-st_paris-france_tx_75460_m12345-12345").geo_status=="unknown"
    assert parser.parse("example.ca/realestateandhomes-detail/10-main-st_paris_tx_75460_m12345-12345").geo_status=="non_us"
    assert "realtor_detail" not in parser.parse("example.com/realestateandhomes-detail/10-main-st_rome_ny_13440").flags
    assert parser.parse("realtor.com/realestateandhomes-detail/10-main-st_rome_zz_13440").geo_status!="us"

@pytest.mark.parametrize("url,rule",[
    ("example.com/obituaries","obituaries"),
    ("example.org/weather/california/hourbyhour","weather"),
    ("sports.example.com/f1/news/race-results/12345","sports"),
    ("example.com/sports/skateboarding-guide","sports"),
    ("example.org/music/villancicos/987654","music"),
    ("example.com/chocolate-brownies","recipes"),
    ("example.org/mla/cite-a-book/new","academic_tools"),
    ("example.net/news/post-quantum-encryption-algorithm","technology"),
    ("example.net/news/president-delivers-election-speech","political_news"),
    ("example.net/ancient-history-trivia","history_trivia"),
])
def test_offtopic(parser,policy,url,rule):
    e=policy.detect(parser.parse(url))
    assert e and e.rule==rule and e.direction=="cap" and e.bound<40

@pytest.mark.parametrize("url",[
    "example.com/news/president-announces-housing-policy",
    "example.com/mortgage-rate-forecast-2028",
    "example.com/home-design/decorating-f1-themed-bedroom",
    "example.com/kitchen-design/chocolate-brownies-inspired-countertops",
    "example.com/blog/ancient-house-restoration",
    "example.com/new-summary-page/99281413273",
    "example.com/blog/how-to-wash-pillows",
    "example.com/guide/to/christmas-tree-decorating",
    "realtor.com/realestateandhomes-search/albany_ny/rentals",
])
def test_protection_and_ambiguity(parser,policy,url):
    e=policy.detect(parser.parse(url))
    assert e is None

def record(score=55,scored_from="url",hard_excluded=False):
    return SimpleNamespace(score=score, band="review", hard_excluded=hard_excluded,
                           scored_from=scored_from, reason="original reason",
                           top_pos_topic="",top_neg_topic="",confidence=.45)

def test_historical_geo_recovery_and_hard_exclusion(parser,policy):
    p=parser.parse("realtor.com/realestateandhomes-detail/7-main-st_rome_ny_13440_m12345-12345")
    r=record(31)
    assert policy.apply(r,p) is None
    assert policy.apply(r,p,corrected_false_foreign=True) and r.score==74 and r.band=="relevant"
    assert r.confidence==.45
    r=record(22,hard_excluded=True)
    assert not policy.apply(r,p,corrected_false_foreign=True) and r.score==22

def test_editorial_and_conflicting_content(parser,policy):
    p=parser.parse("example.org/beautiful-old-cottage-on-two-acres-in-vermont-320000")
    r=record()
    assert policy.apply(r,p) and r.score==74
    r=record(25,"crawl")
    assert policy.apply(r,p) is None
    r=record(85,"crawl")
    assert not policy.apply(r,parser.parse("example.com/obituaries")) and r.score==85

def test_title_overrides_ambiguous_slug(parser,policy):
    p=parser.parse("example.com/article/123456789")
    r=record(53,"crawl")
    assert policy.apply(r,p,"Chocolate cheesecake") and r.score==30
    r=record(53,"crawl")
    assert policy.apply(r,p,"President announces affordable housing policy") is None

@pytest.mark.parametrize("status,expected_attempts",[(502,2),(403,1),(429,1)])
def test_retries_respect_access_status(tmp_path,status,expected_attempts):
    cache=RecoveryCache(tmp_path/"cache.sqlite")
    calls=[]
    def fetcher(url,*a):
        if url.endswith("/robots.txt"):
            return 200,url,"text/plain","User-agent: *\nAllow: /"
        calls.append(url)
        if len(calls)==1:
            return status,url,"text/html",""
        return 200,url,"text/html","<html><head><title>Homes for sale</title></head><body><article><p>"+("Residential listings and home buying guidance. "*25)+"</p></article></body></html>"
    try:
        crawler=RetryingCrawler(cache,{"per_domain_delay_seconds":0,"max_retries":1,"retry_delay_seconds":0},
                                fetcher=fetcher)
        result,stats=crawler.crawl_batch([CrawlCandidate(SimpleNamespace(url="example.com/path"),1,"opaque",.9,"miss")])
        assert len(calls)==expected_attempts
        assert stats.new_network_requests==1+expected_attempts
        assert stats.attempted==1
        if expected_attempts==2:
            assert result["example.com/path"].crawl_status=="ok"
        else:
            assert result["example.com/path"].crawl_status=="http_error"
    finally:
        cache.close()

def test_no_retry_robots_denial(tmp_path):
    cache=RecoveryCache(tmp_path/"cache.sqlite")
    calls=[]
    def fetcher(url,*args):
        calls.append(url)
        return 200,url,"text/plain","User-agent: *\nDisallow: /"
    try:
        crawler=RetryingCrawler(cache,{"max_retries":2,"per_domain_delay_seconds":0},fetcher=fetcher)
        res,stats=crawler.crawl_batch([CrawlCandidate(SimpleNamespace(url="example.com/path"),1,"opaque",.9,"miss")])
        assert len(calls)==1 and res["example.com/path"].crawl_status=="robots_blocked"
    finally:
        cache.close()
