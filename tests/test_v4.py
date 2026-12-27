from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from atomicads.v3 import V3Preprocessor
from atomicads.v4 import V4ReviewRefinement

@pytest.fixture(scope="module")
def parser():
    return V3Preprocessor(yaml.safe_load((ROOT/"config/campaign.yaml").read_text()))

@pytest.fixture(scope="module")
def refinement():
    return V4ReviewRefinement()

def record(score=55,band="review",source="url"):
    return SimpleNamespace(score=score,band=band,scored_from=source,reason="base reason",
                           top_neg_topic="",top_pos_topic="",confidence=.45,hard_excluded=False)

@pytest.mark.parametrize("url,rule",[
    ("weather.com/us/illinois/city/chicago/tenday","weather_forecast"),
    ("meteored.mx/tiempo-en_puebla-mexico","weather_forecast"),
    ("golfweek.usatoday.com/2026/07/05/tournament-results","sports_coverage"),
    ("bloxd.io/play/sandbox-adventure","browser_games"),
    ("example.org/how-to-play-online-game-with-friends","browser_games"),
    ("muydelish.com/green-salsa","recipe_publisher"),
    ("example.net/enchiladas-with-chicken","cooking"),
    ("historyfacts.com/world-history/article/ancient-coins","history_education"),
    ("example.com/news/science/articles/new-element-found","science_news"),
    ("example.com/news/article/de-extinction-research/ab8-12345","science_news"),
    ("example.com/online-gift-card-phishing-scam","consumer_scams"),
    ("justjared.com/2025/10/10/actor-photo-gallery","celebrity_entertainment"),
    ("example.com/blog/toddler-tantrums-at-daycare","parenting_lifestyle"),
])
def test_generalized_rules(parser,refinement,url,rule):
    rec=record()
    result=refinement.apply(rec,parser.parse(url))
    assert result and result.rule==rule
    assert rec.score==30 and rec.band=="irrelevant" and rec.confidence==.45

@pytest.mark.parametrize("url",[
    "weather.com/news/protect-your-home-from-flood-damage",
    "example.com/real-estate-scam-mortgage-fraud-email",
    "example.com/news/science/research-new-building-materials",
    "example.com/kitchen-design/enchiladas-inspired-kitchen-colors",
    "example.com/golf-course-community/available-homes",
    "golfweek.usatoday.com/news/golf-course-property",
    "historyfacts.com/us-history/article/historic-district-architecture",
    "example.com/parenting-tips-for-homeowners",
    "example.com/home-styling/celebrity-home-tour",
    "homesandgardens.com/interior-design/paint/how-to-refinish-wood",
    "example.com/home/design-inspiration/christmas-tree-ribbon-ideas",
    "example.com/news/science/affordable-solar-panels",
    "example.com/education/golfweek.usatoday.com",
    "golfweek.usatoday.com.example.org",
    "example.com/news/science/ambiguous-update",
    "weather.com/news/article/general-update",
    "example.com/blog/golf-course-design-landscaping",
])
def test_housing_and_uncertain_topic_protection(parser,refinement,url):
    rec=record()
    assert refinement.apply(rec,parser.parse(url)) is None
    assert rec.score==55 and rec.band=="review"

@pytest.mark.parametrize("score,band",[(80,"relevant"),(20,"irrelevant"),(70,"relevant"),(39,"irrelevant")])
def test_preserve_definite_decisions(parser,refinement,score,band):
    rec=record(score,band)
    assert refinement.apply(rec,parser.parse("weather.com/us/ohio/city/akron/tenday")) is None
    assert rec.score==score and rec.band==band

def test_content_title_shields_housing(parser,refinement):
    rec=record(source="crawl")
    assert refinement.apply(rec,parser.parse("example.com/news/science/element-discovery"),
                            "New construction materials improve housing energy efficiency") is None
    assert rec.score==55

def test_actual_title_can_provide_evidence(parser,refinement):
    rec=record(source="crawl")
    assert refinement.apply(rec,parser.parse("example.com/article/123456789"),
                            "How to cook enchiladas at a party")
    assert rec.score==30 and "title/URL" in rec.reason

def test_opaque_mixed_publisher_held_for_review(parser,refinement):
    for url in ["dailymotion.com/video/x9abcde","huffpost.com/entry/live-updates_n_5b0d40f6e4b0944088255480/liveblog_5b11a698e4b022c33b48f79c"]:
        rec=record(source="crawl_failed")
        assert refinement.apply(rec,parser.parse(url)) is None
        assert rec.score==55 and rec.band=="review"
        assert "Insufficient topical URL evidence" in rec.reason and "Previous crawl failed" in rec.reason

def test_crawl_historical_reason_preserved_when_opaque(parser,refinement):
    rec=record(source="crawl")
    assert refinement.apply(rec,parser.parse("dailymotion.com/video/x9abcde")) is None
    assert rec.reason=="base reason"

def test_realty_relevance_is_protected(parser,refinement):
    rec=record(78,"relevant")
    assert refinement.apply(rec,parser.parse("realtor.com/realestateandhomes-detail/10-main-st_rome_ny_13440_m12345-12345")) is None
    assert rec.score==78
