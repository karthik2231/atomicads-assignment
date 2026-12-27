"""Place and street names in US listing URLs must not trigger exclusions."""
from pathlib import Path

import pytest
import yaml

from atomicads.v3 import V3Preprocessor
from atomicads.v4 import V4HybridScorer

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def score():
    campaign = yaml.safe_load((ROOT / "config/campaign.yaml").read_text(encoding="utf-8"))
    settings = yaml.safe_load((ROOT / "config/settings.yaml").read_text(encoding="utf-8"))
    parser, scorer = V3Preprocessor(campaign), V4HybridScorer(campaign, settings)
    return lambda url: scorer.score_urls([parser.parse(url)])[0]


@pytest.mark.parametrize("place", ["new-mexico", "hollywood_fl", "white-house_tn",
                                   "barefoot-resort_north-myrtle-beach_sc"])
def test_us_place_names_are_not_excluded(score, place):
    result = score(f"realtor.com/realestateandhomes-search/{place}")
    assert not result.hard_excluded and result.score >= 70


@pytest.mark.parametrize("url", [
    "realtor.com/news/celebrity-real-estate/celebrity-divorce-gossip",
    "example.com/politics/white-house-election",
    "example.com/travel/best-resort-vacations",
    "example.com/real-estate/mexico-city-homes",
])
def test_real_exclusions_still_apply(score, url):
    assert score(url).score < 70
