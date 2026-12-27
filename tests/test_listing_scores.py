"""US listing URLs are ranked by the filters they carry."""
import pytest

from test_place_names import score  # noqa: F401  (shared fixture)

BASE = "realtor.com/realestateandhomes-search/austin_tx"


@pytest.mark.parametrize("suffix,expected", [
    ("/shw-nc", 92), ("/type-single-family-home", 82), ("", 76), ("/pg-2", 76),
    ("/type-condo", 66), ("/price-na-50000", 60), ("/type-land", 55),
])
def test_listing_filters(score, suffix, expected):  # noqa: F811
    assert score(BASE + suffix).score == expected
