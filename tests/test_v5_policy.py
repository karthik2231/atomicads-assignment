"""Independent synthetic regression cases; run with stdlib unittest."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from atomicads.v3 import V3Preprocessor
from atomicads.v5 import apply_v5,gate_additions
from atomicads.scoring import classify_band
from atomicads.recommendations import RecommendationItem

class V5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pp=V3Preprocessor(yaml.safe_load((ROOT/"config/campaign.yaml").read_text()))
    def cases(self,url,score=67,source="url",title="",body="",**kwargs):
        p=self.pp.parse(url)
        r=SimpleNamespace(url=url,score=score,band=classify_band(score),scored_from=source,
            reason="base",geo_status=p.geo_status,geo_evidence=p.geo_evidence,confidence=.66,
            hard_excluded=False,has_conflict=False,is_opaque=False,top_neg_topic="",top_pos_topic="")
        for k,v in kwargs.items():setattr(r,k,v)
        old_conf=r.confidence
        d=apply_v5(r,p,title,body)
        self.assertEqual(r.confidence,old_conf)
        self.assertEqual(r.band,classify_band(r.score))
        return r,d
    def test_foreign_housing_title(self):
        r,d=self.cases("news.example.com/article/84721",74,"crawl","Housing prices in Australia", "Australian buyers face high costs.")
        self.assertEqual((r.band,r.geo_status,d.rule),("irrelevant","non_us","foreign_primary_subject"))
    def test_subject_foreign_buyer(self):
        r,d=self.cases("news.example.com/article/buyer",68,"crawl","How a buyer found her dream home","An aspiring buyer from Sydney, Australia, was browsing home listings when she found a house.")
        self.assertEqual(r.band,"irrelevant")
    def test_incidental_origin(self):
        r,d=self.cases("example.com/houses/mississippi",78,"crawl","A Mississippi home for sale","A commenter from England liked the house. The listing is located in the United States.")
        self.assertEqual(r.band,"relevant")
        self.assertEqual(r.geo_status,"us")
    def test_incidental_country_in_generic_article(self):
        r,d=self.cases("example.com/cleaning/vinegar",48,"crawl","Cleaning with vinegar","Some properties in the UK have hard water.")
        self.assertEqual((r.score,r.geo_status),(48,"unknown"))
    def test_country_home_navigation(self):
        r,d=self.cases("example.com/auhome",48,"crawl","Australia Home | Daily News","General entertainment and politics headlines")
        self.assertEqual(r.score,48)
    def test_new_mexico(self):
        r,d=self.cases("example.com/homes/usa",78,"crawl","Homes for sale in New Mexico","New Mexico housing listings")
        self.assertEqual(r.band,"relevant")
    def test_conflicting_geo(self):
        r,d=self.cases("example.com/homes/usa",80,"crawl","Houses in Canada","Canadian listings for buyers.")
        self.assertEqual((r.band,d.subject_geo),("review","conflicting"))
    def test_failed_crawl_no_stale_content(self):
        r,d=self.cases("example.com/housing-market",67,"crawl_failed","Houses in France","")
        self.assertEqual(r.score,67)
    def test_cars(self):
        r,d=self.cases("example.com/cars-for-sale",75)
        self.assertEqual((r.band,d.rule),("irrelevant","automotive_market_or_rv"))
    def test_garage(self):
        r,d=self.cases("example.com/new-homes-with-a-two-car-garage",82)
        self.assertEqual(r.band,"relevant")
    def test_care(self):
        r,d=self.cases("example.com/news/story",68,"crawl","When dementia worsened she moved into a nursing home","")
        self.assertEqual(r.band,"irrelevant")
    def test_retirement_purchase(self):
        r,d=self.cases("example.com/buy-a-home-in-a-retirement-community",76)
        self.assertEqual(r.band,"relevant")
    def test_general_finance(self):
        r,d=self.cases("example.com/dividend-stock-yield/market",68)
        self.assertEqual(r.band,"irrelevant")
    def test_mortgage_bond(self):
        r,d=self.cases("example.com/how-government-bond-yield-affects-mortgage-rates",72)
        self.assertEqual(r.band,"relevant")
    def test_roundup(self):
        r,d=self.cases("example.com/shopping/cheap-things-to-buy-for-your-home",77)
        self.assertEqual(r.band,"irrelevant")
    def test_design_not_shopping(self):
        r,d=self.cases("example.com/primary-bedroom-ideas",67)
        self.assertEqual((r.band,d.rule),("relevant","explicit_design_task"))
    def test_do_not_raise_hard_exclusion(self):
        r,d=self.cases("example.com/primary-bedroom-ideas",67,hard_excluded=True)
        self.assertEqual(r.band,"review")
    def test_do_not_raise_conflicted(self):
        r,d=self.cases("example.com/primary-bedroom-ideas",67,has_conflict=True)
        self.assertEqual(r.band,"review")
    def test_repeated_product_list_requires_review(self):
        body = ("1Mistake: messy room Fix: a product made from wood. "
                "2Mistake: bare walls Fix: a product available in three colors. "
                "3Mistake: old furniture Fix: a product that comes in two sizes.")
        # Numeric prefixes can be directly concatenated to the heading in extracted HTML.
        body = body.replace("1Mistake", "1 Mistake").replace("2Mistake", "2 Mistake").replace("3Mistake", "3 Mistake")
        r,d=self.cases("example.com/life/home-mistakes",77,"crawl","Common home mistakes",body)
        self.assertEqual((r.band,d.rule),("review","shopping_or_affiliate_section"))
    def test_ambiguous_interior(self):
        r,d=self.cases("example.com/shopping/primary-bedroom-ideas-gift-guide",67)
        self.assertNotEqual(r.band,"relevant")
    def test_product_line(self):
        r,d=self.cases("example.com/amazon-lamps-for-a-cozy-home",72)
        self.assertEqual(r.band,"review")
    def test_pest_or_renovation(self):
        r,d=self.cases("example.com/how-to-get-rid-of-fruit-flies",75)
        self.assertEqual(r.band,"irrelevant")
        r,d=self.cases("example.com/home-renovation-after-termite-damage",75)
        self.assertEqual(r.band,"relevant")
    def test_realtor_tiers(self):
        r,d=self.cases("realtor.com/realestateandhomes-search/Rome_NY",76)
        self.assertEqual((r.geo_status,d.intent,r.score),("us","residential_listing_new_status_unknown",76))
        r,d=self.cases("realtor.com/realestateandhomes-search/Rome_NY/shw-nc",92)
        self.assertEqual((d.intent,r.score),("explicit_new_construction",92))
    def test_gate_url_approval(self):
        u="example.com/primary-bedroom-ideas";r,d=self.cases(u,72)
        item=RecommendationItem(u,"add","page",72,1,10,"base","missed_discovery")
        kept,g=gate_additions(SimpleNamespace(recommendations=[item]),[],[r],{u:d})
        self.assertEqual(g[0]["status"],"propose_pending_human_approval");self.assertEqual(len(kept),1)
    def test_gate_opaque_and_broad_hold(self):
        u="example.com/123456789";r,d=self.cases(u,75)
        item=RecommendationItem(u,"add","page",75,1,10,"base","missed_discovery")
        kept,g=gate_additions(SimpleNamespace(recommendations=[item]),[],[r],{u:d})
        self.assertEqual(g[0]["status"],"hold");self.assertEqual(len(kept),0)
    def test_gate_verified(self):
        u="example.com/housing-market";r,d=self.cases(u,75,"crawl","Housing market trends in the United States","")
        item=RecommendationItem(u,"add","page",75,1,10,"base","missed_discovery")
        kept,g=gate_additions(SimpleNamespace(recommendations=[item]),[],[r],{u:d})
        self.assertEqual(g[0]["status"],"propose_content_supported");self.assertEqual(len(kept),1)

    # --- Extended regression tests for systematic V5 improvements (synthetic & generalizable) ---
    def test_geo_person_name_not_foreign(self):
        p = self.pp.parse("example.com/news/paris-hilton-turning-los-angeles-home-into-boutique-hotel")
        self.assertEqual(p.geo_status, "us")
        self.assertNotIn("paris", p.geo_evidence.lower())

    def test_geo_us_homonym_cities(self):
        for url in (
            "example.com/real-estate/paris-texas-new-homes",
            "example.com/real-estate/rome-new-york-houses-for-sale",
            "example.com/real-estate/london-kentucky-townhomes",
            "example.com/real-estate/new-mexico-united-states-builders",
        ):
            with self.subTest(url=url):
                self.assertEqual(self.pp.parse(url).geo_status, "us")

    def test_geo_non_us_subdomain_tld_and_international(self):
        self.assertEqual(self.pp.parse("hk.news.example.com/property/auction").geo_status, "non_us")
        self.assertEqual(self.pp.parse("autos.example.cl/vehiculos").geo_status, "non_us")
        self.assertEqual(self.pp.parse("portal.example.com/international/listings").geo_status, "non_us")

    def test_geo_contradictory_us_and_foreign_country(self):
        p = self.pp.parse("example.com/news/texas-vs-canada-housing-prices")
        self.assertEqual(p.geo_status, "unknown")
        self.assertIn("contradictory", p.geo_evidence.lower())

    def test_irrelevant_sports_stats_and_music(self):
        r, _ = self.cases("sports.example.com/nfl/players/sample-player-stats", 45)
        self.assertEqual(r.band, "irrelevant")
        r2, _ = self.cases("music.example.com/music/music-lists/best-albums-of-2026", 46, "crawl", "The 50 Best Albums of 2026", "Music critics rank the best albums of the year.")
        self.assertEqual(r2.band, "irrelevant")

    def test_irrelevant_food_crypto_tax_health_tools_chores(self):
        cases = [
            ("kitchens.example.com/kitchens/how-to-make-a-latte-at-home", 50, "crawl", "How to make a latte at home with baristas", "Espresso machines and milk frothers."),
            ("finance.example.com/quote/btc-usd", 54, "crawl", "Bitcoin BTC (BTC-USD) Live Price Chart", "Circulating supply and market cap."),
            ("finance.example.com/economy/worker-tax-dispute", 45, "crawl", "Worker says IRS wants back taxes", "A dispute over a mistaken W-2."),
            ("wellness.example.com/health/reasons-why-eating-first-thing-in-the-morning-lowers-stress", 47, "url", "", ""),
            ("tools.example.com/tests/verbal-memory", 43, "url", "", ""),
            ("home.example.com/home/cleaning/how-to-remove-dye-stains", 56, "crawl", "How to Remove Dye Stains", "Laundry tips for accidental dye transfer."),
        ]
        for url, score, src, title, body in cases:
            with self.subTest(url=url):
                r, _ = self.cases(url, score, src, title, body)
                self.assertEqual(r.band, "irrelevant")

    def test_irrelevant_apartment_portal(self):
        r, _ = self.cases("portal.example.com/homes/apartment-communities", 53, "url")
        self.assertEqual(r.band, "irrelevant")

    def test_relevant_adu_conversion(self):
        r, _ = self.cases("builder.example.com/portland-garage-conversion-adu-project", 54, "crawl_failed")
        self.assertEqual(r.band, "relevant")

    def test_relevant_townhome_development_not_commercial(self):
        r, _ = self.cases("news.example.com/farm-redevelopment-plan", 68, "crawl", "30 Acres to Become 282 Townhomes", "Planning board approved a 282-townhouse development with homes for sale.")
        self.assertEqual(r.band, "relevant")
        r_comm, _ = self.cases("news.example.com/office-plan", 58, "crawl", "New Office Building and Warehouse Approved", "A commercial lease logistics hub.")
        self.assertNotEqual(r_comm.band, "relevant")

    def test_relevant_retirement_relocation_vs_general_finance(self):
        r, _ = self.cases("finance.example.com/news/retirement-hot-spots", 60, "crawl", "Realtors Predict 9 Cities Will Become Retirement Hot Spots", "Affordability, housing prices, taxes, and relocating downsizers.")
        self.assertEqual(r.band, "relevant")
        r_fin, _ = self.cases("finance.example.com/dividend-stocks", 55, "crawl", "Best Dividend Stocks for Retirement", "Stock market dividend yield analysis.")
        self.assertEqual(r_fin.band, "irrelevant")

    def test_relevant_bathroom_design_guidance(self):
        r, _ = self.cases("design.example.com/mixing-metals-home", 64, "crawl", "Mixing Metals in Your Bathroom: What Actually Works", "Practical fixture and vanity hardware design tips.")
        self.assertEqual(r.band, "relevant")

    def test_relevant_gardening_not_weather_forecast(self):
        r, _ = self.cases("life.example.com/home-lifestyle/gardening/winter-flowers", 51, "crawl", "20 Best Winter Flowers That Bloom in Cold and Snow", "Planting beds, containers, and USDA hardiness zones.")
        self.assertEqual(r.band, "relevant")
        r_wx, _ = self.cases("weather.example.com/gardening/hourly-forecast", 51, "crawl", "Hourly Weather Forecast and Wind Chill Advisory", "High of 40 and chance of rain.")
        self.assertNotEqual(r_wx.band, "relevant")

    def test_shopping_section_held_as_review_and_gated(self):
        r, dec = self.cases("site.example.com/shopping/interior-design-mistakes", 77, "crawl", "Interior Designers Share Common Mistakes", "With these fixes you can update your space.")
        self.assertEqual(r.band, "review")
        self.assertEqual(dec.rule, "shopping_or_affiliate_section")
        item = RecommendationItem(r.url, "add", "page", 77, 1, 5, "test", "page_add")
        kept, gate = gate_additions(SimpleNamespace(recommendations=[item]), [], [r], {r.url: dec})
        self.assertEqual(kept, [])
        self.assertEqual(gate[0]["status"], "hold")


if __name__=="__main__":unittest.main(verbosity=2)
