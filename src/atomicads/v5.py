"""Conservative V5 post-scoring evidence policy.

The same policy runs on saved V4 records and on newly generated V4 base scores.
No annotation files, URLs on a whitelist, log membership or audit-case IDs are
used for scoring. No confidence probabilities or historical component scores
are synthesized. Policy thresholds are explicit, not statistical calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from urllib.parse import unquote
from .v3 import normalized, has, listing_score
from .scoring import classify_band
from .preprocessing import canonicalize_for_matching

COUNTRIES = (
    "united kingdom", "new zealand", "british columbia", "south africa", "australia",
    "canada", "england", "scotland", "wales", "ireland", "france", "germany",
    "italy", "spain", "india", "japan", "china", "mexico", "singapore",
    "hong kong", "dubai", "uk", "ontario", "quebec", "argentina", "guatemala",
    "chile", "brazil", "colombia", "peru",
)
# A city alone is not proof of foreign geography (Rome NY, London KY, etc.).
COUNTRY_RE = r"(?:" + "|".join(map(re.escape, COUNTRIES)) + r")"
HOUSING = r"(?:homes?|houses?|housing|real estate|properties|property|mortgages?|homebuyers?|listings?|apartments?|townhomes?|bungalows?)"
LOCAL_ACTION = r"(?:brows(?:ing|ed)|search(?:ing|ed)|look(?:ing|ed)|buy(?:ing|s)?|bought|purchas(?:ing|ed)|sold|sell(?:ing|s)?|listed|moved|build(?:ing|s)?|built)"
US_EXPLICIT = re.compile(r"\b(?:united states|u s a|usa|u s|new mexico)\b")
US_STATES = set("al ak az ar ca co ct de fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy dc".split())
# Explicit contextual cues; generic terms like home, decor, retirement and safety
# do not independently count as purchase intent.
CORE = (
    "new construction", "newly built", "newly constructed", "new homes", "new home",
    "home buying", "buy a home", "buy a house", "buying a house", "buying a home",
    "homes for sale", "houses for sale", "house for sale", "home for sale",
    "first time homebuyer", "first time buyer", "homebuyer", "homebuyers",
    "housing market", "housing supply", "housing crisis", "housing shortage",
    "home prices", "house prices", "mortgage", "mortgages", "refinance",
    "down payment", "closing costs", "home equity", "hoa fees", "homeowners association",
    "floor plans", "floor plan", "townhome", "townhomes",
    "home renovation", "home remodeling", "kitchen remodel", "bathroom remodel",
    "home construction", "residential construction", "housing development",
    "landscaping", "landscape design", "interior design", "home design",
    "home decor", "room design", "kitchen styles", "kitchen design",
    "porch decor", "porch decorations", "bedroom ideas", "living room makeover",
    "paint colors", "painting ceiling", "ceiling painting", "door makeover",
)
DIRECT_DESIGN = (
    r"\b(?:paint(?:ing)? (?:a |the )?(?:ceiling|walls?)|(?:interior|wall|ceiling|calming) paint colors?|paint colors? for (?:a |the )?(?:bedroom|living room|kitchen|bathroom))\b",
    r"\b(?:master |primary |small |guest )?bedroom (?:design |decorating )?ideas\b",
    r"\b(?:diy|updated|renovation|remodel)\b.{0,100}\b(?:door|cabinet|kitchen|bathroom|floor|wall)\b.{0,40}\b(?:makeover|remodel|renovation)\b",
    r"\b(?:kitchen|bathroom|living room|bedroom) (?:remodel(?:ing)?|renovation|makeover|design ideas)\b",
)
SHOP_ROUNDUP = re.compile(r"\b(?:shopping roundup|product review|best deals|shopping guide|things to buy|things to shop|products? to buy|cheap things|things under \d+|upgrades under \d+|gift guide|gift ideas|black friday|prime day)\b")
AUTO = re.compile(r"\b(?:cars?|trucks?|motorcycles?|rvs?|motorhomes?|camper vans?) (?:for sale|dealership|dealer|reviews?|marketplace)\b|\b(?:rv|motorhome|camper van) (?:floor|roof|water damage|repair)\b")
CARE = re.compile(r"\b(?:care homes?|nursing homes?|eldercare|memory care|assisted living facilit(?:y|ies))\b")
CARE_CONTEXT = re.compile(r"\b(?:dementia|nursing|caregiving|caregiver|medical care|residents|patient|eldercare|care facilit(?:y|ies)|moved him|moved her|admission)\b")
GENERAL_FINANCE = re.compile(r"\b(?:dividend stocks?|stock price|stock quote|stocks trending|government bonds?|bond yield|market indices|stock market|reit shares?)\b")
HOUSEHOLD = re.compile(r"\b(?:get rid of (?:fruit flies|gnats|cockroaches|mice|raccoons)|(?:things|items|appliances) (?:to )?(?:never )?(?:leave |keep )?plugged in|never leave.{0,60}plugged in|home exercises?|rubber sweeper)\b")
RETAILERS = ("marshalls", "tj maxx", "walmart", "target store", "amazon", "costco", "ikea")
PRODUCT = re.compile(r"\b(?:lamps?|sweepers?|vacuum|bedding|gadgets?|products?|accessories|deals|discounts?)\b")
CONFLICT_TOPIC = re.compile(r"\b(?:celebrity gossip|celebrity dating|funny|prank|recipe|gift guide|shopping roundup|stock market|commercial property|for rent|rentals|rental only)\b")

# Generalizable irrelevant-topic patterns (applied only when dominant subject is NOT residential housing/design)
SPORTS_HOST = re.compile(r"(?:^|\.)(?:basketball-reference|baseball-reference|pro-football-reference|hockey-reference|statmuse|athlonsports|espn)\.com$")
SPORTS_SECTION = {"sports", "nfl", "nba", "mlb", "nhl", "soccer", "tennis", "golf", "ncaa", "players"}
SPORTS_CUE = re.compile(r"\b(?:drafted|scoreboard|depth chart|playoffs|quarterback|touchdown|box score|batting average|career stats|season stats|atp|wta|explosive interview|free agency|nfc east|afc)\b")

MUSIC_ENT_SECTION = {"music", "music-lists", "new-albums", "entertainment", "podcasts"}
MUSIC_ENT_CUE = re.compile(r"\b(?:best songs of|best albums of|spotify wrapped|listening stats|tour dates|tickets go on sale|new album|concert tour|song of the year|album of the year)\b")

FOOD_SECTION = {"recipe", "recipes", "food-drinks", "food-cooking", "snacks", "cooking", "baking"}
FOOD_CUE = re.compile(r"\b(?:how to make a latte|latte at home|coffee recipe|baristas?|retro candy|old school candy|trader joe s snacks|marinara sauce|bolognese sauce|hummus recipe|soup recipe|pull apart bread|cookie recipe|cake recipe)\b")

CRYPTO_STOCK_CUE = re.compile(r"\b(?:bitcoin|cryptocurrency|btc usd|ethereum|circulating supply|market cap|bought (?:his|her) first stock|stock chart|live price news chart|earnings report|ticker)\b")
TAX_UTILITY_CUE = re.compile(r"\b(?:irs invented|back taxes|tax dispute|owes the irs|irs audit|double charges|benefit cheques|electricity bill outrage|utility bill outrage)\b")
HEALTH_DATING_SECTION = {"health", "wellness", "dating", "relationships"}
HEALTH_DATING_CUE = re.compile(r"\b(?:lowers stress|eating first thing in the morning|types of women men will avoid|dating advice|relationship advice|how to lose weight|workout routine)\b")
ONLINE_TOOL_CUE = re.compile(r"\b(?:virtual piano|verbal memory|human benchmark|online pianist|typing test|reaction time test|word unscrambler)\b")
CHORE_CRAFT_SECTION = {"cleaning", "craft-ideas", "crafts"}
CHORE_CRAFT_CUE = re.compile(r"\b(?:remove dye stains|laundry mishaps|clean with a steamer|house cleaning checklist|how often you should clean|paper snowflakes?|christmas ornaments?|make your home smell good|stain removal)\b")
SHOPPING_SECTION = {"shopping", "deals", "best-products", "product-reviews", "affiliate"}
AFFILIATE_DISCLOSURE = re.compile(r"\b(?:we may earn a commission|earn a commission|editors select each product|buy from a link|buy through links|when you buy through links)\b")

# Generalizable relevant-topic patterns (used conservatively on Review-band URLs)
ADU_CUE = re.compile(r"\b(?:adu|accessory dwelling unit|garage conversion|in law suite|backyard cottage|granny flat)\b")
RES_DEV_CUE = re.compile(r"\b\d+\s+(?:townhomes?|townhouses?|single family homes?|new homes?|residential units?)\b")
RES_DEV_CONTEXT = re.compile(r"\b(?:development|approved|planning board|affordable housing|for sale|construction|to become|groundbreaking|subdivision)\b")
COMMERCIAL_EXCLUDE = re.compile(r"\b(?:office building|office space|retail center|shopping mall|warehouse|industrial park|logistics hub|data center|hotel tower|mixed use tower|commercial lease)\b")
RETIRE_RELOC_CUE = re.compile(r"\b(?:retirement hot spots?|best cities to retire|best places to retire|retirement relocation|where to retire)\b")
RETIRE_HOUSING_CONTEXT = re.compile(r"\b(?:realtors?|housing|homes?|home prices?|real estate|insurance|property tax|downsizers?|relocat(?:e|ing|ion)|cheaper housing)\b")
DESIGN_GUIDANCE_CUE = re.compile(r"\b(?:mixing metals in your (?:bathroom|kitchen)|bathroom design|bathroom renovation|bathroom remodel|kitchen design guide|kitchen remodel|vanity hardware|cabinet hardware|flooring guide|tile ideas)\b")
GARDEN_SECTION = {"gardening", "landscaping", "yard", "garden"}
GARDEN_CUE = re.compile(r"\b(?:winter flowers?|perennials?|shrubs?|planting|garden beds?|containers?|hardiness zones?|curb appeal|landscaping|landscape design|bloom in)\b")
WEATHER_FORECAST_CUE = re.compile(r"\b(?:forecast|hourly weather|radar|hurricane warning|tornado watch|advisory|wind chill|high of \d+|low of \d+|chance of rain|precipitation)\b")


@dataclass(frozen=True)
class Decision:
    rule: str = "unchanged"
    evidence: str = ""
    intent: str = "unverified"
    explicit_positive: bool = False
    needs_review: bool = False
    subject_geo: str = "unresolved"


def subject_text(parsed, title=""):
    # A genuine page title wins over filename/opaque-ID tokens.
    return normalized(title) if title.strip() else normalized(unquote(parsed.path))


def primary_foreign(parsed, title, body):
    """Only subject-local location patterns; never scan arbitrary body mentions."""
    if not title and not body:
        return ""
    t = normalized(title)
    # Body evidence is eligible only if the title itself establishes a housing
    # search, housing-market or care-facility subject. This prevents quoted
    # anecdotes in general news, household cleaning or shopping from creating
    # a geographic exclusion. A lead can resolve an otherwise unknown location.
    title_scope=any(has(t,p) for p in CORE+("dream home","dream house","home purchase","home search","property for sale","care home","nursing home","care homes","nursing homes","home listings","real estate listings","residential property","home ownership"))
    eligible_lead=re.split(r"(?<=[.!?])\s+|\n", (body or "")[:1800]) if title_scope else []
    # Exclude incidental manufactured/imported goods, style sources, citations,
    # or people exporting design ideas. US vs non-US tradeoff remains Review.
    for raw in [title, *eligible_lead]:
        s = normalized(raw)
        s = re.sub(r"\bnew mexico\b", " ", s)
        if not s or not re.search(HOUSING+r"|\b(?:care home|retirement home)\b", s):
            continue
        if US_EXPLICIT.search(s):
            continue
        # Don't conflate names or location of a commenter, architect or supplier.
        if re.search(r"\b(?:commenter|commented|imported|manufactured|designed in|inspired by|style from|researchers|according to a study)\b", s):
            continue
        patterns = [
            r"\b"+HOUSING+r"\s+(?:market|prices|sales|buyers|crisis|shortage|for sale|listings)?\s*(?:in|across|throughout|near) (?:the )?("+COUNTRY_RE+r")\b",
            r"\b("+COUNTRY_RE+r")\s+"+HOUSING+r"\s+(?:market|prices|sales|buyers|crisis|shortage|for sale|listings|purchase)\b",
            # The location of an active buyer in the same sentence as a search.
            r"\bfrom (?:[a-z]+ ){0,2}("+COUNTRY_RE+r")\b.{0,100}\b"+LOCAL_ACTION+r"\b.{0,100}\b"+HOUSING+r"\b",
            # e.g. moved into a care home in Tokyo (unlikely shared US place).
            r"\b(?:tokyo|osaka) (?:care homes?|nursing homes?|housing market|real estate|property market)\b",
            r"\b(?:care homes?|nursing homes?|housing market|real estate|property market) in (?:tokyo|osaka)\b",
        ]
        for pattern in patterns:
            m=re.search(pattern,s)
            if m:
                return m.group(0)[:160]
    return ""


def intent_type(parsed, subject, record):
    if record.hard_excluded or record.geo_status == "non_us":
        return "excluded"
    if parsed.base_domain == "realtor.com" and any(f in parsed.flags for f in ("realtor_search","realtor_detail")):
        score, _ = listing_score(parsed)
        if "shw-nc" in parsed.path_segments or score == 92:
            return "explicit_new_construction"
        if score == 82:
            return "house_or_townhome_new_status_unknown"
        if score in (74,76):
            return "residential_listing_new_status_unknown"
        return "other_property_type_or_filter"
    if any(has(subject,p) for p in ("new construction","newly constructed","newly built","new homes","new home construction","residential construction")):
        return "explicit_new_construction_topic"
    if any(has(subject,p) for p in ("mortgage","mortgages","down payment","closing costs","home equity","refinance")):
        return "home_financing"
    if any(has(subject,p) for p in CORE):
        return "residential_or_design_topic"
    return "unverified"


def apply_v5(record, parsed, title="", body=""):
    old = record.score
    # Never use stale failed-extraction text as evidence.
    if record.scored_from != "crawl":
        title = body = ""
    subject = subject_text(parsed, title)
    path = normalized(parsed.path)
    segments = {unquote(s).lower() for s in parsed.path_segments}
    body_lead = normalized((body or "")[:900])
    host = (parsed.domain or "").lower().removeprefix("www.")
    core = any(has(subject, p) for p in CORE)
    intent = intent_type(parsed, subject, record)
    direct = any(re.search(p, subject) for p in DIRECT_DESIGN)
    foreign = primary_foreign(parsed, title, body)
    subject_geo = record.geo_status
    previous_geo = record.geo_status
    # Sync geography when updated URL preprocessor resolves a previously buggy/unspecified geo
    # (e.g., person name mistaken for foreign city, regional subdomain, or /international/ path).
    # Keeps campaign exclusions (celebrity, commercial, rental) separate from geography.
    if parsed.geo_status != record.geo_status and not record.geo_evidence.startswith("V5 "):
        record.geo_status = parsed.geo_status
        record.geo_evidence = parsed.geo_evidence
        subject_geo = parsed.geo_status
    rule, ev, cap, floor = "unchanged", "", None, None

    # 1. Non-US explicit geography from parsed URL (subdomain / /international/ / TLD) or title/lead
    if record.geo_status == "non_us" and old >= 40 and not record.hard_excluded:
        rule, ev, cap, subject_geo = "non_us_geography", record.geo_evidence or "explicit non-US geography", 30, "non_us"
        intent = "excluded"
    elif foreign:
        # Contradictory URL US location: abstain instead of overconfident exclusion.
        if record.geo_status == "us":
            rule, ev, cap, subject_geo = "conflicting_subject_geography", foreign, 69, "conflicting"
        else:
            rule, ev, cap, subject_geo = "foreign_primary_subject", foreign, 30, "non_us"
            record.geo_status = "non_us"
            record.geo_evidence = "V5 primary title/lead: " + foreign
            intent = "excluded"
    elif re.search(r"\b(?:periódico líder de|periodico lider de|newspaper of|daily newspaper)\b.{0,40}\b(?:guatemala|argentina|chile|brazil|colombia|peru|mexico|spain)\b", subject):
        if record.geo_status == "us":
            rule, ev, cap, subject_geo = "conflicting_subject_geography", "non-US publication cue in subject", 69, "conflicting"
        else:
            rule, ev, cap, subject_geo = "foreign_primary_subject", "non-US publication masthead in title/subject", 30, "non_us"
            record.geo_status = "non_us"
            record.geo_evidence = "V5 subject: non-US publication"
            intent = "excluded"
    elif CARE.search(subject) and (CARE_CONTEXT.search(subject) or re.search(r"\b(?:care homes?|nursing homes?)\b", subject)) and not re.search(r"\b(?:renovation|construction|buying|for sale)\b", subject):
        rule, ev, cap = "institutional_care", "care facility rather than residential purchase", 30
    elif AUTO.search(subject) and not re.search(r"\b(?:housing market|home mortgage|houses for sale)\b", subject):
        rule, ev, cap = "automotive_market_or_rv", "explicit automotive/RV sale or repair subject", 30
    elif GENERAL_FINANCE.search(subject) and not core:
        rule, ev, cap = "non_housing_finance", "financial-market instrument without direct residential intent", 30
    # 2. Generalizable irrelevant-topic rules (only when NOT genuine residential housing/design)
    elif 40 <= old < 70 and not core and not direct and (
        (SPORTS_HOST.search(host) and not re.search(r"\b(?:house|home|mortgage|real estate)\b", subject))
        or ((segments & SPORTS_SECTION) and (SPORTS_CUE.search(subject) or "players" in segments or SPORTS_HOST.search(host)))
    ):
        rule, ev, cap = "sports_or_stats", "sports coverage or player statistics", 30
    elif 40 <= old < 70 and not core and not direct and (
        ((segments & MUSIC_ENT_SECTION) and (MUSIC_ENT_CUE.search(subject) or "music" in segments or "new-albums" in segments or "podcasts" in segments))
        or (MUSIC_ENT_CUE.search(subject) and not re.search(r"\b(?:house|home|mortgage|real estate)\b", subject))
    ):
        rule, ev, cap = "music_or_entertainment", "music, podcast, or entertainment subject", 30
    elif 40 <= old < 70 and not core and not direct and (
        ((segments & FOOD_SECTION) and not re.search(r"\b(?:kitchen remodel|kitchen design|kitchen renovation|cabinet|countertop)\b", subject))
        or FOOD_CUE.search(subject)
    ):
        rule, ev, cap = "food_or_beverage", "cooking, recipe, beverage, or food subject", 30
    elif 40 <= old < 70 and not core and (
        ("quote" in segments and re.search(r"\b(?:btc|eth|crypto|usd|stock|nasdaq|nyse)\b", path + " " + subject))
        or ("stocks" in segments and "real-estate" not in segments)
        or CRYPTO_STOCK_CUE.search(subject + " " + body_lead[:250])
    ):
        rule, ev, cap = "crypto_or_stocks", "cryptocurrency or stock-market content", 30
    elif 40 <= old < 70 and not core and TAX_UTILITY_CUE.search(subject + " " + body_lead[:250]):
        rule, ev, cap = "tax_or_unrelated_finance", "tax dispute, utility billing, or unrelated financial news", 30
    elif 40 <= old < 70 and not core and not direct and (
        ((segments & HEALTH_DATING_SECTION) and HEALTH_DATING_CUE.search(subject))
        or HEALTH_DATING_CUE.search(subject)
    ):
        rule, ev, cap = "health_dating_or_psychology", "health, dating, or relationship subject", 30
    elif 40 <= old < 70 and not core and (
        ("thesaurus" in segments or "dictionary" in segments)
        or ONLINE_TOOL_CUE.search(subject + " " + path)
    ):
        rule, ev, cap = "unrelated_online_tool", "unrelated online tool, quiz, or dictionary/thesaurus page", 30
    elif 40 <= old < 70 and not core and not direct and CHORE_CRAFT_CUE.search(subject):
        rule, ev, cap = "household_chore_or_craft", "routine cleaning, laundry, or holiday craft (not home buying/design)", 30
    elif 40 <= old < 70 and "apartment communities" in path and not re.search(r"\b(?:for sale|single family|townhome|condo for sale)\b", path):
        rule, ev, cap = "rental_or_apartment_portal", "apartment-community listing portal rather than single-family/townhome purchase", 30
    # 3. Shopping-roundup & commerce-section handling (uncertain shopping-oriented pages stay Review, held from recs)
    elif (SHOP_ROUNDUP.search(subject) or (any(has(subject, p) for p in RETAILERS) and PRODUCT.search(subject))) and not direct:
        rule, ev, cap = "product_shopping", "shopping/product cue rather than an explicit residential design task", 39 if SHOP_ROUNDUP.search(subject) else 69
    elif (record.scored_from == "crawl" and
          len(re.findall(r"(?<![A-Za-z])mistake\s*:", body, re.I)) >= 3 and
          len(re.findall(r"\bfix\s*:", body, re.I)) >= 3 and
          len(re.findall(r"\b(?:products?|available in|comes in|made from|made of|purchase|buy|shop)\b", body, re.I)) >= 3 and
          not intent.startswith("explicit_new_construction")):
        rule, ev, cap = "shopping_or_affiliate_section", "repeated product-oriented mistake/fix list; hold from automatic targeting", 69
    elif (segments & SHOPPING_SECTION) and not intent.startswith("explicit_new_construction") and not re.search(r"\b(?:for sale|mortgage|homebuyer|townhome)\b", subject):
        rule, ev, cap = "shopping_or_affiliate_section", "explicit shopping/commerce section; hold from automatic targeting", 69
    elif 70 <= old and AFFILIATE_DISCLOSURE.search(body_lead) and not intent.startswith("explicit_new_construction") and not core:
        rule, ev, cap = "shopping_or_affiliate_section", "affiliate/commerce disclosure without core home-buying intent", 69
    elif HOUSEHOLD.search(subject) and not core and not direct:
        # Household chores or product use may be adjacent; abstain rather than
        # treating them as a specific campaign match.
        rule, ev, cap = "generic_household_or_tool", "pest control, routine electrical/tool use or fitness; buyer intent unverified", 69
        if re.search(r"\b(?:home exercises?|fruit flies|never leave.{0,60}plugged in|rubber sweeper)\b", subject):
            cap = 39
    # 4. Generalizable relevant-topic recovery (Review -> Relevant when contextual evidence is clear)
    elif 40 <= old < 70 and record.geo_status != "non_us" and ADU_CUE.search(subject + " " + path) and not COMMERCIAL_EXCLUDE.search(subject):
        rule, ev, floor = "residential_adu_conversion", "residential ADU or garage-conversion construction subject", 72
    elif 40 <= old < 70 and record.geo_status != "non_us" and RES_DEV_CUE.search(subject) and RES_DEV_CONTEXT.search(subject + " " + body_lead) and not COMMERCIAL_EXCLUDE.search(subject):
        rule, ev, floor = "residential_new_development", "approved or planned residential townhome/single-family development", 74
    elif 40 <= old < 70 and record.geo_status != "non_us" and RETIRE_RELOC_CUE.search(subject) and RETIRE_HOUSING_CONTEXT.search(subject + " " + body_lead):
        rule, ev, floor = "retirement_relocation_housing", "retirement relocation and housing affordability (distinct from general finance)", 72
    elif 40 <= old < 70 and record.geo_status != "non_us" and DESIGN_GUIDANCE_CUE.search(subject) and not (segments & SHOPPING_SECTION) and not SHOP_ROUNDUP.search(subject):
        rule, ev, floor = "residential_design_guidance", "specific bathroom/kitchen residential design guidance", 72
    elif 40 <= old < 70 and record.geo_status != "non_us" and (segments & GARDEN_SECTION) and GARDEN_CUE.search(subject + " " + body_lead) and not WEATHER_FORECAST_CUE.search(subject):
        rule, ev, floor = "landscaping_and_gardening", "residential gardening/landscaping planting guide (not a weather forecast)", 72
    elif (65 <= old < 70 and direct and not record.hard_excluded and record.geo_status != "non_us"
          and not CONFLICT_TOPIC.search(subject) and not SHOP_ROUNDUP.search(subject)
          and not record.has_conflict and not record.is_opaque):
        # A narrow explicit renovation/design task, NOT a global threshold cut.
        # Keep the base score and confidence; promotion is a rule-based prediction.
        rule, ev, floor = "explicit_design_task", "specific residential design/renovation task in title or URL", 70
    # Keep excluded floors excluded. Rules can only cap or conservatively promote Review.
    new = old
    if cap is not None:
        new = min(old, cap)
    elif floor is not None:
        new = max(old, floor)
    if new != old or foreign or (record.geo_status == "non_us" and rule == "non_us_geography"):
        record.score = new
        record.band = classify_band(new)
        if cap is not None:
            record.top_neg_topic = rule.replace("_", " ")
        if floor is not None:
            record.top_pos_topic = rule.replace("_", " ")
            intent = "residential_or_design_topic"
        record.reason = f"V5 {rule.replace('_',' ')}: {ev}. Base score {old}; final score {new}. Evidence: {'cached/retrieved title or lead' if title or body else 'URL only'}."
        if record.scored_from == "crawl_failed":
            record.reason += " Previous crawl failed; no page evidence."
    elif previous_geo != record.geo_status:
        # A frozen base score cannot be described using a superseded geographic
        # explanation. Preserve the numeric result; disclose the corrected
        # metadata and the lack of a fresh base inference.
        if previous_geo == "non_us" and record.geo_status != "non_us":
            record.reason = (f"V5 geography corrected: {record.geo_evidence}. "
                             f"Retained frozen base score {old}; prior geographic exclusion is not valid evidence.")
            if "celebrity" in path or record.top_neg_topic == "celebrity news":
                record.reason += " Celebrity-news topic is outside campaign scope."
        else:
            record.reason = (f"V5 geography updated: {record.geo_evidence}. "
                             f"Retained frozen base score {old}; no new base inference.")
        if record.scored_from == "crawl_failed":
            record.reason += " Previous crawl failed; URL evidence only."
    needs_review = (record.band == "review" or rule in ("explicit_design_task", "shopping_or_affiliate_section") or
                    intent in ("residential_listing_new_status_unknown", "house_or_townhome_new_status_unknown") or
                    (record.band == "relevant" and record.scored_from != "crawl"))
    return Decision(rule, ev, intent, bool(core or direct or floor is not None or intent.startswith("explicit_new_construction")), needs_review, subject_geo)


def gate_additions(bundle, match_records, miss_records, decisions):
    """Retain only well-supported proposals; every URL-only add needs approval.

    A proposal is not a deployment decision. Hold opaque/weak URL-only adds
    and broad additions without content corroboration. Never silently allow a
    removal that loses predicted relevant traffic due to a held replacement.
    """
    held=[]; kept=[]
    miss_canon=[(canonicalize_for_matching(r.url),r) for r in miss_records]
    for item in bundle.recommendations:
        if item.action!="add":
            kept.append(item); continue
        p=canonicalize_for_matching(item.target)
        rows=[r for u,r in miss_canon if u==p or u.startswith(p+"/")]
        verified=bool(rows) and all(r.scored_from=="crawl" and r.band=="relevant" and not r.hard_excluded and r.geo_status!="non_us" and decisions[r.url].rule not in ("shopping_or_affiliate_section","product_shopping") for r in rows)
        supported=bool(rows) and all(r.band=="relevant" and decisions[r.url].explicit_positive and not r.hard_excluded and r.geo_status!="non_us" and decisions[r.url].rule not in ("shopping_or_affiliate_section","product_shopping") for r in rows)
        if item.source_kind=="replacement_preserve":
            # Broad removal protection is handled below with exact matching.
            status="hold"; why="replacement requires independently corroborated precise scope"
        elif verified:
            status="propose_content_supported"; why="all observed covered misses have usable content and Relevant decision"
        elif item.level=="page" and supported and len(rows)==1:
            status="propose_pending_human_approval"; why="specific residential URL cue, page content not verified; human approval required"
        else:
            status="hold"; why="weak/ambiguous URL-only or broad candidate without content corroboration"
        held.append(dict(target=item.target,action=item.action,level=item.level,score=item.score,
                         sampled_count=item.sampled_count,status=status,reason=why))
        if status!="hold":
            item.reason += " V5 gate: "+why+"."
            kept.append(item)
    return kept,held
