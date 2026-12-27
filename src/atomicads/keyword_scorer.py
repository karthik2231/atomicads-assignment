"""Baseline A: Configurable exact-token and multiword phrase keyword scorer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from .preprocessing import ParsedURL

_WORD_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def _tokenize_phrase(text: str) -> Tuple[str, ...]:
    return tuple(t for t in _WORD_SPLIT_RE.split(text.lower()) if t)


@dataclass
class KeywordScoreResult:
    """Detailed result from keyword-based scoring."""

    score: float  # 0..100
    pos_evidence: float  # 0..1
    neg_evidence: float  # 0..1
    signed_lexical: float  # -1..1
    pos_topics: List[Tuple[str, float, List[str]]] = field(default_factory=list)
    neg_topics: List[Tuple[str, float, List[str]]] = field(default_factory=list)
    hard_excluded: bool = False
    hard_exclude_topic: str = ""
    domain_hint: str = "neutral"  # "positive" | "negative" | "neutral"
    geo_status: str = "unknown"
    geo_evidence: str = ""


def _match_phrases_in_tokens(
    tokens: List[str],
    phrase_index: List[Tuple[Tuple[str, ...], str]],
) -> List[str]:
    """Match exact unigram or contiguous multiword phrases against token sequence."""
    if not tokens:
        return []
    token_set: Set[str] = set(tokens)
    matched: List[str] = []
    n = len(tokens)
    for phrase_toks, original_phrase in phrase_index:
        plen = len(phrase_toks)
        if plen == 1:
            if phrase_toks[0] in token_set:
                matched.append(original_phrase)
        elif plen <= n:
            first = phrase_toks[0]
            for i in range(n - plen + 1):
                if tokens[i] == first and tuple(tokens[i : i + plen]) == phrase_toks:
                    matched.append(original_phrase)
                    break
    return matched


class KeywordScorer:
    """Transparent exact-token / phrase-boundary keyword scorer (Baseline A)."""

    def __init__(self, campaign_config: Dict[str, object]) -> None:
        self.positive_topics: Dict[str, Dict[str, object]] = {}
        self.negative_topics: Dict[str, Dict[str, object]] = {}

        for name, cfg in (campaign_config.get("positive_topics") or {}).items():
            phrases = [
                (_tokenize_phrase(p), str(p))
                for p in (cfg.get("phrases") or [])
                if _tokenize_phrase(p)
            ]
            self.positive_topics[name] = {
                "label": str(cfg.get("label", name)),
                "weight": float(cfg.get("weight", 1.0)),
                "phrases": phrases,
            }

        for name, cfg in (campaign_config.get("negative_topics") or {}).items():
            phrases = [
                (_tokenize_phrase(p), str(p))
                for p in (cfg.get("phrases") or [])
                if _tokenize_phrase(p)
            ]
            self.negative_topics[name] = {
                "label": str(cfg.get("label", name)),
                "weight": float(cfg.get("weight", 1.0)),
                "hard_exclude": bool(cfg.get("hard_exclude", False)),
                "phrases": phrases,
            }

        hints = campaign_config.get("domain_hints") or {}
        self.positive_domains: Set[str] = {str(d).lower() for d in (hints.get("positive_domains") or [])}
        self.negative_domains: Set[str] = {str(d).lower() for d in (hints.get("negative_domains") or [])}

    def domain_hint(self, domain: str, base_domain: str) -> str:
        d = domain.lower()
        bd = base_domain.lower()
        if d in self.negative_domains or bd in self.negative_domains:
            return "negative"
        if d in self.positive_domains or bd in self.positive_domains:
            return "positive"
        return "neutral"

    def score_parsed_url(self, parsed: ParsedURL) -> KeywordScoreResult:
        """Score a parsed URL using section, slug, and conservative domain tokens."""
        # Exact sequence matching on raw cleaned tokens (hyphen/slash split)
        url_tokens = [t for t in _WORD_SPLIT_RE.split(f"{parsed.section_text} {parsed.slug_text}".lower()) if t]
        # Also include original unsplit hyphenated realtor tokens like realestateandhomes-search
        if parsed.path:
            raw_segs = [s.lower() for s in parsed.path_segments]
            # Append hyphenated tokens only when they are informative
            for seg in raw_segs:
                if "realestateandhomes" in seg or seg in {"homedetails", "for-sale", "for-rent", "real-estate"}:
                    url_tokens.append(seg)

        return self._score_tokens(
            tokens=url_tokens,
            domain_hint=self.domain_hint(parsed.domain, parsed.base_domain),
            geo_status=parsed.geo_status,
            geo_evidence=parsed.geo_evidence,
            is_opaque=parsed.is_opaque,
            is_url=True,
            is_structured_listing=("realtor_search" in parsed.flags or "realtor_detail" in parsed.flags),
        )

    def score_text(
        self,
        text: str,
        domain_hint: str = "neutral",
        geo_status: str = "unknown",
        geo_evidence: str = "",
    ) -> KeywordScoreResult:
        """Score arbitrary extracted webpage text using exact phrase matching."""
        tokens = [t for t in _WORD_SPLIT_RE.split((text or "").lower()) if t]
        return self._score_tokens(
            tokens=tokens,
            domain_hint=domain_hint,
            geo_status=geo_status,
            geo_evidence=geo_evidence,
            is_opaque=False,
            is_url=False,
            is_structured_listing=False,
        )

    def _score_tokens(
        self,
        tokens: List[str],
        domain_hint: str,
        geo_status: str,
        geo_evidence: str,
        is_opaque: bool,
        is_url: bool,
        is_structured_listing: bool = False,
    ) -> KeywordScoreResult:
        pos_hits: List[Tuple[str, float, List[str]]] = []
        neg_hits: List[Tuple[str, float, List[str]]] = []
        hard_excluded = False
        hard_exclude_topic = ""

        # For long body text normalize hit strength gently
        norm_denom = 1.0 if is_url else max(1.0, (len(tokens) / 220.0) ** 0.35)

        # Context-aware suppression of known keyword traps (generalizable section/topic rules)
        tok_set = set(tokens)
        joined_toks = " ".join(tokens)
        is_travel_ctx = bool(tok_set & {"travel", "vacation", "vacations", "tourism", "tourist", "itinerary", "getaway", "getaways", "resort", "resorts", "cruise", "airline", "destinations"})
        is_education_news_ctx = bool(tok_set & {"education", "curriculum", "classroom", "superintendent", "tradition", "parade", "festival", "christmas", "holiday", "painting"})
        is_local_news_ctx = ("local" in tok_set and "news" in tok_set) or ("news" in tok_set and "neighborhood" in tok_set)
        is_stock_quote_ctx = ("stock price" in joined_toks or "quote history" in joined_toks or "etf" in tok_set or "ticker" in tok_set or "nasdaq" in tok_set or "nyse" in tok_set)
        is_plant_care_ctx = bool(
            tok_set & {
                "cactus", "succulent", "houseplant", "houseplants", "orchid",
                "potting", "watering", "poinsettia", "jade", "tomato", "tomatoes",
                "flowers", "garden", "gardening", "pine", "hummingbirds", "plant",
                "plants", "harvest", "soil", "prune", "pruning", "bloom",
            }
        )
        is_mixed_real_estate_section_ctx = (
            ("real estate" in joined_toks or "housing" in joined_toks or "mortgage" in joined_toks)
            and bool(tok_set & {"nyc", "us", "zillow", "mortgage", "homes", "home", "housing", "market", "buyers"})
        )
        is_pure_gossip_ctx = bool(
            tok_set & {"kardashian", "paparazzi", "gossip", "scandal", "divorce", "dating", "girlfriend", "boyfriend", "tmz"}
        ) or ("red carpet" in joined_toks or "net worth" in joined_toks)
        is_pest_cleaning_ctx = bool(tok_set & {"gnats", "gnat", "ants", "fruit flies", "stain", "stains", "vinegar", "bleach", "baking soda", "pantry"}) and bool(tok_set & {"rid", "remove", "kill", "trap", "clean", "cleaning"})
        is_appliance_maint_ctx = (
            bool(
                tok_set & {
                    "disposal", "unclog", "drain", "sink", "dishwasher",
                    "laundry", "kettle", "vent", "dryer", "shower", "coffee maker",
                    "clean", "cleaning", "stainless", "oven door",
                }
            )
            or "garbage disposal" in joined_toks
            or "washing machine" in joined_toks
            or "coffee maker" in joined_toks
            or "oven door" in joined_toks
            or "dryer vent" in joined_toks
        )
        is_explicit_recipe_ctx = bool(tok_set & {"recipe", "recipes", "meal prep", "tablespoon", "teaspoon", "bake at", "preheat"})

        for name, cfg in self.positive_topics.items():
            matched = _match_phrases_in_tokens(tokens, cfg["phrases"])  # type: ignore[arg-type]
            if matched:
                # Prevent stock-quote/ETF pages from matching housing via navigation sector links ('Real Estate')
                if is_stock_quote_ctx and name in {"home_buying_selling", "housing_market_trends", "local_real_estate_news"}:
                    continue
                # Prevent travel/tourism from masquerading as relocation
                if name == "relocation" and is_travel_ctx:
                    continue
                # Prevent generic education articles or local holiday human-interest news from masquerading as neighborhood guides
                if name == "neighborhood_guides" and (is_education_news_ctx or (is_local_news_ctx and not (tok_set & {"homes", "housing", "suburb", "suburbs", "livability", "buyers", "real", "estate"}))):
                    continue
                # Prevent generic "home" or "house" news without housing intent inside travel/education context
                if name in {"home_buying_selling", "first_time_buyers", "move_up_downsizers"} and is_travel_ctx and not (tok_set & {"mortgage", "real estate", "for sale", "townhome"}):
                    continue
                # Longer multiword matches are stronger evidence than single tokens
                strength = sum(1.0 + 0.35 * max(0, len(m.split()) - 1) for m in matched[:4])
                weighted = min(1.5, (strength * float(cfg["weight"])) / norm_denom)
                pos_hits.append((name, weighted, matched[:4]))

        # Context flags for disambiguating negative keywords
        is_home_protection_ctx = bool(
            tok_set & {"house", "home", "homes", "roof", "shutters", "windows", "ready", "prep", "prepare", "preparing", "protect", "protection", "stormproof", "maintenance", "upgrade", "repair"}
        )
        is_weather_news_ctx = bool(tok_set & {"forecast", "radar", "warning", "advisory", "tracker", "landfall", "meteorology", "accuweather", "temperatures"})
        is_housing_finance_forecast_ctx = bool(
            tok_set & {
                "housing", "mortgage", "mortgages", "buyer", "buyers", "homebuyer",
                "homebuyers", "rates", "interest", "inventory", "affordability",
                "economic", "economy", "market", "prices", "price", "negotiating",
                "sales", "realtor", "property", "estate", "projections", "outlook",
            }
        )
        is_meteorological_ctx = bool(
            tok_set & {
                "weather", "rain", "snow", "storm", "storms", "hurricane",
                "tornado", "blizzard", "thunderstorm", "temperatures", "temperature",
                "precipitation", "accuweather", "advisory", "landfall", "meteorology",
                "warning", "flood", "heat", "cold",
            }
        )
        is_renovation_ctx = bool(
            tok_set & {"floor", "floors", "flooring", "tile", "vinyl", "paint", "painted", "painting", "remodel", "renovation", "diy", "cover", "install", "upgrade", "makeover", "cabinets", "countertops"}
        )
        is_rental_listing_ctx = bool(
            tok_set & {"landlord", "tenant", "tenants", "lease", "leases", "leasing", "renter", "renters", "sublet", "roommate", "roommates", "airbnb", "vrbo", "studio"}
        ) or ("for" in tok_set and "rent" in tok_set)
        is_explicit_gaming_ctx = bool(
            tok_set & {
                "gaming", "gamer", "esports", "playstation", "ps5", "ps4", "xbox",
                "nintendo", "minecraft", "fortnite", "roblox", "pokemon", "diablo",
                "valorant", "walkthrough", "mtg", "draftsim", "decklist", "tcg", "edh",
                "console", "consoles", "multiplayer", "gameplay",
            }
        ) or ("video game" in joined_toks or "video games" in joined_toks or "steam deck" in joined_toks or "steam store" in joined_toks or "steam game" in joined_toks)
        is_home_appliance_or_decor_ctx = bool(
            tok_set & {
                "bedroom", "bathroom", "kitchen", "living", "paint", "colors", "color",
                "decor", "decorating", "design", "interior", "shower", "mop", "cleaner",
                "cleaning", "appliance", "appliances", "outlet", "electrical", "dimmer",
                "mortgage", "lender", "lenders", "refinance", "patio", "backyard", "porch",
                "unplug", "bed", "energy", "bill", "bills",
            }
        )

        for name, cfg in self.negative_topics.items():
            matched = _match_phrases_in_tokens(tokens, cfg["phrases"])  # type: ignore[arg-type]
            if not matched:
                continue
            # A US listing/search URL is mostly place and street names (Hollywood,
            # White House, Resort), so those words are not evidence of a topic.
            # Rental evidence still counts, and non-US listings are not protected.
            if is_structured_listing and geo_status != "non_us" and name != "rental_only":
                continue
            # Error 1: Never classify a US city/street name in a structured residential listing as weather
            if name == "weather" and is_structured_listing and geo_status != "non_us":
                continue
            # Idiomatic 'under/on/off the/your/our/my/their radar' is NOT weather radar
            if name == "weather" and "radar" in matched and any(
                p in joined_toks
                for p in (
                    "under the radar", "on the radar", "off the radar",
                    "on your radar", "on our radar", "on my radar", "on their radar",
                )
            ):
                matched = [p for p in matched if p != "radar"]
                if not matched:
                    continue
            # Contextual disambiguation for 'forecast': housing/mortgage/economic forecasts
            # are NOT weather forecasts when meteorological terms are absent.
            if name == "weather" and "forecast" in matched and is_housing_finance_forecast_ctx and not is_meteorological_ctx:
                matched = [p for p in matched if p != "forecast"]
                if not matched:
                    continue
            # Error 5: Distinguish residential storm-prep / home-protection DIY & indoor plant care from weather forecast news
            if name == "weather" and (is_home_protection_ctx or is_plant_care_ctx) and not is_weather_news_ctx:
                continue
            # Mixed real-estate section containing incidental 'celebrity' tagline (without pure gossip markers)
            # should NOT be hard-excluded; treat as soft evidence for manual review.
            if name == "celebrity_news" and is_mixed_real_estate_section_ctx and not is_pure_gossip_ctx:
                neg_hits.append((name, 0.45, matched[:4]))
                continue
            # Pest-control / household cleaning / appliance maintenance mentioning food scraps or 'baking soda' is NOT cooking/recipes
            if name == "cooking_recipes" and (is_pest_cleaning_ctx or is_appliance_maint_ctx) and not is_explicit_recipe_ctx:
                neg_hits.append((name, 0.35, matched[:4]))
                continue
            # Contextual gaming disambiguation: bare ambiguous tokens (e.g., incidental console/nav mention in a home-appliance/decor article)
            # require explicit gaming context; genuine gaming articles keep full exclusion strength.
            if name == "gaming" and not is_url and is_home_appliance_or_decor_ctx:
                explicit_hits = [p for p in matched if p in {
                    "video game", "video games", "gaming", "gamer", "esports",
                    "playstation", "ps5", "xbox", "nintendo switch", "switch oled",
                    "switch game", "switch games", "steam deck", "steam game",
                    "steam games", "steam store", "steam workshop", "pc gaming",
                    "minecraft", "fortnite", "roblox", "pokemon", "elden ring",
                    "baldurs gate", "diablo", "call of duty", "valorant",
                    "league of legends", "walkthrough", "patch notes", "boss guide",
                    "mtg", "magic the gathering", "decklist", "draftsim", "edh",
                    "card game", "tcg", "draft guide",
                }]
                if not explicit_hits or (not is_explicit_gaming_ctx):
                    continue
                # If only a single incidental gaming phrase appears inside long residential body text,
                # downgrade it to soft evidence so navigation/appliance examples don't hard-exclude.
                if len(explicit_hits) == 1 and len(tokens) >= 120:
                    neg_hits.append((name, 0.35, explicit_hits[:4]))
                    continue
            # Error 4: Distinguish flooring/renovation DIY guidance from rental-only listings/market pages
            if name == "rental_only" and is_renovation_ctx and not is_rental_listing_ctx:
                # Record as softer evidence only (prevent hard exclusion)
                strength = 0.45
                neg_hits.append((name, strength, matched[:4]))
                continue
            # Longer multiword matches are stronger evidence than single tokens
            strength = sum(1.0 + 0.4 * max(0, len(m.split()) - 1) for m in matched[:4])
            weighted = min(1.6, (strength * float(cfg["weight"])) / norm_denom)
            neg_hits.append((name, weighted, matched[:4]))

        pos_hits.sort(key=lambda x: x[1], reverse=True)
        neg_hits.sort(key=lambda x: x[1], reverse=True)

        pos_raw = sum(s for _, s, _ in pos_hits[:3])
        neg_raw = sum(s for _, s, _ in neg_hits[:3])

        # Soft domain hint only when path tokens don't strongly contradict it
        if domain_hint == "positive" and neg_raw < 0.7:
            pos_raw += 0.45 if is_url else 0.15
        elif domain_hint == "negative" and pos_raw < 1.2:
            neg_raw += 0.55 if is_url else 0.20

        pos_evidence = min(1.0, pos_raw / 1.8)
        neg_evidence = min(1.0, neg_raw / 1.5)

        # Hard exclusion when strong explicit negative topic is present
        if neg_hits:
            top_neg_name, top_neg_strength, top_neg_phrases = neg_hits[0]
            if bool(self.negative_topics[top_neg_name]["hard_exclude"]):
                # For long extracted body text, require EITHER >=2 distinct matched phrases OR a strong multiword phrase
                # to prevent a single stray/sidebar word from overriding the dominant article topic (e.g., dryer vent maintenance).
                body_has_multi_evidence = (len(top_neg_phrases) >= 2) or any(len(p.split()) >= 2 for p in top_neg_phrases)
                if (is_url and top_neg_strength >= 0.9) or (not is_url and top_neg_strength >= 1.25 and body_has_multi_evidence):
                    # Do not hard-exclude clear kitchen remodeling/design without actual recipe
                    if not (top_neg_name == "cooking_recipes" and any(t == "kitchen_remodeling" for t, _, _ in pos_hits) and top_neg_strength < 1.5):
                        hard_excluded = True
                        hard_exclude_topic = str(self.negative_topics[top_neg_name]["label"])

        signed = pos_evidence - 1.15 * neg_evidence
        signed = max(-1.0, min(1.0, signed))

        # Baseline A standalone score (0..100)
        if is_opaque and pos_raw < 0.5 and neg_raw < 0.5:
            score = 45.0
        else:
            score = 50.0 + 45.0 * signed
            if geo_status == "us":
                score += 4.0
            elif geo_status == "non_us":
                score -= 22.0
            if hard_excluded:
                score = min(score, 22.0)

        score = max(0.0, min(100.0, score))

        return KeywordScoreResult(
            score=score,
            pos_evidence=pos_evidence,
            neg_evidence=neg_evidence,
            signed_lexical=signed,
            pos_topics=pos_hits,
            neg_topics=neg_hits,
            hard_excluded=hard_excluded,
            hard_exclude_topic=hard_exclude_topic,
            domain_hint=domain_hint,
            geo_status=geo_status,
            geo_evidence=geo_evidence,
        )
