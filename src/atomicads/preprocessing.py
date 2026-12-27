"""URL normalization, semantic text extraction, opaque detection, and geo parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import unquote

_SCHEME_RE = re.compile(r"^https?://", re.IGNORECASE)
_FILE_EXT_RE = re.compile(r"\.(html?|php|aspx?|jsp|shtml|cfm|xml|json|pdf|jpg|jpeg|png|gif|webp|svg|css|js)$", re.IGNORECASE)
_DATE_RE = re.compile(r"^(?:19|20)\d{2}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?$")
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")
_MONTH_DAY_RE = re.compile(r"^(?:0?[1-9]|1[0-2])(?:[-/](?:0?[1-9]|[12]\d|3[01]))?$")
_PURE_NUM_RE = re.compile(r"^\d+$")
_HEX_HASH_RE = re.compile(r"^[0-9a-f]{7,}$", re.IGNORECASE)
_ALNUM_ID_RE = re.compile(r"^(?=.*[a-zA-Z])(?=.*\d)[a-zA-Z0-9]{7,}$")
_SPLIT_RE = re.compile(r"[/\-_.+,;:=&?#%~]+")
_TRAILING_ID_RE = re.compile(r"[-_][0-9]{5,}$")
_ST_ZIP_RE = re.compile(r"_([A-Z]{2})(?:$|[/\-_])")
_REALTOR_LOC_RE = re.compile(r"realestateandhomes-search/([^/]+)_([A-Z]{2})(?:$|/)", re.IGNORECASE)
_ZILLOW_LOC_RE = re.compile(r"/([a-z\-]+)-([a-z]{2})(?:$|/|_)", re.IGNORECASE)
_MULTI_DIGIT_TOKEN_RE = re.compile(r"^\d{3,}$")
_SHORT_OPAQUE_RE = re.compile(r"^[a-z0-9]{1,3}$", re.IGNORECASE)
_SAFE_KEEP_SHORT = {"uk", "us", "va", "dc", "ny", "ca", "tx", "fl", "nc", "sc", "ga", "az", "co", "wa", "or", "nv", "ut", "id", "pa", "oh", "mi", "il", "in", "mn", "mo", "tn", "la", "al", "ky", "ok", "ks", "ia", "wi", "nj", "ma", "md", "ct", "nh", "me", "vt", "ri", "de", "wv", "nm", "mt", "wy", "nd", "sd", "ne", "ar", "ms", "hi", "ak", "tv", "ai", "3d", "4k", "1b", "2b", "3b", "4b"}


def canonicalize_for_matching(raw_url: str) -> str:
    """Return canonical domain/path string for exact slash-boundary matching.

    Does not strip subdomains. Removes scheme, query string, fragment, and
    trailing slash (except empty path).
    """
    s = (raw_url or "").strip()
    if not s:
        return ""
    s = _SCHEME_RE.sub("", s)
    s = s.split("#", 1)[0].split("?", 1)[0]
    s = s.strip("/")
    return s.lower()


def extract_domain(raw_url: str) -> str:
    """Extract lowercase full hostname (preserving subdomains)."""
    canon = canonicalize_for_matching(raw_url)
    if not canon:
        return ""
    return canon.split("/", 1)[0]


def get_base_domain(hostname: str) -> str:
    """Best-effort registrable domain extraction handling common multi-part TLDs."""
    parts = hostname.lower().split(".")
    if len(parts) <= 2:
        return hostname.lower()
    if len(parts) >= 3 and parts[-2] in {"co", "com", "org", "net", "gov", "ac"} and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


@dataclass
class ParsedURL:
    """Structured URL representation separating raw, matching, and semantic forms."""

    original_url: str
    canonical_match: str
    domain: str
    base_domain: str
    path: str
    path_segments: List[str]
    path_depth: int
    section_text: str
    slug_text: str
    domain_text: str
    full_semantic_text: str
    section_tokens: List[str]
    slug_tokens: List[str]
    all_tokens: List[str]
    informative_token_count: int
    has_date_segment: bool
    has_numeric_id: bool
    has_opaque_id: bool
    is_opaque: bool
    is_video_like: bool
    geo_status: str  # "us" | "non_us" | "unknown"
    geo_evidence: str
    raw_query_stripped: bool = False
    flags: List[str] = field(default_factory=list)


class URLPreprocessor:
    """Configurable URL preprocessor for semantic scoring and matching."""

    def __init__(self, campaign_config: Dict[str, object]) -> None:
        self.abbreviations: Dict[str, str] = {
            str(k).lower(): str(v).lower()
            for k, v in (campaign_config.get("abbreviations") or {}).items()
        }
        self.contextual_abbreviations: Dict[str, Dict[str, object]] = {}
        for k, cfg in (campaign_config.get("contextual_abbreviations") or {}).items():
            if isinstance(cfg, dict):
                self.contextual_abbreviations[str(k).lower()] = {
                    "expansion": str(cfg.get("expansion", "")).lower(),
                    "context_tokens": {str(t).lower() for t in (cfg.get("context_tokens") or [])},
                }
        self.non_informative: Set[str] = {
            str(t).lower() for t in (campaign_config.get("non_informative_tokens") or [])
        }
        geo = campaign_config.get("geography") or {}
        self.non_us_tlds: Tuple[str, ...] = tuple(
            sorted((str(t).lower() for t in (geo.get("non_us_tlds") or [])), key=len, reverse=True)
        )
        # Sorted lists ensure 100% deterministic geographic evidence across runs (never unordered set iteration)
        self.non_us_terms: List[str] = sorted({str(t).lower() for t in (geo.get("non_us_terms") or [])}, key=lambda s: (-len(s), s))
        self.us_states_full: List[str] = sorted({str(t).lower() for t in (geo.get("us_states_full") or [])}, key=lambda s: (-len(s), s))
        self.us_state_codes: Set[str] = {str(t).lower() for t in (geo.get("us_state_codes") or [])}
        self.us_terms: List[str] = sorted({str(t).lower() for t in (geo.get("us_terms") or [])}, key=lambda s: (-len(s), s))

    def _clean_segment_tokens(self, segment: str) -> Tuple[List[str], Dict[str, bool]]:
        flags = {"date": False, "num_id": False, "opaque_id": False}
        decoded = unquote(segment).strip()
        if not decoded:
            return [], flags

        if _DATE_RE.match(decoded) or _YEAR_RE.match(decoded):
            flags["date"] = True
            return [], flags
        if _PURE_NUM_RE.match(decoded):
            if len(decoded) >= 4:
                flags["num_id"] = True
            return [], flags
        if _HEX_HASH_RE.match(decoded) or _ALNUM_ID_RE.match(decoded):
            flags["opaque_id"] = True
            return [], flags

        decoded = _FILE_EXT_RE.sub("", decoded)
        decoded = _TRAILING_ID_RE.sub("", decoded)

        raw_parts = _SPLIT_RE.split(decoded.lower())
        tokens: List[str] = []
        for part in raw_parts:
            if not part:
                continue
            if _YEAR_RE.match(part) or _DATE_RE.match(part):
                flags["date"] = True
                continue
            if _PURE_NUM_RE.match(part):
                if len(part) >= 5:
                    flags["num_id"] = True
                continue
            if _HEX_HASH_RE.match(part) or _ALNUM_ID_RE.match(part):
                flags["opaque_id"] = True
                continue
            if _MULTI_DIGIT_TOKEN_RE.match(part):
                flags["num_id"] = True
                continue
            if len(part) == 1 and part not in {"a", "i"}:
                continue
            if _SHORT_OPAQUE_RE.match(part) and len(part) <= 2 and part not in _SAFE_KEEP_SHORT and part not in self.abbreviations:
                continue
            expanded = self.abbreviations.get(part)
            if expanded:
                tokens.extend(expanded.split())
            else:
                tokens.append(part)
        return tokens, flags

    def _detect_geography(
        self,
        raw_url: str,
        domain: str,
        path: str,
        all_tokens: List[str],
    ) -> Tuple[str, str]:
        """Hierarchical, conservative geography detection: unknown != US.

        Precedence:
        1. Non-US country-code TLD (.co.uk, .ca, .ie, .au, ...) -> non_us.
        2. Structured City_ST / City-ST / City/ST + optional 5-digit ZIP with valid
           US state code (checked BEFORE bare city names so Rome, NY / Paris, TX /
           London, KY / Dublin, OH / Vancouver, WA are NOT misclassified as foreign!).
        3. Explicit non-US country/region/city terms (phrase-boundary safe) -> non_us.
           If structured US evidence ALSO exists, record contradiction explicitly.
        4. Full US state names & explicit US terms -> us.
        """
        # 1a. Non-US country-code TLDs
        for tld in self.non_us_tlds:
            if domain.endswith(tld):
                return "non_us", f"non-US TLD ({tld})"

        # 1b. Explicit regional/country-code subdomains on multi-region portals (e.g., hk.yahoo.com)
        host_labels = domain.lower().split(".")
        non_us_subdomains = {"hk", "uk", "ca", "au", "nz", "ie", "fr", "de", "es", "it", "jp", "sg", "in", "br", "mx", "cl", "ar", "tw", "kr", "cn"}
        if len(host_labels) >= 3 and host_labels[0] in non_us_subdomains and host_labels[1] not in {"www", "m"}:
            return "non_us", f"non-US regional subdomain ({host_labels[0]}.)"

        from urllib.parse import unquote

        decoded_url = unquote(raw_url)
        token_text = " ".join(all_tokens)
        token_set = set(all_tokens)
        path_lower = unquote(path).lower()

        # 1c. Explicit /international/ portal path segment (e.g., realtor.com/international/...)
        if re.search(r"(?:^|/)international(?:/|$)", path_lower):
            return "non_us", "non-US international path segment"

        # Mask person-name collocations & US-state-qualified homonym cities before foreign matching
        # (e.g., "Paris Hilton" != Paris, France; "Paris, Texas" != Paris, France; "Rome, New York" != Rome, Italy).
        foreign_text = re.sub(r"\bnew mexico\b", " ", token_text)
        person_name_city_re = re.compile(
            r"\b(?:paris\s+(?:hilton|jackson|fury|katz|bennett|foster|berelc)|"
            r"london\s+(?:breed|fletcher|drake|telles|kavanagh)|"
            r"rome\s+(?:odunze|flynn|ramirez)|"
            r"sydney\s+(?:sweeney|crosby|mclaughlin|leroux)|"
            r"florence\s+(?:pugh|welch|nightingale)|"
            r"victoria\s+(?:beckham|justice|monet|pedretti))\b"
        )
        foreign_text = person_name_city_re.sub(" ", foreign_text)

        # Mask homonym cities when immediately paired with a US state name/code
        us_homonym_re = re.compile(
            r"\b(?:paris|rome|london|dublin|milan|berlin|athens|naples|venice|vancouver|victoria|manchester)\s+"
            r"(?:texas|tx|new york|ny|kentucky|ky|ohio|oh|michigan|mi|wisconsin|wi|georgia|ga|"
            r"florida|fl|california|ca|washington|wa|new hampshire|nh|maine|me|tennessee|tn|"
            r"illinois|il|indiana|in|virginia|va|connecticut|ct)\b"
        )
        foreign_text = us_homonym_re.sub(" ", foreign_text)
        foreign_set = set(foreign_text.split())

        ambiguous_bare_cities = {
            "paris", "london", "rome", "milan", "berlin", "dublin",
            "sydney", "manchester", "vancouver", "victoria", "athens",
            "naples", "venice", "florence",
        }
        explicit_non_us_countries = {
            "uk", "united kingdom", "england", "scotland", "wales", "ireland",
            "france", "italy", "germany", "spain", "canada", "ontario", "quebec",
            "british columbia", "alberta", "australia", "new zealand", "india",
            "mexico", "japan", "china", "russia", "europe", "singapore", "hong kong",
            "dubai", "south africa", "argentina", "guatemala", "chile", "brazil",
            "colombia", "peru",
        }

        non_us_country_match: Optional[str] = None
        non_us_city_match: Optional[str] = None
        for term in self.non_us_terms:
            found = (term in foreign_text) if " " in term else (term in foreign_set)
            if not found:
                continue
            if term in explicit_non_us_countries:
                if non_us_country_match is None:
                    non_us_country_match = term
            elif term in ambiguous_bare_cities:
                if non_us_city_match is None:
                    non_us_city_match = term
            else:
                if non_us_country_match is None:
                    non_us_country_match = term

        has_explicit_foreign_country = non_us_country_match is not None

        # 2a. Structured realtor/property City_ST (underscore or hyphen + valid US state suffix)
        m_realtor = _REALTOR_LOC_RE.search(decoded_url)
        if m_realtor:
            st = m_realtor.group(2).lower()
            if st in self.us_state_codes:
                city = m_realtor.group(1).replace("-", " ").replace("_", " ").strip()
                if has_explicit_foreign_country:
                    return "unknown", f"contradictory geography: US ({city}, {st.upper()}) vs non-US '{non_us_country_match}'"
                return "us", f"US location ({city}, {st.upper()})"

        # 2b. Generic _XX state code in housing URLs
        m_st = _ST_ZIP_RE.search(decoded_url)
        if m_st and m_st.group(1).lower() in self.us_state_codes:
            st_up = m_st.group(1).upper()
            if has_explicit_foreign_country:
                return "unknown", f"contradictory geography: US state {st_up} vs non-US '{non_us_country_match}'"
            return "us", f"US state code ({st_up})"

        # 2c. Slash/hyphen /city-st/ pattern inside housing paths (requires housing path context)
        if any(k in path_lower for k in ("homes/", "realestate", "real-estate", "for-sale", "property", "new-homes")):
            m_z = _ZILLOW_LOC_RE.search(path_lower)
            if m_z and m_z.group(2).lower() in self.us_state_codes:
                city = m_z.group(1).replace("-", " ").strip()
                st_up = m_z.group(2).upper()
                if has_explicit_foreign_country:
                    return "unknown", f"contradictory geography: US ({city}, {st_up}) vs non-US '{non_us_country_match}'"
                return "us", f"US location ({city}, {st_up})"

        # 3. Full US state names & explicit US terms (check before ambiguous bare foreign city names!)
        us_match: Optional[str] = None
        us_kind = ""
        for st in self.us_states_full:
            if (" " in st and st in token_text) or (" " not in st and st in token_set):
                us_match, us_kind = st, f"US state '{st}'"
                break
        if us_match is None:
            for term in self.us_terms:
                if (" " in term and term in token_text) or (" " not in term and term in token_set):
                    us_match, us_kind = term, f"US term '{term}'"
                    break

        if non_us_country_match is not None:
            if us_match is not None:
                return "unknown", f"contradictory geography: {us_kind} vs non-US '{non_us_country_match}'"
            return "non_us", f"non-US location '{non_us_country_match}'"

        if us_match is not None:
            return "us", us_kind

        if non_us_city_match is not None:
            return "non_us", f"non-US location '{non_us_city_match}'"

        return "unknown", "geography unspecified"

    def parse(self, raw_url: str) -> ParsedURL:
        """Parse a raw URL into matching and semantic representations."""
        canon = canonicalize_for_matching(raw_url)
        raw_query_stripped = "?" in raw_url
        if "/" in canon:
            domain, path = canon.split("/", 1)
            segments = [seg for seg in path.split("/") if seg]
        else:
            domain, path, segments = canon, "", []

        base_domain = get_base_domain(domain)

        # Conservative domain text: split base name label only on delimiters
        host_label = domain.split(".")[0]
        if host_label == "www" and len(domain.split(".")) > 2:
            host_label = domain.split(".")[1]
        domain_parts = [p for p in _SPLIT_RE.split(host_label) if p and len(p) > 1]
        domain_text = " ".join(domain_parts)

        has_date = False
        has_num_id = False
        has_opaque_id = False
        is_video_like = False

        section_segments = segments[:-1] if len(segments) >= 2 else []
        slug_segment = segments[-1] if segments else ""

        section_tokens: List[str] = []
        for seg in section_segments:
            if seg.lower() in {"video", "videos", "watch", "clip", "clips"}:
                is_video_like = True
            toks, fl = self._clean_segment_tokens(seg)
            has_date = has_date or fl["date"]
            has_num_id = has_num_id or fl["num_id"]
            has_opaque_id = has_opaque_id or fl["opaque_id"]
            section_tokens.extend(toks)

        slug_tokens: List[str] = []
        if slug_segment:
            if slug_segment.lower() in {"video", "videos", "watch"}:
                is_video_like = True
            toks, fl = self._clean_segment_tokens(slug_segment)
            has_date = has_date or fl["date"]
            has_num_id = has_num_id or fl["num_id"]
            has_opaque_id = has_opaque_id or fl["opaque_id"]
            slug_tokens.extend(toks)

        # Context-aware abbreviation expansion (e.g., expand 'mtg' -> 'mortgage' ONLY with housing/finance context)
        combined_tok_set = set(section_tokens) | set(slug_tokens)
        def _expand_contextual(toks: List[str]) -> List[str]:
            out: List[str] = []
            for tok in toks:
                rule = self.contextual_abbreviations.get(tok)
                if rule and (combined_tok_set & rule["context_tokens"]):  # type: ignore[operator]
                    out.extend(str(rule["expansion"]).split())
                else:
                    out.append(tok)
            return out

        section_tokens = _expand_contextual(section_tokens)
        slug_tokens = _expand_contextual(slug_tokens)

        # Keep informative tokens for counting/opacity
        informative_section = [t for t in section_tokens if t not in self.non_informative]
        informative_slug = [t for t in slug_tokens if t not in self.non_informative]
        all_tokens = section_tokens + slug_tokens
        informative_all = informative_section + informative_slug

        # Special handling for realtor.com search/detail slugs
        is_realtor_search = "realestateandhomes-search" in path.lower()
        is_realtor_detail = "realestateandhomes-detail" in path.lower()

        flags: List[str] = []
        if has_date:
            flags.append("has_date")
        if has_num_id:
            flags.append("has_numeric_id")
        if has_opaque_id:
            flags.append("has_opaque_id")
        if is_video_like:
            flags.append("video_like")
        if is_realtor_search:
            flags.append("realtor_search")
        if is_realtor_detail:
            flags.append("realtor_detail")

        informative_count = len(informative_all)
        is_opaque = (
            informative_count == 0
            or (informative_count <= 1 and (has_opaque_id or has_num_id))
            or (is_video_like and informative_count <= 2)
        )
        if is_opaque:
            flags.append("opaque_url")

        # Build clean semantic text strings
        section_text = " ".join(section_tokens)
        slug_text = " ".join(slug_tokens)
        full_parts = []
        if section_text:
            full_parts.append(section_text)
        if slug_text:
            full_parts.append(slug_text)
        if not full_parts and domain_text:
            full_parts.append(domain_text)
        full_semantic_text = " ".join(full_parts)

        geo_status, geo_evidence = self._detect_geography(raw_url, domain, path, all_tokens)
        if geo_status == "non_us":
            flags.append("non_us_geo")
        elif geo_status == "us":
            flags.append("us_geo")

        return ParsedURL(
            original_url=raw_url,
            canonical_match=canon,
            domain=domain,
            base_domain=base_domain,
            path=path,
            path_segments=segments,
            path_depth=len(segments),
            section_text=section_text,
            slug_text=slug_text,
            domain_text=domain_text,
            full_semantic_text=full_semantic_text,
            section_tokens=informative_section,
            slug_tokens=informative_slug,
            all_tokens=all_tokens,
            informative_token_count=informative_count,
            has_date_segment=has_date,
            has_numeric_id=has_num_id,
            has_opaque_id=has_opaque_id,
            is_opaque=is_opaque,
            is_video_like=is_video_like,
            geo_status=geo_status,
            geo_evidence=geo_evidence,
            raw_query_stripped=raw_query_stripped,
            flags=flags,
        )
