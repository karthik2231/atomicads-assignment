"""Hybrid AI relevance scoring engine combining semantic, lexical, geo, and exclusion signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .confidence import compute_content_confidence, compute_url_confidence
from .keyword_scorer import KeywordScoreResult, KeywordScorer
from .preprocessing import ParsedURL
from .semantic_scorer import SemanticScoreBatch, SemanticEmbeddingScorer, TFIDFScorer


@dataclass
class ScoredRecord:
    """Complete scored output and diagnostics for a single URL."""

    url: str
    score: int  # 0..100 integer
    url_score: int
    content_score: Optional[int]
    scored_from: str  # "url" | "crawl" | "crawl_failed"
    band: str  # "relevant" | "review" | "irrelevant"
    confidence: float
    confidence_level: str
    reason: str
    keyword_baseline_score: float
    tfidf_baseline_score: float
    semantic_baseline_score: float
    pos_semantic: float
    neg_semantic: float
    pos_lexical: float
    neg_lexical: float
    top_pos_topic: str
    top_neg_topic: str
    domain_hint: str
    geo_status: str
    geo_evidence: str
    hard_excluded: bool
    has_conflict: bool
    domain_reliance: bool
    is_opaque: bool
    informative_token_count: int
    url_only_confidence: float = 0.0
    original_crawl_eligible: bool = False
    original_crawl_triggers: str = ""
    crawl_priority: float = 0.0
    post_crawl_uncertainty: float = 0.0


def compute_effective_content_weights(
    has_title: bool,
    has_headings: bool,
    has_body: bool,
    config_weights: Optional[Dict[str, object]] = None,
) -> Tuple[float, float, float]:
    """Return exact normalized (title, headings, body) weights across present sections only.

    Missing sections always receive 0.0; remaining weights sum to 1.0 (or all 0.0 if empty).
    """
    cw = config_weights or {}
    wt = float(cw.get("title", 0.35)) if has_title else 0.0
    wh = float(cw.get("headings", 0.20)) if has_headings else 0.0
    wb = float(cw.get("body", 0.45)) if has_body else 0.0
    tot = wt + wh + wb
    if tot <= 0.0:
        return (0.0, 0.0, 0.0)
    return (wt / tot, wh / tot, wb / tot)


def classify_purchase_intent(
    top_pos_topic: str,
    hard_excluded: bool,
    score: int,
) -> str:
    """Transparent campaign purchase-intent tier for diagnostics and buyer explanations."""
    if hard_excluded:
        return "explicitly_excluded"
    tp = (top_pos_topic or "").lower()
    if any(k in tp for k in ("new construction", "newly constructed", "residential construction", "floor plan", "single-family", "townhome")):
        return "new_construction_purchase"
    if any(k in tp for k in ("home buying", "first-time", "move-up", "downsizer", "housing-market", "local residential")):
        return "residential_home_search"
    if any(k in tp for k in ("mortgage", "financing")):
        return "mortgage_financing"
    if any(k in tp for k in ("relocation", "neighborhood")):
        return "relocation_moving"
    if any(k in tp for k in ("renovation", "remodeling", "outdoor living", "landscaping")):
        return "homeowner_maintenance"
    if any(k in tp for k in ("design", "decor", "kitchen")):
        return "interior_design_decor"
    return "generic_lifestyle" if score < 70 else "residential_home_search"


def classify_band(score: int, relevant_min: int = 70, review_min: int = 40) -> str:
    if score >= relevant_min:
        return "relevant"
    if score >= review_min:
        return "review"
    return "irrelevant"


def _build_reason(
    parsed: ParsedURL,
    score: int,
    kw: KeywordScoreResult,
    top_pos_topic: str,
    top_neg_topic: str,
    from_content: bool = False,
) -> str:
    """Generate concise, deterministic, media-buyer-friendly explanation."""
    src_prefix = "Page content: " if from_content else ""

    if kw.hard_excluded:
        if parsed.geo_status == "non_us":
            return f"{src_prefix}Excluded: non-US geography ({parsed.geo_evidence}); secondary topic: {kw.hard_exclude_topic}."
        if kw.domain_hint == "positive" and "rent" in kw.hard_exclude_topic:
            return f"{src_prefix}Residential domain but rental-only page."
        if kw.domain_hint == "positive" and "cooking" in kw.hard_exclude_topic:
            return f"{src_prefix}Excluded because the page focuses on cooking recipes."
        return f"{src_prefix}Excluded: {kw.hard_exclude_topic}."

    if parsed.geo_status == "non_us":
        return f"{src_prefix}Excluded or downweighted: {parsed.geo_evidence}."

    if not from_content and parsed.is_opaque and kw.pos_evidence < 0.35 and kw.neg_evidence < 0.35:
        return "Insufficient URL text; content retrieval recommended."

    pos_lbl = (
        kw.pos_topics[0][0].replace("_", " ") if kw.pos_topics else top_pos_topic
    )
    if kw.pos_topics:
        pos_lbl = kw.pos_topics[0][2][0] if kw.pos_topics[0][2] else pos_lbl

    neg_lbl = (
        kw.neg_topics[0][2][0] if kw.neg_topics and kw.neg_topics[0][2] else top_neg_topic
    )

    if score >= 70:
        if "realtor_search" in parsed.flags and parsed.geo_status == "us":
            return f"{src_prefix}Relevant US home-search listing ({parsed.geo_evidence})."
        if "realtor_detail" in parsed.flags and parsed.geo_status == "us":
            return f"{src_prefix}Relevant US property listing ({parsed.geo_evidence})."
        if parsed.geo_status == "us" and pos_lbl:
            return f"{src_prefix}Relevant US {top_pos_topic or pos_lbl} content."
        if pos_lbl:
            return f"{src_prefix}Relevant {top_pos_topic or pos_lbl} content."
        return f"{src_prefix}Strong contextual alignment with new-home buyer brief."

    if score >= 40:
        if kw.pos_evidence >= 0.3 and kw.neg_evidence >= 0.3:
            return f"{src_prefix}Mixed signals ({top_pos_topic or pos_lbl} vs. {top_neg_topic or neg_lbl}); review needed."
        if kw.domain_hint == "positive" and parsed.informative_token_count <= 2:
            return f"{src_prefix}Housing-related domain ({parsed.domain}) with limited URL detail; review recommended."
        if parsed.geo_status == "unknown" and kw.pos_evidence >= 0.25:
            return f"{src_prefix}Possible {top_pos_topic or pos_lbl} match; geography unspecified."
        if top_pos_topic and top_neg_topic:
            return f"{src_prefix}Borderline: closest positive '{top_pos_topic}' vs. negative '{top_neg_topic}'; review needed."
        return f"{src_prefix}Unclear topical fit ({top_pos_topic or 'insufficient topic signal'}); review recommended."

    if kw.neg_topics:
        return f"{src_prefix}Low relevance: {top_neg_topic or neg_lbl} topic."
    if kw.domain_hint == "negative":
        return f"{src_prefix}Low relevance: off-brief domain ({parsed.domain})."
    if top_neg_topic:
        return f"{src_prefix}Low relevance: closer to {top_neg_topic} than US new-home buyer topics."
    return f"{src_prefix}Weak contextual alignment with US new-home buyer brief."


class HybridRelevanceScorer:
    """Combines semantic similarity, signed lexical evidence, geo, and exclusions."""

    def __init__(
        self,
        campaign_config: Dict[str, object],
        settings: Dict[str, object],
        device_override: Optional[str] = None,
    ) -> None:
        self.settings = settings
        self.scoring_cfg = settings.get("scoring") or {}
        self.weights = self.scoring_cfg.get("weights") or {}
        self.w_sem = float(self.weights.get("semantic", 0.60))
        self.w_lex = float(self.weights.get("lexical", 0.28))
        self.w_geo = float(self.weights.get("geography", 0.12))

        bands = self.scoring_cfg.get("bands") or {}
        self.relevant_min = int(bands.get("relevant_min", 70))
        self.review_min = int(bands.get("review_min", 40))

        excl = self.scoring_cfg.get("exclusions") or {}
        self.hard_cap_url = int(excl.get("hard_exclude_cap_url", 22))
        self.hard_cap_content = int(excl.get("hard_exclude_cap_content", 20))
        self.non_us_penalty = float(excl.get("non_us_penalty", 28.0))
        self.rental_res_cap = int(excl.get("rental_on_res_domain_cap", 18))
        self.neutral_score = float(self.scoring_cfg.get("neutral_score", 48.0))

        self.confidence_cfg = settings.get("confidence") or {}

        self.keyword_scorer = KeywordScorer(campaign_config)
        self.tfidf_scorer = TFIDFScorer(
            campaign_config,
            top_k=int((settings.get("embedding") or {}).get("top_k_topics", 2)),
        )
        self.semantic_scorer = SemanticEmbeddingScorer(
            campaign_config,
            settings.get("embedding") or {},
            device_override=device_override,
        )

    def _combine(
        self,
        sem_pos: float,
        sem_neg: float,
        sem_score: float,
        kw: KeywordScoreResult,
        is_opaque: bool,
        is_realtor_listing: bool,
        from_content: bool,
    ) -> int:
        # Signed semantic normalized to [-1, 1] from standalone semantic score
        signed_sem = max(-1.0, min(1.0, (sem_score - 50.0) / 45.0))
        signed_lex = kw.signed_lexical

        # Geography signal in [-1, 1]: unknown is neutral (0.0), NOT positive!
        if kw.geo_status == "us":
            geo_sig = 0.85
        elif kw.geo_status == "non_us":
            geo_sig = -1.0
        else:
            geo_sig = 0.0

        combined_signed = self.w_sem * signed_sem + self.w_lex * signed_lex + self.w_geo * geo_sig
        raw = self.neutral_score + 48.0 * combined_signed

        # Boost clear US residential listings/search pages modestly
        if is_realtor_listing and not kw.hard_excluded and kw.geo_status != "non_us":
            raw = max(raw, 78.0 if kw.geo_status == "us" else 68.0)

        # Keep opaque URLs near neutral review band unless explicit signals exist
        if not from_content and is_opaque and kw.pos_evidence < 0.30 and kw.neg_evidence < 0.30:
            if kw.domain_hint == "neutral":
                raw = min(max(raw, 42.0), 54.0)
            elif kw.domain_hint == "positive":
                raw = min(max(raw, 52.0), 64.0)
            else:
                raw = min(raw, 34.0)

        # Explicit non-US penalty
        if kw.geo_status == "non_us":
            raw -= self.non_us_penalty

        # Hard exclusion overrides weak/moderate positive signals
        if kw.hard_excluded:
            cap = self.hard_cap_content if from_content else self.hard_cap_url
            if kw.domain_hint == "positive" and "rent" in kw.hard_exclude_topic:
                cap = min(cap, self.rental_res_cap)
            raw = min(raw, float(cap))

        return int(round(max(0.0, min(100.0, raw))))

    def score_urls(self, parsed_urls: Sequence[ParsedURL]) -> List[ScoredRecord]:
        """Batch-score a list of parsed URLs using all three baselines + hybrid engine."""
        texts = [p.full_semantic_text for p in parsed_urls]
        tfidf_batch: SemanticScoreBatch = self.tfidf_scorer.score_texts(texts)
        sem_batch: SemanticScoreBatch = self.semantic_scorer.score_texts(texts)

        records: List[ScoredRecord] = []
        for i, p in enumerate(parsed_urls):
            kw = self.keyword_scorer.score_parsed_url(p)
            is_realtor_listing = ("realtor_search" in p.flags or "realtor_detail" in p.flags)
            # Use best topic label preferring keyword match when present
            top_pos_label = (
                self.keyword_scorer.positive_topics[kw.pos_topics[0][0]]["label"]
                if kw.pos_topics
                else sem_batch.top_pos_topics[i]
            )
            top_neg_label = (
                self.keyword_scorer.negative_topics[kw.neg_topics[0][0]]["label"]
                if kw.neg_topics
                else sem_batch.top_neg_topics[i]
            )

            score = self._combine(
                sem_pos=float(sem_batch.pos_sim[i]),
                sem_neg=float(sem_batch.neg_sim[i]),
                sem_score=float(sem_batch.scores[i]),
                kw=kw,
                is_opaque=p.is_opaque,
                is_realtor_listing=is_realtor_listing,
                from_content=False,
            )
            sem_pos_i = float(sem_batch.pos_sim[i])
            sem_neg_i = float(sem_batch.neg_sim[i])
            sem_margin = abs(sem_pos_i - sem_neg_i)
            # Only flag topic conflict when lexical signals truly clash OR semantic margin is tiny on substantive text
            is_bge = self.semantic_scorer.backend.startswith("bge:")
            lex_conflict = (kw.pos_evidence >= 0.30 and kw.neg_evidence >= 0.30)
            sem_conflict = (sem_margin < 0.03 and p.informative_token_count >= 2) if is_bge else (sem_pos_i >= 0.32 and sem_neg_i >= 0.32)
            # Map BGE margin [0, 0.25] -> [0, 1] for evidence strength instead of raw baseline cosine [0.5, 0.8]
            sem_strength = min(1.0, sem_margin * 4.5) if is_bge else max(sem_pos_i, sem_neg_i)
            conf = compute_url_confidence(
                informative_token_count=p.informative_token_count,
                pos_evidence=max(kw.pos_evidence, sem_strength if sem_pos_i >= sem_neg_i else 0.0),
                neg_evidence=max(kw.neg_evidence, sem_strength if sem_neg_i > sem_pos_i else 0.0),
                is_opaque=p.is_opaque,
                has_numeric_id=p.has_numeric_id,
                domain_hint=kw.domain_hint,
                geo_status=p.geo_status,
                hard_excluded=kw.hard_excluded,
                confidence_cfg=self.confidence_cfg,
                has_conflict_override=(lex_conflict or (sem_conflict and max(kw.pos_evidence, kw.neg_evidence) < 0.35)),
            )
            reason = _build_reason(
                parsed=p,
                score=score,
                kw=kw,
                top_pos_topic=str(top_pos_label),
                top_neg_topic=str(top_neg_label),
                from_content=False,
            )
            records.append(
                ScoredRecord(
                    url=p.original_url,
                    score=score,
                    url_score=score,
                    content_score=None,
                    scored_from="url",
                    band=classify_band(score, self.relevant_min, self.review_min),
                    confidence=conf.confidence,
                    confidence_level=conf.level,
                    reason=reason,
                    keyword_baseline_score=round(kw.score, 2),
                    tfidf_baseline_score=round(float(tfidf_batch.scores[i]), 2),
                    semantic_baseline_score=round(float(sem_batch.scores[i]), 2),
                    pos_semantic=round(float(sem_batch.pos_sim[i]), 4),
                    neg_semantic=round(float(sem_batch.neg_sim[i]), 4),
                    pos_lexical=round(kw.pos_evidence, 4),
                    neg_lexical=round(kw.neg_evidence, 4),
                    top_pos_topic=str(top_pos_label),
                    top_neg_topic=str(top_neg_label),
                    domain_hint=kw.domain_hint,
                    geo_status=p.geo_status,
                    geo_evidence=p.geo_evidence,
                    hard_excluded=kw.hard_excluded,
                    has_conflict=conf.has_conflict,
                    domain_reliance=conf.domain_reliance,
                    is_opaque=p.is_opaque,
                    informative_token_count=p.informative_token_count,
                    url_only_confidence=conf.confidence,
                    post_crawl_uncertainty=round(max(0.0, 1.0 - conf.confidence), 4),
                )
            )
        return records

    def rescore_with_content(
        self,
        record: ScoredRecord,
        parsed: ParsedURL,
        title: str,
        headings: str,
        body_text: str,
    ) -> ScoredRecord:
        """Rescore a URL using separate title, headings, and main-body evidence.

        Uses weights from config/settings.yaml (scoring.content_weights), normalizing
        strictly across available non-empty sections so missing sections contribute 0.0.
        Hard exclusions triggered only by incidental body mentions do not override
        clean residential/DIY/relocation titles.
        """
        c_weights = (self.scoring_cfg.get("content_weights") or {})
        w_title = float(c_weights.get("title", 0.35))
        w_head = float(c_weights.get("headings", 0.20))
        w_body = float(c_weights.get("body", 0.45))

        t_clean = (title or "").strip()
        h_clean = (headings or "").strip()
        body = (body_text or "").strip()
        if len(body) > 3600:
            mid = len(body) // 2
            body_sampled = " ".join([body[:2400], body[mid - 600 : mid + 600]])
        else:
            body_sampled = body

        parts: List[Tuple[str, str, float]] = []
        if t_clean:
            parts.append(("title", t_clean, w_title))
        if h_clean:
            parts.append(("headings", h_clean, w_head))
        if body_sampled:
            parts.append(("body", body_sampled, w_body))
        if not parts:
            return record

        total_w = sum(w for _, _, w in parts)
        if total_w <= 0.0:
            return record
        sem_batch = self.semantic_scorer.score_texts([txt for _, txt, _ in parts])

        # Only compute lexical evidence for title vs headings separately so a single listicle
        # subheading (e.g., 'Video Game Consoles' inside '5 Appliances to Unplug Before Bed')
        # cannot hard-exclude a clearly non-excluded residential/appliance page title.
        has_title_or_head = bool(t_clean or h_clean)
        kw_title_only = self.keyword_scorer.score_text(
            t_clean,
            domain_hint=record.domain_hint,
            geo_status=parsed.geo_status,
            geo_evidence=parsed.geo_evidence,
        ) if t_clean else None
        kw_title = self.keyword_scorer.score_text(
            f"{t_clean} {h_clean}".strip(),
            domain_hint=record.domain_hint,
            geo_status=parsed.geo_status,
            geo_evidence=parsed.geo_evidence,
        ) if has_title_or_head else None
        kw_body = self.keyword_scorer.score_text(
            body_sampled,
            domain_hint=record.domain_hint,
            geo_status=parsed.geo_status,
            geo_evidence=parsed.geo_evidence,
        ) if body_sampled else None

        # Exact normalized weights strictly across PRESENT sections (sum == 1.0, each in [0, 1])
        w_t_eff, w_h_eff, b_share = compute_effective_content_weights(
            has_title=bool(t_clean),
            has_headings=bool(h_clean),
            has_body=bool(body_sampled),
            config_weights=c_weights,
        )
        t_share = w_t_eff + w_h_eff

        # Weighted semantic aggregation across available title/headings/body segments
        sem_pos_c = sum(float(sem_batch.pos_sim[i]) * (w / total_w) for i, (_, _, w) in enumerate(parts))
        sem_neg_c = sum(float(sem_batch.neg_sim[i]) * (w / total_w) for i, (_, _, w) in enumerate(parts))
        sem_score_c = sum(float(sem_batch.scores[i]) * (w / total_w) for i, (_, _, w) in enumerate(parts))

        pos_lex = min(
            1.0,
            (t_share * kw_title.pos_evidence if kw_title is not None else 0.0)
            + (b_share * kw_body.pos_evidence if kw_body is not None else 0.0),
        )
        neg_lex = min(
            1.0,
            (t_share * kw_title.neg_evidence if kw_title is not None else 0.0)
            + (b_share * kw_body.neg_evidence if kw_body is not None else 0.0),
        )

        # Title-anchored hard-exclusion rule:
        # 1. Explicit exclusion in title/headings -> hard exclude (protects brief even on home domains).
        # 2. Body-only exclusion -> hard exclude ONLY if body has strong multi-phrase evidence (>=3 hits)
        #    AND title/headings do NOT express clear positive residential/DIY/relocation intent.
        title_lower = f"{t_clean} {h_clean}".lower()
        title_has_residential = bool(title_lower) and any(
            k in title_lower
            for k in (
                "home", "homes", "house", "houses", "realtor", "real estate", "retirement",
                "closet", "kitchen", "bathroom", "renovat", "remodel", "diy", "install",
                "mortgage", "townhome", "floor plan", "hurricane safe", "hurricane ready",
                "cactus", "garden", "landscap", "backyard", "patio", "porch", "moving", "relocat",
                "organization", "decor", "design", "bedroom", "living room", "bifold",
                "appliance", "appliances", "garbage disposal", "unplug", "clean", "cleaning",
            )
        )
        body_strong_neg = (
            kw_body is not None
            and bool(kw_body.neg_topics)
            and len(kw_body.neg_topics[0][2]) >= 3
        )
        # Strict title-anchored hard exclusion:
        # - Title itself triggers hard exclusion -> always hard-exclude.
        # - Headings-only hard exclusion -> hard-exclude ONLY if title does not express residential/appliance/cleaning intent.
        # - Body-only hard exclusion -> hard-exclude ONLY with >=3 hits AND no residential/appliance title intent.
        title_only_excl = bool(kw_title_only.hard_excluded) if kw_title_only is not None else False
        combined_title_head_excl = bool(kw_title.hard_excluded) if kw_title is not None else False
        title_hard_excl = title_only_excl or (combined_title_head_excl and not title_has_residential)
        body_hard_excl = bool(kw_body.hard_excluded) if kw_body is not None else False
        hard_excl = title_hard_excl or (body_hard_excl and body_strong_neg and not title_has_residential)
        hard_excl_topic = (
            kw_title_only.hard_exclude_topic if (kw_title_only is not None and title_only_excl)
            else (
                kw_title.hard_exclude_topic if (kw_title is not None and title_hard_excl)
                else (kw_body.hard_exclude_topic if (kw_body is not None and hard_excl) else "")
            )
        )

        # Prefer title/heading topic labels over incidental body noise
        top_pos_kw = (kw_title.pos_topics if (kw_title is not None and kw_title.pos_topics) else (kw_body.pos_topics if kw_body is not None else []))
        top_neg_kw = (kw_title.neg_topics if (kw_title is not None and kw_title.neg_topics) else (kw_body.neg_topics if kw_body is not None else []))
        top_pos_label = (
            self.keyword_scorer.positive_topics[top_pos_kw[0][0]]["label"]
            if top_pos_kw
            else sem_batch.top_pos_topics[0]
        )
        top_neg_label = (
            self.keyword_scorer.negative_topics[top_neg_kw[0][0]]["label"]
            if top_neg_kw
            else sem_batch.top_neg_topics[0]
        )

        # Build synthesized KeywordScoreResult for _combine / _build_reason
        from .keyword_scorer import KeywordScoreResult

        kw_merged = KeywordScoreResult(
            score=max(0.0, min(100.0, 50.0 + 45.0 * (pos_lex - 1.15 * neg_lex))),
            pos_evidence=pos_lex,
            neg_evidence=neg_lex,
            signed_lexical=max(-1.0, min(1.0, pos_lex - 1.15 * neg_lex)),
            pos_topics=top_pos_kw,
            neg_topics=top_neg_kw,
            hard_excluded=hard_excl,
            hard_exclude_topic=hard_excl_topic,
            domain_hint=record.domain_hint,
            geo_status=parsed.geo_status,
            geo_evidence=parsed.geo_evidence,
        )

        content_score = self._combine(
            sem_pos=sem_pos_c,
            sem_neg=sem_neg_c,
            sem_score=sem_score_c,
            kw=kw_merged,
            is_opaque=False,
            is_realtor_listing=("realtor_search" in parsed.flags or "realtor_detail" in parsed.flags),
            from_content=True,
        )
        final_score = int(round(max(0.0, min(100.0, 0.80 * content_score + 0.20 * record.url_score))))
        if hard_excl:
            final_score = min(final_score, self.hard_cap_content)

        sem_margin_c = abs(sem_pos_c - sem_neg_c)
        is_bge = self.semantic_scorer.backend.startswith("bge:")
        sem_strength_c = min(1.0, sem_margin_c * 4.5) if is_bge else max(sem_pos_c, sem_neg_c)
        lex_conflict_c = (pos_lex >= 0.30 and neg_lex >= 0.30)
        sem_conflict_c = (sem_margin_c < 0.03) if is_bge else (sem_pos_c >= 0.35 and sem_neg_c >= 0.35)
        conf = compute_content_confidence(
            extracted_char_count=len(body) + len(t_clean),
            pos_evidence=max(pos_lex, sem_strength_c if sem_pos_c >= sem_neg_c else 0.0),
            neg_evidence=max(neg_lex, sem_strength_c if sem_neg_c > sem_pos_c else 0.0),
            hard_excluded=hard_excl,
            confidence_cfg=self.confidence_cfg,
            has_conflict_override=(lex_conflict_c or (sem_conflict_c and max(pos_lex, neg_lex) < 0.35)),
        )
        reason = _build_reason(
            parsed=parsed,
            score=final_score,
            kw=kw_merged,
            top_pos_topic=str(top_pos_label),
            top_neg_topic=str(top_neg_label),
            from_content=True,
        )

        record.score = final_score
        record.content_score = content_score
        record.scored_from = "crawl"
        record.band = classify_band(final_score, self.relevant_min, self.review_min)
        record.confidence = conf.confidence
        record.confidence_level = conf.level
        record.reason = reason
        record.pos_semantic = round(sem_pos_c, 4)
        record.neg_semantic = round(sem_neg_c, 4)
        record.pos_lexical = round(pos_lex, 4)
        record.neg_lexical = round(neg_lex, 4)
        record.top_pos_topic = str(top_pos_label)
        record.top_neg_topic = str(top_neg_label)
        record.hard_excluded = hard_excl
        record.has_conflict = conf.has_conflict
        record.post_crawl_uncertainty = round(max(0.0, 1.0 - conf.confidence), 4)
        return record
