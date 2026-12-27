"""Evidence sufficiency / confidence estimation separate from relevance score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class ConfidenceResult:
    """Confidence score in [0, 1] and human-readable label."""

    confidence: float
    level: str  # "high" | "medium" | "low"
    domain_reliance: bool
    has_conflict: bool


def compute_url_confidence(
    informative_token_count: int,
    pos_evidence: float,
    neg_evidence: float,
    is_opaque: bool,
    has_numeric_id: bool,
    domain_hint: str,
    geo_status: str,
    hard_excluded: bool,
    confidence_cfg: Dict[str, object],
    has_conflict_override: bool | None = None,
) -> ConfidenceResult:
    """Estimate reliability of a URL-based relevance decision.

    Explicitly NOT distance from 50 alone: accounts for token informativeness,
    evidence strength, conflicting topics, opacity, and reliance on domain hints.
    """
    high_thr = float(confidence_cfg.get("high_threshold", 0.70))
    med_thr = float(confidence_cfg.get("medium_threshold", 0.45))

    # 1. Token informativeness component (0..0.38)
    if informative_token_count >= 6:
        tok_score = 0.38
    elif informative_token_count >= 4:
        tok_score = 0.31
    elif informative_token_count >= 2:
        tok_score = 0.21
    elif informative_token_count == 1:
        tok_score = 0.11
    else:
        tok_score = 0.02

    # 2. Evidence strength component (0..0.42)
    max_ev = max(pos_evidence, neg_evidence)
    ev_score = min(0.42, 0.42 * max_ev)

    # 3. Topic conflict penalty (prefer explicit signed override when semantic model has high baseline cosine)
    if has_conflict_override is not None:
        has_conflict = has_conflict_override
    else:
        has_conflict = pos_evidence >= 0.32 and neg_evidence >= 0.32
    conflict_penalty = 0.22 if (has_conflict and not hard_excluded) else 0.0

    # 4. Opaque URL & domain-reliance penalties
    opaque_penalty = 0.22 if is_opaque else 0.0
    num_penalty = 0.07 if (has_numeric_id and informative_token_count <= 3) else 0.0
    domain_reliance = (informative_token_count <= 2 and domain_hint != "neutral")
    domain_penalty = 0.14 if domain_reliance else 0.0

    # 5. Small bonus for explicit unambiguous evidence or hard exclusion
    geo_bonus = 0.06 if geo_status in {"us", "non_us"} else 0.0
    excl_bonus = 0.18 if (hard_excluded and informative_token_count >= 1) else 0.0

    conf = tok_score + ev_score + geo_bonus + excl_bonus - conflict_penalty - opaque_penalty - num_penalty - domain_penalty
    conf = max(0.05, min(0.98, conf))

    level = "high" if conf >= high_thr else ("medium" if conf >= med_thr else "low")
    return ConfidenceResult(
        confidence=round(conf, 4),
        level=level,
        domain_reliance=domain_reliance,
        has_conflict=has_conflict,
    )


def compute_content_confidence(
    extracted_char_count: int,
    pos_evidence: float,
    neg_evidence: float,
    hard_excluded: bool,
    confidence_cfg: Dict[str, object],
    has_conflict_override: bool | None = None,
) -> ConfidenceResult:
    """Estimate reliability of a content-based relevance decision after crawling."""
    high_thr = float(confidence_cfg.get("high_threshold", 0.70))
    med_thr = float(confidence_cfg.get("medium_threshold", 0.45))

    if extracted_char_count >= 1200:
        len_score = 0.45
    elif extracted_char_count >= 400:
        len_score = 0.35
    elif extracted_char_count >= 120:
        len_score = 0.22
    else:
        len_score = 0.08

    max_ev = max(pos_evidence, neg_evidence)
    ev_score = min(0.42, 0.42 * max_ev)
    if has_conflict_override is not None:
        has_conflict = has_conflict_override
    else:
        has_conflict = pos_evidence >= 0.35 and neg_evidence >= 0.35
    conflict_penalty = 0.18 if (has_conflict and not hard_excluded) else 0.0
    excl_bonus = 0.14 if hard_excluded else 0.0

    conf = max(0.15, min(0.98, len_score + ev_score + excl_bonus - conflict_penalty))
    level = "high" if conf >= high_thr else ("medium" if conf >= med_thr else "low")
    return ConfidenceResult(
        confidence=round(conf, 4),
        level=level,
        domain_reliance=False,
        has_conflict=has_conflict,
    )
