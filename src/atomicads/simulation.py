"""Counterfactual replay simulator: T_new = (T_old - R) U A."""

from __future__ import annotations

from typing import Dict, List, Sequence

from .matcher import TargetPrefixTrie
from .preprocessing import canonicalize_for_matching
from .recommendations import RecommendationItem
from .scoring import ScoredRecord


def simulate_target_changes(
    old_targets: Sequence[str],
    recommendations: Sequence[RecommendationItem],
    match_records: Sequence[ScoredRecord],
    match_counts: Sequence[int],
    miss_records: Sequence[ScoredRecord],
    miss_counts: Sequence[int],
) -> Dict[str, object]:
    """Replay all match + miss URLs against T_old and T_new using exact trie matching.

    All precision/recall figures reported here are explicitly score-based estimates,
    NOT ground-truth labels or proven business outcomes.
    """
    removals = {canonicalize_for_matching(r.target) for r in recommendations if r.action == "remove"}
    additions = [r.target for r in recommendations if r.action == "add"]

    old_trie = TargetPrefixTrie(old_targets)
    new_targets: List[str] = [t for t in old_targets if canonicalize_for_matching(t) not in removals]
    existing_new_canon = {canonicalize_for_matching(t) for t in new_targets}
    redundant_additions = 0
    for a in additions:
        ac = canonicalize_for_matching(a)
        if ac in existing_new_canon:
            redundant_additions += 1
            continue
        new_targets.append(a)
        existing_new_canon.add(ac)

    new_trie = TargetPrefixTrie(new_targets)

    # Check ineffective removals (URLs still matched by a surviving ancestor)
    ineffective_removals = 0
    for r in recommendations:
        if r.action != "remove":
            continue
        rc = canonicalize_for_matching(r.target)
        # If an ancestor remains in T_new, this removal has no effect on its subtree
        parts = rc.split("/")
        if any(new_trie.match("/".join(parts[:k])).matched for k in range(len(parts) - 1, 0, -1)):
            ineffective_removals += 1

    # Combined replay
    old_cap_urls = new_cap_urls = 0
    old_cap_traffic = new_cap_traffic = 0

    rel_retained_t = rel_lost_t = irr_removed_t = unc_removed_t = 0
    rel_recovered_t = irr_introduced_t = unc_introduced_t = 0
    old_rel_t = old_irr_t = old_unc_t = 0
    new_rel_t = new_irr_t = new_unc_t = 0
    total_rel_t = total_irr_t = total_unc_t = 0

    all_pairs = list(zip(match_records, match_counts)) + list(zip(miss_records, miss_counts))
    for rec, cnt in all_pairs:
        c = int(cnt)
        if rec.band == "relevant":
            total_rel_t += c
        elif rec.band == "irrelevant":
            total_irr_t += c
        else:
            total_unc_t += c

        m_old = old_trie.match(rec.url).matched
        m_new = new_trie.match(rec.url).matched

        if m_old:
            old_cap_urls += 1
            old_cap_traffic += c
            if rec.band == "relevant":
                old_rel_t += c
            elif rec.band == "irrelevant":
                old_irr_t += c
            else:
                old_unc_t += c

        if m_new:
            new_cap_urls += 1
            new_cap_traffic += c
            if rec.band == "relevant":
                new_rel_t += c
            elif rec.band == "irrelevant":
                new_irr_t += c
            else:
                new_unc_t += c

        if m_old and m_new and rec.band == "relevant":
            rel_retained_t += c
        elif m_old and not m_new:
            if rec.band == "relevant":
                rel_lost_t += c
            elif rec.band == "irrelevant":
                irr_removed_t += c
            else:
                unc_removed_t += c
        elif not m_old and m_new:
            if rec.band == "relevant":
                rel_recovered_t += c
            elif rec.band == "irrelevant":
                irr_introduced_t += c
            else:
                unc_introduced_t += c

    def _safe_div(a: float, b: float) -> float:
        return round(a / b, 4) if b > 0 else 0.0

    # Score-based precision (excluding uncertain vs treating uncertain as non-relevant)
    old_decided_t = old_rel_t + old_irr_t
    new_decided_t = new_rel_t + new_irr_t

    return {
        "disclaimer": (
            "Score-based counterfactual estimates on the supplied top-page sample only. "
            "NOT ground-truth accuracy, recall, or production business outcomes."
        ),
        "old_target_count": len(old_targets),
        "new_target_count": len(new_targets),
        "removals_count": sum(1 for r in recommendations if r.action == "remove"),
        "additions_count": sum(1 for r in recommendations if r.action == "add"),
        "redundant_additions": redundant_additions,
        "ineffective_removals": ineffective_removals,
        "old_captured_urls": old_cap_urls,
        "new_captured_urls": new_cap_urls,
        "old_captured_traffic": old_cap_traffic,
        "new_captured_traffic": new_cap_traffic,
        "relevant_traffic_retained": rel_retained_t,
        "relevant_traffic_lost": rel_lost_t,
        "irrelevant_traffic_removed": irr_removed_t,
        "uncertain_traffic_removed": unc_removed_t,
        "relevant_traffic_recovered": rel_recovered_t,
        "irrelevant_traffic_introduced": irr_introduced_t,
        "uncertain_traffic_introduced": unc_introduced_t,
        "remaining_uncertain_captured_traffic": new_unc_t,
        "estimated_precision_decided_old": _safe_div(old_rel_t, old_decided_t),
        "estimated_precision_decided_new": _safe_div(new_rel_t, new_decided_t),
        "estimated_precision_strict_old": _safe_div(old_rel_t, old_cap_traffic),
        "estimated_precision_strict_new": _safe_div(new_rel_t, new_cap_traffic),
        "estimated_recall_old": _safe_div(old_rel_t, total_rel_t),
        "estimated_recall_new": _safe_div(new_rel_t, total_rel_t),
        "net_relevant_traffic_change": rel_recovered_t - rel_lost_t,
        "net_irrelevant_traffic_change": irr_introduced_t - irr_removed_t,
        "old_relevant_traffic": old_rel_t,
        "new_relevant_traffic": new_rel_t,
        "old_irrelevant_traffic": old_irr_t,
        "new_irrelevant_traffic": new_irr_t,
    }
