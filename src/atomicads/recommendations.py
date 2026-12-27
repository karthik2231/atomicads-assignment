"""Precision audit, missed-inventory discovery, and hierarchical target recommendations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from .hierarchy import PrefixNodeStats, build_prefix_stats
from .matcher import TargetPrefixTrie, classify_target_level
from .preprocessing import canonicalize_for_matching, extract_domain
from .scoring import ScoredRecord


@dataclass
class RecommendationItem:
    """Single target-list recommendation (matches required CSV schema + diagnostics)."""

    target: str
    action: str  # "add" | "remove"
    level: str  # "site" | "section" | "page"
    score: int  # 0..100 integer
    url_count: int  # match_log for remove, miss_log for add
    sampled_count: int  # match_log for remove, miss_log for add
    reason: str
    source_kind: str  # "precision_removal" | "missed_discovery" | "replacement_preserve"
    priority: float = 0.0
    preserved_match_urls: int = 0
    preserved_match_traffic: int = 0


@dataclass
class RecommendationBundle:
    """Recommendations, target audit table, low-support review queue, and realtor.com deep dive."""

    recommendations: List[RecommendationItem]
    target_audit_df: pd.DataFrame
    miss_candidates_df: pd.DataFrame
    realtor_summary: Dict[str, object]
    low_support_reviews: List[RecommendationItem] = None  # type: ignore[assignment]


def _audit_existing_targets(
    target_list: Sequence[str],
    match_records: Sequence[ScoredRecord],
    match_counts: Sequence[int],
    match_all_targets: Sequence[List[str]],
) -> tuple[pd.DataFrame, Dict[str, List[int]]]:
    """Compute traffic-weighted relevance audit for every existing target."""
    # Map target -> indices of match_log URLs matched by that target (via exact trie matching)
    target_to_indices: Dict[str, List[int]] = {t: [] for t in target_list}
    for i, matched_list in enumerate(match_all_targets):
        for t in matched_list:
            if t in target_to_indices:
                target_to_indices[t].append(i)

    rows: List[Dict[str, object]] = []
    for t in target_list:
        idxs = target_to_indices[t]
        u_cnt = len(idxs)
        if u_cnt == 0:
            rows.append(
                {
                    "target": t,
                    "domain": extract_domain(t),
                    "level": classify_target_level(t),
                    "url_count": 0,
                    "sampled_count": 0,
                    "weighted_score": None,
                    "relevant_urls": 0,
                    "irrelevant_urls": 0,
                    "uncertain_urls": 0,
                    "relevant_traffic": 0,
                    "irrelevant_traffic": 0,
                    "uncertain_traffic": 0,
                    "relevant_url_ratio": 0.0,
                    "relevant_traffic_ratio": 0.0,
                    "irrelevant_traffic_ratio": 0.0,
                    "uncertain_traffic_ratio": 0.0,
                    "mean_confidence": 0.0,
                    "status": "no_observed_traffic",
                }
            )
            continue

        obs_urls = [match_records[i].url for i in idxs]
        tot_traffic = sum(match_counts[i] for i in idxs)
        w_sum = sum(match_records[i].score * match_counts[i] for i in idxs)
        rel_u = sum(1 for i in idxs if match_records[i].band == "relevant")
        irr_u = sum(1 for i in idxs if match_records[i].band == "irrelevant")
        unc_u = u_cnt - rel_u - irr_u
        rel_t = sum(match_counts[i] for i in idxs if match_records[i].band == "relevant")
        irr_t = sum(match_counts[i] for i in idxs if match_records[i].band == "irrelevant")
        unc_t = tot_traffic - rel_t - irr_t
        mean_conf = sum(match_records[i].confidence for i in idxs) / u_cnt
        w_score = w_sum / tot_traffic if tot_traffic > 0 else 0.0

        rows.append(
            {
                "target": t,
                "domain": extract_domain(t),
                "level": classify_target_level(t, obs_urls),
                "url_count": u_cnt,
                "sampled_count": tot_traffic,
                "weighted_score": round(w_score, 2),
                "relevant_urls": rel_u,
                "irrelevant_urls": irr_u,
                "uncertain_urls": unc_u,
                "relevant_traffic": rel_t,
                "irrelevant_traffic": irr_t,
                "uncertain_traffic": unc_t,
                "relevant_url_ratio": round(rel_u / u_cnt, 4),
                "relevant_traffic_ratio": round(rel_t / tot_traffic, 4) if tot_traffic > 0 else 0.0,
                "irrelevant_traffic_ratio": round(irr_t / tot_traffic, 4) if tot_traffic > 0 else 0.0,
                "uncertain_traffic_ratio": round(unc_t / tot_traffic, 4) if tot_traffic > 0 else 0.0,
                "mean_confidence": round(mean_conf, 4),
                "status": "observed",
            }
        )

    audit_df = pd.DataFrame(rows)
    return audit_df, target_to_indices


def _realtor_deep_dive(
    match_records: Sequence[ScoredRecord],
    match_counts: Sequence[int],
) -> Dict[str, object]:
    idxs = [i for i, r in enumerate(match_records) if extract_domain(r.url) == "realtor.com"]
    if not idxs:
        return {"present": False}
    tot_t = sum(match_counts[i] for i in idxs)
    rel_u = sum(1 for i in idxs if match_records[i].band == "relevant")
    irr_u = sum(1 for i in idxs if match_records[i].band == "irrelevant")
    unc_u = len(idxs) - rel_u - irr_u
    rel_t = sum(match_counts[i] for i in idxs if match_records[i].band == "relevant")
    irr_t = sum(match_counts[i] for i in idxs if match_records[i].band == "irrelevant")
    unc_t = tot_t - rel_t - irr_t
    w_score = sum(match_records[i].score * match_counts[i] for i in idxs) / tot_t if tot_t > 0 else 0.0

    # Top path prefixes on realtor.com
    sec_stats: Dict[str, Dict[str, float]] = {}
    for i in idxs:
        parts = canonicalize_for_matching(match_records[i].url).split("/")
        sec = "/".join(parts[:2]) if len(parts) >= 2 else parts[0]
        d = sec_stats.setdefault(sec, {"urls": 0, "traffic": 0, "w_sum": 0.0, "irr_traffic": 0, "rel_traffic": 0})
        d["urls"] += 1
        d["traffic"] += match_counts[i]
        d["w_sum"] += match_records[i].score * match_counts[i]
        if match_records[i].band == "irrelevant":
            d["irr_traffic"] += match_counts[i]
        elif match_records[i].band == "relevant":
            d["rel_traffic"] += match_counts[i]

    top_sections = []
    for sec, d in sorted(sec_stats.items(), key=lambda x: -x[1]["traffic"])[:10]:
        tr = int(d["traffic"])
        top_sections.append(
            {
                "section": sec,
                "url_count": int(d["urls"]),
                "sampled_count": tr,
                "weighted_score": round(d["w_sum"] / tr, 2) if tr > 0 else 0.0,
                "relevant_traffic": int(d["rel_traffic"]),
                "irrelevant_traffic": int(d["irr_traffic"]),
            }
        )

    return {
        "present": True,
        "url_count": len(idxs),
        "sampled_count": tot_t,
        "share_of_match_urls": round(len(idxs) / max(1, len(match_records)), 4),
        "share_of_match_traffic": round(tot_t / max(1, sum(match_counts)), 4),
        "weighted_score": round(w_score, 2),
        "relevant_urls": rel_u,
        "irrelevant_urls": irr_u,
        "uncertain_urls": unc_u,
        "relevant_traffic": rel_t,
        "irrelevant_traffic": irr_t,
        "uncertain_traffic": unc_t,
        "relevant_traffic_ratio": round(rel_t / tot_t, 4) if tot_t > 0 else 0.0,
        "irrelevant_traffic_ratio": round(irr_t / tot_t, 4) if tot_t > 0 else 0.0,
        "top_sections": top_sections,
    }


def generate_recommendations(
    target_list: Sequence[str],
    match_records: Sequence[ScoredRecord],
    match_counts: Sequence[int],
    match_all_targets: Sequence[List[str]],
    miss_records: Sequence[ScoredRecord],
    miss_counts: Sequence[int],
    rec_cfg: Dict[str, object],
) -> RecommendationBundle:
    """Generate precision removals, replacement preservations, and missed-inventory additions."""
    page_cfg = rec_cfg.get("page") or {}
    sec_cfg = rec_cfg.get("section") or {}
    site_cfg = rec_cfg.get("site") or {}
    pri_cfg = rec_cfg.get("priority") or {}

    irr_pen = float(pri_cfg.get("irrelevant_penalty", 2.0))
    unc_pen = float(pri_cfg.get("uncertain_penalty", 1.0))
    max_per_action = int(rec_cfg.get("max_recommendations_per_action", 250))

    existing_canon_set: Set[str] = {canonicalize_for_matching(t) for t in target_list}
    audit_df, target_to_indices = _audit_existing_targets(
        target_list, match_records, match_counts, match_all_targets
    )
    realtor_summary = _realtor_deep_dive(match_records, match_counts)

    # Exact tries for independent verification of CSV counts
    match_trie_rows = [(canonicalize_for_matching(r.url), c, r) for r, c in zip(match_records, match_counts)]
    miss_trie_rows = [(canonicalize_for_matching(r.url), c, r) for r, c in zip(miss_records, miss_counts)]

    def _count_matching_rows(target_canon: str, rows: List[tuple[str, int, ScoredRecord]]) -> tuple[int, int, float]:
        prefix = target_canon + "/"
        u = 0
        tr = 0
        w_sum = 0.0
        for uc, cnt, rec in rows:
            if uc == target_canon or uc.startswith(prefix):
                u += 1
                tr += cnt
                w_sum += rec.score * cnt
        return u, tr, (w_sum / tr if tr > 0 else 0.0)

    # ------------------------------------------------------------------
    # 1. Precision Audit: Removal recommendations (from match_log)
    # ------------------------------------------------------------------
    removals: List[RecommendationItem] = []
    removed_canon: Set[str] = set()
    replacement_candidates: Dict[str, RecommendationItem] = {}

    preserve_min_score = int(rec_cfg.get("mixed_domain_preserve_min_score", 70))
    preserve_min_traffic = int(rec_cfg.get("mixed_domain_preserve_min_traffic", 10))

    sec_rem_max = float(sec_cfg.get("remove_max_weighted_score", 38))
    sec_rem_irr = float(sec_cfg.get("remove_min_irrelevant_traffic_ratio", 0.70))
    sec_rem_min_u = int(sec_cfg.get("remove_min_urls", 5))
    site_rem_max = float(site_cfg.get("remove_max_weighted_score", 38))
    site_rem_irr = float(site_cfg.get("remove_min_irrelevant_traffic_ratio", 0.70))
    site_rem_min_u = int(site_cfg.get("remove_min_urls", 10))
    page_rem_max = float(page_cfg.get("remove_max_score", 35))
    low_support_reviews: List[RecommendationItem] = []

    for _, row in audit_df.iterrows():
        if row["status"] != "observed":
            continue  # Never remove solely because zero observed traffic
        t = str(row["target"])
        t_canon = canonicalize_for_matching(t)
        lvl = str(row["level"])
        u_cnt = int(row["url_count"])
        tot_t = int(row["sampled_count"])
        w_score = float(row["weighted_score"])
        irr_ratio = float(row["irrelevant_traffic_ratio"])
        rel_t = int(row["relevant_traffic"])
        irr_t = int(row["irrelevant_traffic"])
        mean_conf = float(row["mean_confidence"])

        should_remove = False
        is_low_support_broad = False
        if lvl == "site" and w_score <= site_rem_max and irr_ratio >= site_rem_irr and mean_conf >= 0.45:
            # Allow independently supported non-US sites (e.g. .ca/.uk/.ie) even with <10 URLs
            is_non_us_tld = any(t.lower().endswith(sfx) for sfx in (".ca", ".co.uk", ".uk", ".ie", ".com.au", ".au", ".nz", ".in"))
            if u_cnt >= site_rem_min_u or (is_non_us_tld and u_cnt >= 3):
                should_remove = True
            else:
                is_low_support_broad = True
        elif lvl == "section" and w_score <= sec_rem_max and irr_ratio >= sec_rem_irr and mean_conf >= 0.45:
            if u_cnt >= sec_rem_min_u:
                should_remove = True
            else:
                is_low_support_broad = True
        elif lvl == "page" and w_score <= page_rem_max and mean_conf >= 0.50:
            should_remove = True

        if is_low_support_broad:
            low_support_reviews.append(
                RecommendationItem(
                    target=t,
                    action="remove",
                    level=lvl,
                    score=int(round(max(0.0, min(100.0, w_score)))),
                    url_count=u_cnt,
                    sampled_count=tot_t,
                    reason=(
                        f"Low-support {lvl} removal held for human review: only {u_cnt} observed URL(s) "
                        f"(weighted score {w_score:.1f}/100, {irr_ratio*100:.0f}% irrelevant traffic)."
                    ),
                    source_kind="low_support_review",
                    priority=float(irr_t),
                )
            )
            continue

        if not should_remove:
            continue

        removals.append(
            RecommendationItem(
                target=t,
                action="remove",
                level=lvl,
                score=int(round(max(0.0, min(100.0, w_score)))),
                url_count=u_cnt,
                sampled_count=tot_t,
                reason=(
                    f"Low traffic-weighted relevance ({w_score:.1f}/100); "
                    f"{irr_ratio*100:.0f}% of matched traffic ({irr_t}/{tot_t}) scored irrelevant "
                    f"across {u_cnt} observed URLs."
                ),
                source_kind="precision_removal",
                priority=float(irr_t - 0.5 * rel_t),
            )
        )
        removed_canon.add(t_canon)

        # Mixed-domain preservation: if a broad removed target has meaningful relevant subpaths,
        # propose narrower replacement section/page additions to keep that traffic!
        if lvl in {"site", "section"} and rel_t >= preserve_min_traffic:
            idxs = target_to_indices[t]
            sub_prefix_rows = [
                (match_records[i].url, match_counts[i], match_records[i].score, match_records[i].confidence, match_records[i].band)
                for i in idxs
            ]
            sub_nodes = build_prefix_stats(sub_prefix_rows, max_depth=3)
            for pref, node in sub_nodes.items():
                if pref == t_canon or pref in existing_canon_set:
                    continue
                if node.depth <= t_canon.count("/"):
                    continue
                if node.relevant_traffic >= preserve_min_traffic and node.weighted_score >= preserve_min_score and node.relevant_traffic_ratio >= 0.85:
                    # Prefer section over deeper child if section already pure
                    miss_u, miss_t, miss_ws = _count_matching_rows(pref, miss_trie_rows)
                    if pref not in replacement_candidates:
                        rep_score = int(round(max(0.0, min(100.0, node.weighted_score))))
                        replacement_candidates[pref] = RecommendationItem(
                            target=pref,
                            action="add",
                            level="section" if node.level == "section" else "page",
                            score=rep_score,
                            url_count=miss_u,
                            sampled_count=miss_t,
                            reason=(
                                f"Replacement to preserve {node.relevant_traffic} relevant matched "
                                f"sampled requests ({node.url_count} URLs, score {rep_score}/100) "
                                f"after removing broader target '{t}'."
                            ),
                            source_kind="replacement_preserve",
                            priority=float(node.relevant_traffic + miss_t),
                            preserved_match_urls=node.url_count,
                            preserved_match_traffic=node.relevant_traffic,
                        )

    removals.sort(key=lambda x: (-x.priority, -x.sampled_count, x.target))
    # Suppress ineffective removals whose surviving existing ancestor in T_new still matches them
    effective_removals: List[RecommendationItem] = []
    surviving_existing = existing_canon_set - removed_canon
    for rem in removals:
        rc = canonicalize_for_matching(rem.target)
        parts = rc.split("/")
        has_surviving_ancestor = any(
            "/".join(parts[:k]) in surviving_existing for k in range(len(parts) - 1, 0, -1)
        )
        if has_surviving_ancestor:
            # Removing a descendant alone has no effect while its broader ancestor remains active
            removed_canon.discard(rc)
            continue
        effective_removals.append(rem)
    removals = effective_removals[:max_per_action]

    # ------------------------------------------------------------------
    # 2. Missed Inventory Discovery (from miss_log via prefix tree)
    # ------------------------------------------------------------------
    miss_rows_for_tree = [
        (r.url, c, r.score, r.confidence, r.band)
        for r, c in zip(miss_records, miss_counts)
    ]
    miss_nodes = build_prefix_stats(miss_rows_for_tree, max_depth=3)

    site_min_u = int(site_cfg.get("min_urls", 20))
    site_min_ws = float(site_cfg.get("min_weighted_score", 82))
    site_min_rt = float(site_cfg.get("min_relevant_traffic_ratio", 0.90))
    site_min_ru = float(site_cfg.get("min_relevant_url_ratio", 0.85))

    sec_min_u = int(sec_cfg.get("min_urls", 5))
    sec_min_ws = float(sec_cfg.get("min_weighted_score", 78))
    sec_min_rt = float(sec_cfg.get("min_relevant_traffic_ratio", 0.85))
    sec_min_ru = float(sec_cfg.get("min_relevant_url_ratio", 0.75))

    page_min_score = int(page_cfg.get("add_min_score", 80))
    page_min_conf = float(page_cfg.get("add_min_confidence", 0.55))

    def _is_covered_by_retained_target(pref: str) -> bool:
        parts = pref.split("/")
        for k in range(len(parts), 0, -1):
            anc = "/".join(parts[:k])
            if anc in existing_canon_set and anc not in removed_canon:
                return True
        return False

    candidate_site_add: Set[str] = set()
    candidate_sec_add: Set[str] = set()
    additions: List[RecommendationItem] = []
    cand_rows_diag: List[Dict[str, object]] = []

    # Sort shallow-to-deep so broader approved sites/sections suppress redundant children
    for pref in sorted(miss_nodes.keys(), key=lambda p: (p.count("/"), -miss_nodes[p].relevant_traffic)):
        node = miss_nodes[pref]
        priority = node.relevant_traffic - irr_pen * node.irrelevant_traffic - unc_pen * node.uncertain_traffic

        if node.relevant_traffic > 0:
            cand_rows_diag.append(
                {
                    "prefix": pref,
                    "level": node.level,
                    "url_count": node.url_count,
                    "sampled_count": node.total_traffic,
                    "weighted_score": round(node.weighted_score, 2),
                    "relevant_urls": node.relevant_urls,
                    "irrelevant_urls": node.irrelevant_urls,
                    "uncertain_urls": node.uncertain_urls,
                    "relevant_traffic": node.relevant_traffic,
                    "irrelevant_traffic": node.irrelevant_traffic,
                    "uncertain_traffic": node.uncertain_traffic,
                    "relevant_traffic_ratio": round(node.relevant_traffic_ratio, 4),
                    "relevant_url_ratio": round(node.relevant_url_ratio, 4),
                    "mean_confidence": round(node.mean_confidence, 4),
                    "priority": round(priority, 2),
                }
            )

        if pref in existing_canon_set and pref not in removed_canon:
            continue
        if pref in removed_canon:
            continue
        if _is_covered_by_retained_target(pref):
            continue

        # Check if already covered by an approved broader addition
        covered_by_add = False
        parts = pref.split("/")
        for k in range(len(parts) - 1, 0, -1):
            anc = "/".join(parts[:k])
            if anc in candidate_site_add or anc in candidate_sec_add:
                covered_by_add = True
                break
        if covered_by_add:
            continue

        # Site promotion (conservative)
        if (
            node.level == "site"
            and node.url_count >= site_min_u
            and node.weighted_score >= site_min_ws
            and node.relevant_traffic_ratio >= site_min_rt
            and node.relevant_url_ratio >= site_min_ru
            and priority > 0
        ):
            candidate_site_add.add(pref)
            additions.append(
                RecommendationItem(
                    target=pref,
                    action="add",
                    level="site",
                    score=int(round(max(0.0, min(100.0, node.weighted_score)))),
                    url_count=node.url_count,
                    sampled_count=node.total_traffic,
                    reason=(
                        f"Consistent relevant site: {node.relevant_urls}/{node.url_count} URLs "
                        f"and {node.relevant_traffic_ratio*100:.0f}% of traffic relevant "
                        f"(weighted score {node.weighted_score:.1f}/100)."
                    ),
                    source_kind="missed_discovery",
                    priority=priority,
                )
            )
            continue

        # Section promotion (conservative)
        if (
            node.level == "section"
            and node.url_count >= sec_min_u
            and node.weighted_score >= sec_min_ws
            and node.relevant_traffic_ratio >= sec_min_rt
            and node.relevant_url_ratio >= sec_min_ru
            and priority > 0
        ):
            candidate_sec_add.add(pref)
            additions.append(
                RecommendationItem(
                    target=pref,
                    action="add",
                    level="section",
                    score=int(round(max(0.0, min(100.0, node.weighted_score)))),
                    url_count=node.url_count,
                    sampled_count=node.total_traffic,
                    reason=(
                        f"High-purity relevant section: {node.relevant_urls}/{node.url_count} URLs "
                        f"and {node.relevant_traffic_ratio*100:.0f}% of traffic relevant "
                        f"(weighted score {node.weighted_score:.1f}/100)."
                    ),
                    source_kind="missed_discovery",
                    priority=priority,
                )
            )
            continue

    # Page-level additions for high-confidence relevant missed URLs not covered by promoted site/section
    selected_add_canons: Set[str] = {canonicalize_for_matching(a.target) for a in additions}
    for rec, cnt in sorted(zip(miss_records, miss_counts), key=lambda x: (-x[0].score, -x[1], x[0].url)):
        if rec.score < page_min_score or rec.confidence < page_min_conf or rec.hard_excluded:
            continue
        uc = canonicalize_for_matching(rec.url)
        if "/" not in uc:
            continue
        if uc in existing_canon_set or uc in removed_canon or uc in selected_add_canons:
            continue
        if _is_covered_by_retained_target(uc):
            continue
        parts = uc.split("/")
        if any("/".join(parts[:k]) in (candidate_site_add | candidate_sec_add) for k in range(len(parts) - 1, 0, -1)):
            continue
        selected_add_canons.add(uc)
        additions.append(
            RecommendationItem(
                target=rec.url,
                action="add",
                level="page",
                score=rec.score,
                url_count=1,
                sampled_count=int(cnt),
                reason=f"High-relevance missed page ({rec.score}/100, conf {rec.confidence:.2f}): {rec.reason}",
                source_kind="missed_discovery",
                priority=float(cnt) * (rec.score / 100.0),
            )
        )

    # Merge replacement preservations (deduplicated against missed_discovery additions)
    for pref, rep in sorted(replacement_candidates.items(), key=lambda x: -x[1].preserved_match_traffic):
        if pref in selected_add_canons or pref in removed_canon:
            continue
        if any("/".join(pref.split("/")[:k]) in selected_add_canons for k in range(pref.count("/"), 0, -1)):
            continue
        selected_add_canons.add(pref)
        additions.append(rep)

    additions.sort(key=lambda x: (-x.priority, -x.sampled_count, x.target))
    # Cap additions cleanly while preserving replacement targets
    replacements = [a for a in additions if a.source_kind == "replacement_preserve"]
    discoveries = [a for a in additions if a.source_kind == "missed_discovery"]
    final_additions = replacements + discoveries[: max(0, max_per_action - len(replacements))]

    # Independent verification: ensure no contradictory add/remove on exact same canonical target
    rem_set = {canonicalize_for_matching(r.target) for r in removals}
    final_additions = [a for a in final_additions if canonicalize_for_matching(a.target) not in rem_set]

    all_recs = removals + final_additions
    miss_candidates_df = pd.DataFrame(cand_rows_diag)
    if not miss_candidates_df.empty:
        miss_candidates_df = miss_candidates_df.sort_values("priority", ascending=False).reset_index(drop=True)

    return RecommendationBundle(
        recommendations=all_recs,
        target_audit_df=audit_df,
        miss_candidates_df=miss_candidates_df,
        realtor_summary=realtor_summary,
        low_support_reviews=low_support_reviews,
    )
