"""Unsupervised evaluation, baseline comparisons, annotation sampling, sensitivity, and scale modeling."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from .matcher import classify_target_level
from .preprocessing import ParsedURL, extract_domain
from .recommendations import generate_recommendations
from .scoring import ScoredRecord


def compute_eda_summary(
    targets: Sequence[str],
    match_parsed: Sequence[ParsedURL],
    match_counts: Sequence[int],
    match_all_targets: Sequence[List[str]],
    miss_parsed: Sequence[ParsedURL],
    miss_counts: Sequence[int],
    validation_summary: Dict[str, object],
) -> Dict[str, object]:
    """Reproduce dataset statistics independently from the raw CSVs."""
    target_domains = [extract_domain(t) for t in targets]
    site_targets = sum(1 for t in targets if "/" not in t.strip("/"))
    multi_match_urls = sum(1 for m in match_all_targets if len(m) > 1)
    matched_target_set = {t for m in match_all_targets for t in m}

    match_domains = [p.domain for p in match_parsed]
    miss_domains = [p.domain for p in miss_parsed]

    realtor_urls = sum(1 for d in match_domains if d == "realtor.com")
    realtor_traffic = sum(c for d, c in zip(match_domains, match_counts) if d == "realtor.com")

    match_depths = [p.path_depth for p in match_parsed]
    miss_depths = [p.path_depth for p in miss_parsed]

    match_opaque = sum(1 for p in match_parsed if p.is_opaque)
    miss_opaque = sum(1 for p in miss_parsed if p.is_opaque)

    match_geo = pd.Series([p.geo_status for p in match_parsed]).value_counts().to_dict()
    miss_geo = pd.Series([p.geo_status for p in miss_parsed]).value_counts().to_dict()

    # Check overlapping targets (ancestor-descendant pairs)
    sorted_t = sorted(set(t.lower().strip("/") for t in targets))
    overlapping_pairs = 0
    for i, a in enumerate(sorted_t):
        prefix = a + "/"
        for b in sorted_t[i + 1 :]:
            if b.startswith(prefix):
                overlapping_pairs += 1
            elif not b.startswith(a.split("/")[0]):
                break

    top_match_domains = (
        pd.DataFrame({"domain": match_domains, "count": match_counts})
        .groupby("domain")
        .agg(url_count=("count", "size"), sampled_count=("count", "sum"))
        .sort_values("sampled_count", ascending=False)
        .head(15)
        .reset_index()
        .to_dict(orient="records")
    )
    top_miss_domains = (
        pd.DataFrame({"domain": miss_domains, "count": miss_counts})
        .groupby("domain")
        .agg(url_count=("count", "size"), sampled_count=("count", "sum"))
        .sort_values("sampled_count", ascending=False)
        .head(15)
        .reset_index()
        .to_dict(orient="records")
    )

    level_counts = pd.Series([classify_target_level(t) for t in targets]).value_counts().to_dict()

    return {
        "validation": validation_summary,
        "target_unique_domains": len(set(target_domains)),
        "target_site_level_count": site_targets,
        "target_level_heuristic_counts": level_counts,
        "target_overlapping_pairs": overlapping_pairs,
        "targets_with_observed_matches": len(matched_target_set),
        "targets_without_observed_matches": len(set(targets)) - len(matched_target_set),
        "match_unique_domains": len(set(match_domains)),
        "miss_unique_domains": len(set(miss_domains)),
        "match_multi_target_urls": multi_match_urls,
        "match_all_matched": all(len(m) >= 1 for m in match_all_targets),
        "realtor_match_urls": realtor_urls,
        "realtor_match_traffic": realtor_traffic,
        "realtor_match_traffic_share": round(realtor_traffic / max(1, sum(match_counts)), 4),
        "match_path_depth_mean": round(float(np.mean(match_depths)), 2),
        "match_path_depth_median": float(np.median(match_depths)),
        "miss_path_depth_mean": round(float(np.mean(miss_depths)), 2),
        "miss_path_depth_median": float(np.median(miss_depths)),
        "match_opaque_urls": match_opaque,
        "miss_opaque_urls": miss_opaque,
        "match_geo_distribution": match_geo,
        "miss_geo_distribution": miss_geo,
        "top_match_domains": top_match_domains,
        "top_miss_domains": top_miss_domains,
    }


def _dist_stats(scores: Sequence[float], counts: Sequence[int], bands: Sequence[str]) -> Dict[str, object]:
    arr = np.array(scores, dtype=np.float64)
    wts = np.array(counts, dtype=np.float64)
    w_mean = float(np.sum(arr * wts) / np.sum(wts)) if np.sum(wts) > 0 else 0.0
    band_counts = pd.Series(bands).value_counts().to_dict()
    band_traffic: Dict[str, int] = {"relevant": 0, "review": 0, "irrelevant": 0}
    for b, c in zip(bands, counts):
        band_traffic[b] = band_traffic.get(b, 0) + int(c)
    return {
        "n": len(arr),
        "mean": round(float(np.mean(arr)), 2) if len(arr) else 0.0,
        "median": round(float(np.median(arr)), 2) if len(arr) else 0.0,
        "std": round(float(np.std(arr)), 2) if len(arr) else 0.0,
        "weighted_mean": round(w_mean, 2),
        "p10": round(float(np.percentile(arr, 10)), 1) if len(arr) else 0.0,
        "p90": round(float(np.percentile(arr, 90)), 1) if len(arr) else 0.0,
        "band_url_counts": band_counts,
        "band_traffic_counts": band_traffic,
    }


def evaluate_scores_and_baselines(
    match_records: Sequence[ScoredRecord],
    match_counts: Sequence[int],
    miss_records: Sequence[ScoredRecord],
    miss_counts: Sequence[int],
) -> Dict[str, object]:
    """Compute unsupervised sanity checks, realtor.com split, and baseline comparisons."""
    m_scores = [r.score for r in match_records]
    m_bands = [r.band for r in match_records]
    x_scores = [r.score for r in miss_records]
    x_bands = [r.band for r in miss_records]

    # Without realtor.com
    non_r_idx = [i for i, r in enumerate(match_records) if extract_domain(r.url) != "realtor.com"]
    m_nr_scores = [match_records[i].score for i in non_r_idx]
    m_nr_counts = [match_counts[i] for i in non_r_idx]
    m_nr_bands = [match_records[i].band for i in non_r_idx]

    # Baseline comparison (match vs miss separation as sanity check ONLY, NOT accuracy)
    baselines = {}
    for label, attr in (
        ("keyword_only", "keyword_baseline_score"),
        ("tfidf_only", "tfidf_baseline_score"),
        ("semantic_only", "semantic_baseline_score"),
        ("hybrid_final", "score"),
    ):
        ms = [float(getattr(r, attr)) for r in match_records]
        xs = [float(getattr(r, attr)) for r in miss_records]
        m_mean = float(np.mean(ms))
        x_mean = float(np.mean(xs))
        mw = float(np.sum(np.array(ms) * np.array(match_counts)) / max(1, sum(match_counts)))
        xw = float(np.sum(np.array(xs) * np.array(miss_counts)) / max(1, sum(miss_counts)))
        baselines[label] = {
            "match_mean": round(m_mean, 2),
            "miss_mean": round(x_mean, 2),
            "mean_gap": round(m_mean - x_mean, 2),
            "match_weighted_mean": round(mw, 2),
            "miss_weighted_mean": round(xw, 2),
            "weighted_gap": round(mw - xw, 2),
        }

    # URL-to-content agreement for crawled rows
    crawled = [r for r in list(match_records) + list(miss_records) if r.scored_from == "crawl" and r.content_score is not None]
    if crawled:
        u_arr = np.array([r.url_score for r in crawled], dtype=np.float64)
        c_arr = np.array([r.content_score for r in crawled], dtype=np.float64)
        mae = float(np.mean(np.abs(u_arr - c_arr)))
        # Spearman via rank correlation
        u_rank = pd.Series(u_arr).rank().to_numpy()
        c_rank = pd.Series(c_arr).rank().to_numpy()
        corr = float(np.corrcoef(u_rank, c_rank)[0, 1]) if len(crawled) >= 3 and np.std(u_rank) > 0 and np.std(c_rank) > 0 else None
        url_content_agreement = {
            "crawled_usable_count": len(crawled),
            "mean_abs_diff": round(mae, 2),
            "spearman_corr": round(corr, 4) if corr is not None and not math.isnan(corr) else None,
            "score_increased": int(np.sum(c_arr > u_arr)),
            "score_decreased": int(np.sum(c_arr < u_arr)),
            "note": "Selectively crawled URLs are biased toward uncertainty; do not generalize to all traffic.",
        }
    else:
        url_content_agreement = {
            "crawled_usable_count": 0,
            "mean_abs_diff": None,
            "spearman_corr": None,
            "note": "No live crawled pages in this run (offline URL-only mode or crawl blocked).",
        }

    return {
        "caveat": (
            "No ground-truth relevance labels are provided. Match/miss separation is a sanity check, "
            "NOT supervised accuracy, precision, recall, or F1."
        ),
        "match_distribution": _dist_stats(m_scores, match_counts, m_bands),
        "match_without_realtor_distribution": _dist_stats(m_nr_scores, m_nr_counts, m_nr_bands),
        "miss_distribution": _dist_stats(x_scores, miss_counts, x_bands),
        "baseline_comparison": baselines,
        "url_to_content_agreement": url_content_agreement,
        "supervised_evaluation_status": "pending_independent_human_annotations",
    }


def select_qualitative_examples(
    match_records: Sequence[ScoredRecord],
    miss_records: Sequence[ScoredRecord],
) -> List[Dict[str, object]]:
    """Select diverse real dataset examples for qualitative inspection."""
    combined = [("match", r) for r in match_records] + [("miss", r) for r in miss_records]
    buckets: List[tuple[str, object]] = [
        ("clearly_relevant", lambda lt, r: r.score >= 80 and not r.hard_excluded and r.geo_status != "non_us"),
        ("clearly_irrelevant", lambda lt, r: r.score <= 22 and r.hard_excluded),
        ("borderline_review", lambda lt, r: 45 <= r.score <= 62),
        ("rental_on_res_domain", lambda lt, r: r.domain_hint == "positive" and "rent" in r.top_neg_topic.lower()),
        ("recipe_on_home_domain", lambda lt, r: r.domain_hint == "positive" and "cooking" in r.top_neg_topic.lower()),
        ("commercial_real_estate", lambda lt, r: "commercial" in r.top_neg_topic.lower()),
        ("non_us_geography", lambda lt, r: r.geo_status == "non_us"),
        ("opaque_url", lambda lt, r: r.is_opaque),
    ]
    examples: List[Dict[str, object]] = []
    seen = set()
    for category, pred in buckets:
        found = 0
        for lt, r in combined:
            if r.url in seen:
                continue
            if pred(lt, r):  # type: ignore[operator]
                seen.add(r.url)
                examples.append(
                    {
                        "category": category,
                        "log_source": lt,
                        "url": r.url,
                        "score": r.score,
                        "scored_from": r.scored_from,
                        "confidence": r.confidence,
                        "geo_status": r.geo_status,
                        "reason": r.reason,
                    }
                )
                found += 1
                if found >= 3:
                    break
    return examples


def build_manual_annotation_template(
    match_records: Sequence[ScoredRecord],
    match_counts: Sequence[int],
    miss_records: Sequence[ScoredRecord],
    miss_counts: Sequence[int],
    sample_size: int = 120,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a stratified blind annotation CSV (model predictions separated)."""
    rng = np.random.default_rng(seed)
    rows = []
    for lt, recs, cnts in (("match", match_records, match_counts), ("miss", miss_records, miss_counts)):
        for r, c in zip(recs, cnts):
            rows.append(
                {
                    "log_source": lt,
                    "url": r.url,
                    "sampled_count": int(c),
                    "domain": extract_domain(r.url),
                    "band": r.band,
                    "is_opaque": r.is_opaque,
                    "has_conflict": r.has_conflict,
                    "evidence_available": "url_only" if r.scored_from != "crawl" else "url_and_content",
                }
            )
    df = pd.DataFrame(rows)
    df["stratum"] = df["log_source"] + "_" + df["band"]
    strata = sorted(df["stratum"].unique())
    per_stratum = max(5, sample_size // max(1, len(strata)))
    picks = []
    for st in strata:
        sub = df[df["stratum"] == st]
        k = min(len(sub), per_stratum)
        idx = rng.choice(sub.index.to_numpy(), size=k, replace=False)
        picks.append(df.loc[idx])
    sample = pd.concat(picks, ignore_index=True).head(sample_size)
    # Blind template: omit model score so annotator is unbiased
    out = pd.DataFrame(
        {
            "annotation_id": [f"ANN-{i+1:03d}" for i in range(len(sample))],
            "url": sample["url"],
            "evidence_available": sample["evidence_available"],
            "human_label": "",  # relevant | review | irrelevant
            "reviewer_rationale": "",
            "annotation_status": "pending",
        }
    )
    return out


def run_sensitivity_analysis(
    target_list: Sequence[str],
    match_records: Sequence[ScoredRecord],
    match_counts: Sequence[int],
    match_all_targets: Sequence[List[str]],
    miss_records: Sequence[ScoredRecord],
    miss_counts: Sequence[int],
    base_rec_cfg: Dict[str, object],
    eval_cfg: Dict[str, object],
) -> Dict[str, object]:
    """Evaluate sensitivity across thresholds, penalties, and promotion minimums."""
    sens_cfg = eval_cfg.get("sensitivity") or {}
    rel_thrs = list(sens_cfg.get("relevant_thresholds") or [65, 70, 75, 80])
    irr_pens = list(sens_cfg.get("irrelevant_penalties") or [1.0, 2.0, 3.0])
    min_sec_list = list(sens_cfg.get("min_section_urls") or [3, 5, 8])
    min_site_list = list(sens_cfg.get("min_site_urls") or [10, 20, 30])

    threshold_results = []
    for thr in rel_thrs:
        m_rel_t = sum(c for r, c in zip(match_records, match_counts) if r.score >= thr)
        x_rel_t = sum(c for r, c in zip(miss_records, miss_counts) if r.score >= thr)
        threshold_results.append(
            {
                "relevant_min_score": int(thr),
                "match_relevant_urls": sum(1 for r in match_records if r.score >= thr),
                "match_relevant_traffic": m_rel_t,
                "miss_relevant_urls": sum(1 for r in miss_records if r.score >= thr),
                "miss_relevant_traffic": x_rel_t,
            }
        )

    penalty_results = []
    for pen in irr_pens:
        cfg_copy = dict(base_rec_cfg)
        pri_copy = dict(base_rec_cfg.get("priority") or {})  # type: ignore[arg-type]
        pri_copy["irrelevant_penalty"] = float(pen)
        cfg_copy["priority"] = pri_copy
        bundle = generate_recommendations(
            target_list, match_records, match_counts, match_all_targets, miss_records, miss_counts, cfg_copy
        )
        penalty_results.append(
            {
                "irrelevant_penalty": float(pen),
                "removals": sum(1 for r in bundle.recommendations if r.action == "remove"),
                "additions": sum(1 for r in bundle.recommendations if r.action == "add"),
                "site_adds": sum(1 for r in bundle.recommendations if r.action == "add" and r.level == "site"),
                "section_adds": sum(1 for r in bundle.recommendations if r.action == "add" and r.level == "section"),
                "page_adds": sum(1 for r in bundle.recommendations if r.action == "add" and r.level == "page"),
            }
        )

    section_support_results = []
    for mu in min_sec_list:
        cfg_copy = dict(base_rec_cfg)
        sec_copy = dict(base_rec_cfg.get("section") or {})  # type: ignore[arg-type]
        sec_copy["min_urls"] = int(mu)
        cfg_copy["section"] = sec_copy
        bundle = generate_recommendations(
            target_list, match_records, match_counts, match_all_targets, miss_records, miss_counts, cfg_copy
        )
        section_support_results.append(
            {
                "min_section_urls": int(mu),
                "section_adds": sum(1 for r in bundle.recommendations if r.action == "add" and r.level == "section"),
                "page_adds": sum(1 for r in bundle.recommendations if r.action == "add" and r.level == "page"),
            }
        )

    site_support_results = []
    for mu in min_site_list:
        cfg_copy = dict(base_rec_cfg)
        site_copy = dict(base_rec_cfg.get("site") or {})  # type: ignore[arg-type]
        site_copy["min_urls"] = int(mu)
        cfg_copy["site"] = site_copy
        bundle = generate_recommendations(
            target_list, match_records, match_counts, match_all_targets, miss_records, miss_counts, cfg_copy
        )
        site_support_results.append(
            {
                "min_site_urls": int(mu),
                "site_adds": sum(1 for r in bundle.recommendations if r.action == "add" and r.level == "site"),
                "section_adds": sum(1 for r in bundle.recommendations if r.action == "add" and r.level == "section"),
            }
        )

    return {
        "relevance_thresholds": threshold_results,
        "irrelevant_traffic_penalties": penalty_results,
        "min_section_urls": section_support_results,
        "min_site_urls": site_support_results,
    }


def estimate_production_scale_costs(
    measured_urls_per_sec: float,
    total_bid_requests_scenario: int = 100_000_000,
) -> Dict[str, object]:
    """Consistent resource-based cost & latency model (CPU measured + separate GPU scenario).

    The assignment notes ~100M underlying bid requests (not necessarily daily).
    Modeling 100M requests/day is an explicit sizing assumption.
    """
    cpu_tps = max(1.0, measured_urls_per_sec)
    # Unit pricing assumptions (USD, illustrative cloud on-demand rates)
    cpu_infer_usd_per_hr = 0.17      # e.g., c6i.xlarge (4 vCPU, 8 GB RAM) matching measured CPU BGE
    gpu_instance_usd_per_hr = 0.526  # e.g., g4dn.xlarge (T4 GPU) — separate assumed scenario
    gpu_assumed_tps = 1500.0         # Assumed batched T4 throughput for bge-small-en-v1.5 (NOT measured here)
    cpu_worker_usd_per_hr = 0.085    # e.g., c6i.large class crawler worker
    storage_usd_per_gb_month = 0.023 # Object storage + compressed cache
    egress_usd_per_gb = 0.09         # Outbound HTTP request headers / DNS / overhead
    avg_page_compressed_kb = 18.0
    score_row_kb = 0.5
    crawl_workers = 20
    # Account for robots.txt + redirects (~1.25x requests for cold domains) and >=1.0s/domain politeness
    request_overhead_multiplier = 1.25
    avg_seconds_per_request = 1.2

    scenarios = {
        "low": {"unique_url_ratio": 0.005, "score_cache_hit_rate": 0.85, "crawl_rate": 0.02, "crawl_cache_hit": 0.70, "max_domain_share": 0.10},
        "medium": {"unique_url_ratio": 0.015, "score_cache_hit_rate": 0.70, "crawl_rate": 0.05, "crawl_cache_hit": 0.50, "max_domain_share": 0.15},
        "high": {"unique_url_ratio": 0.040, "score_cache_hit_rate": 0.50, "crawl_rate": 0.10, "crawl_cache_hit": 0.30, "max_domain_share": 0.20},
    }
    out = {}
    for name, s in scenarios.items():
        unique_urls = int(total_bid_requests_scenario * s["unique_url_ratio"])
        new_urls = int(unique_urls * (1.0 - s["score_cache_hit_rate"]))
        # Measured CPU throughput paired with CPU pricing
        cpu_infer_hours = (new_urls / cpu_tps) / 3600.0
        # Separate GPU scenario with explicitly assumed throughput
        gpu_infer_hours = (new_urls / gpu_assumed_tps) / 3600.0

        crawl_candidates = int(new_urls * s["crawl_rate"])
        live_pages = int(crawl_candidates * (1.0 - s["crawl_cache_hit"]))
        total_http_requests = int(live_pages * request_overhead_multiplier)
        # Dual crawl wall-time bound: concurrency-bound vs single-domain 1 req/sec ceiling
        worker_bound_hours = (total_http_requests * avg_seconds_per_request) / crawl_workers / 3600.0
        max_domain_reqs = int(total_http_requests * s["max_domain_share"])
        domain_rate_limit_hours = (max_domain_reqs * 1.0) / 3600.0
        crawl_wall_hours = max(worker_bound_hours, domain_rate_limit_hours)

        daily_storage_gb = (unique_urls * score_row_kb + live_pages * avg_page_compressed_kb) / (1024.0 * 1024.0)
        monthly_storage_gb = daily_storage_gb * 30.0
        monthly_request_overhead_gb = (total_http_requests * 2.0 * 30.0) / (1024.0 * 1024.0)

        monthly_cpu_infer_usd = cpu_infer_hours * 30.0 * cpu_infer_usd_per_hr
        monthly_gpu_infer_usd = gpu_infer_hours * 30.0 * gpu_instance_usd_per_hr
        monthly_crawl_compute_usd = crawl_wall_hours * 30.0 * cpu_worker_usd_per_hr
        monthly_storage_usd = monthly_storage_gb * storage_usd_per_gb_month
        monthly_network_usd = monthly_request_overhead_gb * egress_usd_per_gb

        out[name] = {
            "assumptions": s,
            "unique_urls_per_day": unique_urls,
            "new_urls_requiring_inference": new_urls,
            "cpu_inference_time_minutes_measured_tps": round(cpu_infer_hours * 60.0, 2),
            "gpu_inference_time_minutes_assumed_1500tps": round(gpu_infer_hours * 60.0, 2),
            "crawl_candidates": crawl_candidates,
            "live_pages_fetched": live_pages,
            "total_http_requests_incl_robots_redirects": total_http_requests,
            "crawl_worker_bound_minutes": round(worker_bound_hours * 60.0, 2),
            "crawl_domain_ratelimit_bound_minutes": round(domain_rate_limit_hours * 60.0, 2),
            "estimated_crawl_wall_minutes": round(crawl_wall_hours * 60.0, 2),
            "daily_incremental_storage_mb": round(daily_storage_gb * 1024.0, 1),
            "monthly_cost_breakdown_cpu_usd": {
                "inference_compute_cpu": round(monthly_cpu_infer_usd, 2),
                "crawler_compute": round(monthly_crawl_compute_usd, 2),
                "storage_30d_rolling": round(monthly_storage_usd, 2),
                "network_overhead": round(monthly_network_usd, 2),
                "total_estimated_monthly_usd": round(monthly_cpu_infer_usd + monthly_crawl_compute_usd + monthly_storage_usd + monthly_network_usd, 2),
            },
            "monthly_cost_breakdown_gpu_assumed_usd": {
                "inference_compute_gpu": round(monthly_gpu_infer_usd, 2),
                "crawler_compute": round(monthly_crawl_compute_usd, 2),
                "storage_30d_rolling": round(monthly_storage_usd, 2),
                "network_overhead": round(monthly_network_usd, 2),
                "total_estimated_monthly_usd": round(monthly_gpu_infer_usd + monthly_crawl_compute_usd + monthly_storage_usd + monthly_network_usd, 2),
            },
        }
    return {
        "measured_cpu_url_scoring_throughput_per_sec": round(cpu_tps, 1),
        "assumed_gpu_throughput_per_sec": gpu_assumed_tps,
        "scenario_volume_assumed_per_day": total_bid_requests_scenario,
        "unit_cost_assumptions_usd": {
            "cpu_infer_instance_per_hr": cpu_infer_usd_per_hr,
            "gpu_infer_instance_per_hr": gpu_instance_usd_per_hr,
            "cpu_crawler_per_hr": cpu_worker_usd_per_hr,
            "storage_per_gb_month": storage_usd_per_gb_month,
            "egress_per_gb": egress_usd_per_gb,
            "crawl_workers": crawl_workers,
            "request_overhead_multiplier": request_overhead_multiplier,
            "avg_seconds_per_request": avg_seconds_per_request,
        },
        "note": (
            "The assignment specifies ~100M underlying bid requests (not necessarily per day); "
            "100M/day is an explicit scenario assumption. CPU pricing is paired strictly with "
            "measured CPU throughput; GPU pricing is shown separately with explicitly assumed "
            "batched T4 throughput. Crawl wall time uses max(worker concurrency bound, "
            "max-domain 1 req/sec bound) including robots.txt/redirect overhead."
        ),
        "scenarios": out,
    }
