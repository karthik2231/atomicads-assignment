"""End-to-end Contextual Targeting Feedback Loop pipeline and output validator."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yaml

from .cache import CrawlCache
from .crawler import CrawlStats, SelectiveCrawler, allocate_crawl_budget, select_crawl_candidates
from .data_loader import load_datasets
from .evaluation import (
    build_manual_annotation_template,
    compute_eda_summary,
    estimate_production_scale_costs,
    evaluate_scores_and_baselines,
    run_sensitivity_analysis,
    select_qualitative_examples,
)
from .matcher import TargetPrefixTrie
from .preprocessing import URLPreprocessor, canonicalize_for_matching
from .recommendations import generate_recommendations
from .reporting import generate_plots
from .scoring import HybridRelevanceScorer, ScoredRecord
from .simulation import simulate_target_changes

logger = logging.getLogger(__name__)


def load_yaml(path: str | Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _records_to_diagnostics_df(records: List[ScoredRecord], counts: List[int], matched_targets: Optional[List[str]] = None) -> pd.DataFrame:
    rows = []
    for i, (r, c) in enumerate(zip(records, counts)):
        d = asdict(r)
        d["sampled_count"] = int(c)
        if matched_targets is not None:
            d["matched_target"] = matched_targets[i]
        rows.append(d)
    return pd.DataFrame(rows)


def run_pipeline(
    data_dir: str | Path,
    output_dir: str | Path,
    config_path: str | Path,
    crawl_enabled: Optional[bool] = None,
    crawl_budget: Optional[int] = None,
    device_override: Optional[str] = None,
    seed_override: Optional[int] = None,
    preprocessor_factory=URLPreprocessor,
    scorer_factory=HybridRelevanceScorer,
    cache_factory=CrawlCache,
    crawler_factory=SelectiveCrawler,
) -> Dict[str, object]:
    """Execute the full Contextual Targeting Feedback Loop pipeline."""
    t_start = time.perf_counter()
    settings = load_yaml(config_path)
    paths_cfg = settings.get("paths") or {}
    campaign_path = Path(str(paths_cfg.get("campaign_config", "config/campaign.yaml")))
    campaign_cfg = load_yaml(campaign_path)

    out_dir = Path(output_dir)
    eval_dir = out_dir / "evaluation"
    diag_dir = out_dir / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    seed = int(seed_override if seed_override is not None else (settings.get("project") or {}).get("seed", 42))

    # Phase 1: Load & Validate Datasets
    t0 = time.perf_counter()
    bundle = load_datasets(
        data_dir=data_dir,
        target_filename=str(paths_cfg.get("target_list", "target_list.csv")),
        match_filename=str(paths_cfg.get("match_log", "match_log.csv")),
        miss_filename=str(paths_cfg.get("miss_log", "miss_log.csv")),
    )
    t_load = time.perf_counter() - t0

    target_list = bundle.targets["target"].tolist()
    match_urls = bundle.matches["url"].tolist()
    match_counts = bundle.matches["sampled_count"].astype(int).tolist()
    miss_urls = bundle.misses["url"].tolist()
    miss_counts = bundle.misses["sampled_count"].astype(int).tolist()

    # Phase 2: URL Preprocessing & Exact Prefix Trie Matching
    t0 = time.perf_counter()
    preprocessor = preprocessor_factory(campaign_cfg)
    match_parsed = [preprocessor.parse(u) for u in match_urls]
    miss_parsed = [preprocessor.parse(u) for u in miss_urls]

    trie = TargetPrefixTrie(target_list)
    match_results = [trie.match(u) for u in match_urls]
    miss_results = [trie.match(u) for u in miss_urls]
    match_longest = [m.longest_target or "" for m in match_results]
    match_all = [m.all_targets for m in match_results]
    t_prep = time.perf_counter() - t0

    eda_summary = compute_eda_summary(
        targets=target_list,
        match_parsed=match_parsed,
        match_counts=match_counts,
        match_all_targets=match_all,
        miss_parsed=miss_parsed,
        miss_counts=miss_counts,
        validation_summary=bundle.validation_summary,
    )
    eda_summary["miss_any_matched_existing_target"] = any(m.matched for m in miss_results)

    # Phases 3-5: Baselines + Hybrid Relevance Scoring
    t0 = time.perf_counter()
    scorer = scorer_factory(campaign_cfg, settings, device_override=device_override)
    t_model_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    match_records = scorer.score_urls(match_parsed)
    miss_records = scorer.score_urls(miss_parsed)
    t_score = time.perf_counter() - t0

    import platform
    import sys

    # Phases 6-7: Selective Crawling & Content Extraction (shared traffic scale + balanced log allocation)
    crawler_cfg = dict(settings.get("crawler") or {})
    do_crawl = bool(crawler_cfg.get("enabled", False)) if crawl_enabled is None else bool(crawl_enabled)
    if crawl_budget is not None:
        crawler_cfg["budget"] = int(crawl_budget)

    global_max_cnt = max(1, max(match_counts + miss_counts) if (match_counts or miss_counts) else 1)
    match_cands = select_crawl_candidates(match_records, match_counts, "match", crawler_cfg, global_max_count=global_max_cnt)
    miss_cands = select_crawl_candidates(miss_records, miss_counts, "miss", crawler_cfg, global_max_count=global_max_cnt)
    all_cands = match_cands + miss_cands
    # Preserve pre-crawl eligibility metadata BEFORE any rescoring occurs
    for c in all_cands:
        c.record.original_crawl_eligible = True
        c.record.original_crawl_triggers = c.reason
        c.record.crawl_priority = c.priority
    budget = int(crawler_cfg.get("budget", 250))
    match_share = float(crawler_cfg.get("match_budget_share", 0.40))
    chosen_cands = allocate_crawl_budget(match_cands, miss_cands, budget, match_budget_share=match_share)

    crawl_stats = CrawlStats(
        evaluated=len(match_records) + len(miss_records),
        selected=len(all_cands),
        selected_match=len(match_cands),
        selected_miss=len(miss_cands),
        deferred_budget=len(all_cands),
        deferred_match=len(match_cands),
        deferred_miss=len(miss_cands),
        enabled=do_crawl,
    )
    for c in all_cands:
        for r in c.reason.split(","):
            crawl_stats.reasons_breakdown[r] = crawl_stats.reasons_breakdown.get(r, 0) + 1

    if do_crawl and chosen_cands:
        cache = cache_factory(str(paths_cfg.get("cache_db", "cache/crawl_cache.sqlite")))
        try:
            crawler = crawler_factory(cache, crawler_cfg)
            crawled_entries, live_stats = crawler.crawl_batch(
                chosen_cands,
                total_eligible_match=len(match_cands),
                total_eligible_miss=len(miss_cands),
            )
            live_stats.evaluated = len(match_records) + len(miss_records)
            crawl_stats = live_stats
            parsed_map = {p.original_url: p for p in match_parsed + miss_parsed}
            for cand in chosen_cands:
                entry = crawled_entries.get(cand.record.url)
                if entry is None:
                    continue
                body_clean = (entry.extracted_text or "").strip()
                if entry.crawl_status == "ok" and body_clean:
                    old_band = cand.record.band
                    scorer.rescore_with_content(
                        cand.record,
                        parsed_map[cand.record.url],
                        entry.title,
                        entry.headings,
                        body_clean,
                    )
                    crawl_stats.rescored_ok += 1
                    if cand.log_type == "match":
                        crawl_stats.rescored_ok_match += 1
                    else:
                        crawl_stats.rescored_ok_miss += 1
                    if cand.record.band != old_band:
                        crawl_stats.band_changes += 1
                else:
                    fail_label = "empty_extraction" if entry.crawl_status == "ok" else entry.crawl_status
                    cand.record.scored_from = "crawl_failed"
                    cand.record.reason = f"{cand.record.reason} (Crawl failed: {fail_label}; retained URL score.)"
                    crawl_stats.rescored_failed += 1
                    if cand.log_type == "match":
                        crawl_stats.rescored_failed_match += 1
                    else:
                        crawl_stats.rescored_failed_miss += 1
            crawl_stats.crawl_percentage = round(
                crawl_stats.attempted / max(1, crawl_stats.evaluated) * 100.0, 2
            )
        finally:
            cache.close()

    # Phases 8-9: Precision Audit & Missed-Inventory Recommendations
    t0 = time.perf_counter()
    rec_cfg = settings.get("recommendations") or {}
    rec_bundle = generate_recommendations(
        target_list=target_list,
        match_records=match_records,
        match_counts=match_counts,
        match_all_targets=match_all,
        miss_records=miss_records,
        miss_counts=miss_counts,
        rec_cfg=rec_cfg,
    )
    t_rec = time.perf_counter() - t0

    # Phase 10: Counterfactual Replay Simulation
    sim_summary = simulate_target_changes(
        old_targets=target_list,
        recommendations=rec_bundle.recommendations,
        match_records=match_records,
        match_counts=match_counts,
        miss_records=miss_records,
        miss_counts=miss_counts,
    )

    # Phase 11: Evaluation, Qualitative Examples, Annotation Template, Sensitivity
    eval_summary = evaluate_scores_and_baselines(match_records, match_counts, miss_records, miss_counts)
    qual_examples = select_qualitative_examples(match_records, miss_records)
    ann_size = int((settings.get("evaluation") or {}).get("annotation_sample_size", 120))
    ann_df = build_manual_annotation_template(match_records, match_counts, miss_records, miss_counts, sample_size=ann_size, seed=seed)
    sens_summary = run_sensitivity_analysis(
        target_list, match_records, match_counts, match_all, miss_records, miss_counts, rec_cfg, settings.get("evaluation") or {}
    )

    total_urls = len(match_records) + len(miss_records)
    urls_per_sec = total_urls / max(1e-6, t_score)
    scale_summary = estimate_production_scale_costs(urls_per_sec)

    # Phase 14: Write Exact Required Submission CSVs
    scored_matches_df = pd.DataFrame(
        {
            "url": [r.url for r in match_records],
            "score": [int(r.score) for r in match_records],
            "scored_from": [r.scored_from for r in match_records],
            "reason": [r.reason for r in match_records],
            "matched_target": match_longest,
        }
    )
    scored_misses_df = pd.DataFrame(
        {
            "url": [r.url for r in miss_records],
            "score": [int(r.score) for r in miss_records],
            "scored_from": [r.scored_from for r in miss_records],
            "reason": [r.reason for r in miss_records],
        }
    )
    recommendations_df = pd.DataFrame(
        [
            {
                "target": r.target,
                "action": r.action,
                "level": r.level,
                "score": int(r.score),
                "url_count": int(r.url_count),
                "sampled_count": int(r.sampled_count),
                "reason": r.reason,
            }
            for r in rec_bundle.recommendations
        ],
        columns=["target", "action", "level", "score", "url_count", "sampled_count", "reason"],
    )

    scored_matches_df.to_csv(out_dir / "scored_matches.csv", index=False)
    scored_misses_df.to_csv(out_dir / "scored_misses.csv", index=False)
    recommendations_df.to_csv(out_dir / "recommendations.csv", index=False)

    # Save diagnostics
    _records_to_diagnostics_df(match_records, match_counts, match_longest).to_csv(
        diag_dir / "match_diagnostics.csv", index=False
    )
    _records_to_diagnostics_df(miss_records, miss_counts).to_csv(
        diag_dir / "miss_diagnostics.csv", index=False
    )
    rec_bundle.target_audit_df.to_csv(diag_dir / "target_audit.csv", index=False)
    rec_bundle.miss_candidates_df.to_csv(diag_dir / "miss_candidates.csv", index=False)
    pd.DataFrame([asdict(r) for r in rec_bundle.recommendations]).to_csv(
        diag_dir / "recommendations_diagnostics.csv", index=False
    )
    pd.DataFrame([asdict(r) for r in (rec_bundle.low_support_reviews or [])]).to_csv(
        diag_dir / "low_support_review.csv", index=False
    )
    # Proposed target list (T_new = (T_old - removals) U additions)
    rem_set_canon = {canonicalize_for_matching(r.target) for r in rec_bundle.recommendations if r.action == "remove"}
    new_t_list = [t for t in target_list if canonicalize_for_matching(t) not in rem_set_canon]
    seen_new = {canonicalize_for_matching(t) for t in new_t_list}
    for r in rec_bundle.recommendations:
        if r.action == "add" and canonicalize_for_matching(r.target) not in seen_new:
            new_t_list.append(r.target)
            seen_new.add(canonicalize_for_matching(r.target))
    pd.DataFrame({"target": new_t_list}).to_csv(diag_dir / "proposed_target_list.csv", index=False)
    ann_df.to_csv(eval_dir / "manual_annotation_template.csv", index=False)

    # Save plots
    plots = generate_plots(
        eval_dir, match_parsed, match_counts, miss_parsed, miss_counts, match_records, miss_records, eval_summary
    )

    t_total = time.perf_counter() - t_start
    benchmark = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "embedding_backend": scorer.semantic_scorer.backend,
        "tfidf_backend": scorer.tfidf_scorer.backend,
        "device": scorer.semantic_scorer.device,
        "load_seconds": round(t_load, 3),
        "preprocess_and_match_seconds": round(t_prep, 3),
        "model_load_seconds": round(t_model_load, 3),
        "scoring_seconds": round(t_score, 3),
        "urls_per_second": round(urls_per_sec, 1),
        "recommendation_seconds": round(t_rec, 3),
        "total_pipeline_seconds": round(t_total, 3),
    }

    # Save JSON summaries
    def _dump(name: str, obj: object) -> None:
        with open(eval_dir / name, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)

    _dump("eda_summary.json", eda_summary)
    _dump("eval_summary.json", eval_summary)
    _dump("crawl_stats.json", asdict(crawl_stats))
    _dump("realtor_deep_dive.json", rec_bundle.realtor_summary)
    _dump("simulation_summary.json", sim_summary)
    _dump("qualitative_examples.json", qual_examples)
    _dump("sensitivity_analysis.json", sens_summary)
    _dump("scale_and_cost_estimates.json", scale_summary)
    _dump("benchmark.json", benchmark)

    validation = validate_outputs(data_dir, out_dir)
    _dump("output_validation.json", validation)

    return {
        "benchmark": benchmark,
        "eda": eda_summary,
        "evaluation": eval_summary,
        "crawl_stats": asdict(crawl_stats),
        "realtor": rec_bundle.realtor_summary,
        "simulation": sim_summary,
        "validation": validation,
        "plots": plots,
        "recommendation_counts": {
            "total": len(rec_bundle.recommendations),
            "remove": sum(1 for r in rec_bundle.recommendations if r.action == "remove"),
            "add": sum(1 for r in rec_bundle.recommendations if r.action == "add"),
            "add_site": sum(1 for r in rec_bundle.recommendations if r.action == "add" and r.level == "site"),
            "add_section": sum(1 for r in rec_bundle.recommendations if r.action == "add" and r.level == "section"),
            "add_page": sum(1 for r in rec_bundle.recommendations if r.action == "add" and r.level == "page"),
            "replacements": sum(1 for r in rec_bundle.recommendations if r.source_kind == "replacement_preserve"),
        },
    }


def validate_outputs(data_dir: str | Path, output_dir: str | Path) -> Dict[str, object]:
    """Independently verify all required output CSV schemas, values, and counts."""
    base_in = Path(data_dir)
    base_out = Path(output_dir)

    errors: List[str] = []
    targets = pd.read_csv(base_in / "target_list.csv", dtype=str, keep_default_na=False)
    matches = pd.read_csv(base_in / "match_log.csv", dtype={"url": str}, keep_default_na=False)
    misses = pd.read_csv(base_in / "miss_log.csv", dtype={"url": str}, keep_default_na=False)

    sm = pd.read_csv(base_out / "scored_matches.csv", dtype={"url": str, "scored_from": str, "reason": str, "matched_target": str}, keep_default_na=False)
    sx = pd.read_csv(base_out / "scored_misses.csv", dtype={"url": str, "scored_from": str, "reason": str}, keep_default_na=False)
    rec = pd.read_csv(base_out / "recommendations.csv", dtype={"target": str, "action": str, "level": str, "reason": str}, keep_default_na=False)

    # 1. Exact columns
    if list(sm.columns) != ["url", "score", "scored_from", "reason", "matched_target"]:
        errors.append(f"scored_matches columns invalid: {list(sm.columns)}")
    if list(sx.columns) != ["url", "score", "scored_from", "reason"]:
        errors.append(f"scored_misses columns invalid: {list(sx.columns)}")
    if list(rec.columns) != ["target", "action", "level", "score", "url_count", "sampled_count", "reason"]:
        errors.append(f"recommendations columns invalid: {list(rec.columns)}")

    # 2. Row counts and URL preservation
    if len(sm) != len(matches):
        errors.append(f"scored_matches row count {len(sm)} != {len(matches)}")
    elif (sm["url"].values != matches["url"].values).any():
        errors.append("scored_matches URLs do not match match_log.csv exactly")

    if len(sx) != len(misses):
        errors.append(f"scored_misses row count {len(sx)} != {len(misses)}")
    elif (sx["url"].values != misses["url"].values).any():
        errors.append("scored_misses URLs do not match miss_log.csv exactly")

    # 3. Valid integer scores & scored_from
    valid_sf = {"url", "crawl", "crawl_failed"}
    for name, df in (("scored_matches", sm), ("scored_misses", sx)):
        sc = pd.to_numeric(df["score"], errors="coerce")
        if sc.isna().any() or ((sc % 1) != 0).any() or (sc < 0).any() or (sc > 100).any():
            errors.append(f"{name} contains invalid score values")
        if not set(df["scored_from"]).issubset(valid_sf):
            errors.append(f"{name} contains invalid scored_from values")
        if (df["reason"].str.strip() == "").any():
            errors.append(f"{name} contains empty reason strings")

    # 4. Verify longest matched_target in scored_matches
    trie = TargetPrefixTrie(targets["target"].tolist())
    bad_mt = sum(
        1 for u, mt in zip(sm["url"], sm["matched_target"])
        if (trie.match(u).longest_target or "") != mt
    )
    if bad_mt > 0:
        errors.append(f"scored_matches has {bad_mt} incorrect longest matched_target values")

    # 5. Independently verify recommendations counts, actions, levels, uniqueness
    target_set = set(targets["target"].tolist())
    if not set(rec["action"]).issubset({"add", "remove"}):
        errors.append("recommendations contains invalid action values")
    if not set(rec["level"]).issubset({"site", "section", "page"}):
        errors.append("recommendations contains invalid level values")
    if rec.duplicated(subset=["target", "action"]).any():
        errors.append("recommendations contains duplicate (target, action) rows")

    add_set = {canonicalize_for_matching(t) for t in rec[rec["action"] == "add"]["target"]}
    rem_set = {canonicalize_for_matching(t) for t in rec[rec["action"] == "remove"]["target"]}
    if add_set & rem_set:
        errors.append("recommendations contains contradictory add/remove actions")

    match_pairs = [(canonicalize_for_matching(u), int(c)) for u, c in zip(matches["url"], matches["sampled_count"])]
    miss_pairs = [(canonicalize_for_matching(u), int(c)) for u, c in zip(misses["url"], misses["sampled_count"])]

    bad_rec_counts = 0
    for _, row in rec.iterrows():
        t = str(row["target"])
        tc = canonicalize_for_matching(t)
        pref = tc + "/"
        if row["action"] == "remove":
            if t not in target_set:
                errors.append(f"remove target not in target_list.csv: {t}")
            exp_u = sum(1 for u, _ in match_pairs if u == tc or u.startswith(pref))
            exp_t = sum(c for u, c in match_pairs if u == tc or u.startswith(pref))
        else:
            exp_u = sum(1 for u, _ in miss_pairs if u == tc or u.startswith(pref))
            exp_t = sum(c for u, c in miss_pairs if u == tc or u.startswith(pref))
        if int(row["url_count"]) != exp_u or int(row["sampled_count"]) != exp_t:
            bad_rec_counts += 1
    if bad_rec_counts > 0:
        errors.append(f"recommendations has {bad_rec_counts} mismatched url_count/sampled_count values")

    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "scored_matches_rows": len(sm),
        "scored_misses_rows": len(sx),
        "recommendations_rows": len(rec),
    }
