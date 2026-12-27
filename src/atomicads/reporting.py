"""Evaluation and EDA chart generation using Matplotlib and Seaborn."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .preprocessing import ParsedURL, extract_domain
from .scoring import ScoredRecord

logger = logging.getLogger(__name__)


def generate_plots(
    output_dir: str | Path,
    match_parsed: Sequence[ParsedURL],
    match_counts: Sequence[int],
    miss_parsed: Sequence[ParsedURL],
    miss_counts: Sequence[int],
    match_records: Sequence[ScoredRecord],
    miss_records: Sequence[ScoredRecord],
    eval_summary: Dict[str, object],
) -> List[str]:
    """Generate evaluation and EDA figures into output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: List[str] = []

    # 1. Domain traffic concentration (Match log top 10)
    dom_df = (
        pd.DataFrame({"domain": [p.domain for p in match_parsed], "traffic": match_counts})
        .groupby("domain", as_index=False)["traffic"]
        .sum()
        .sort_values("traffic", ascending=False)
        .head(10)
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=dom_df, y="domain", x="traffic", color="#2b6cb0", ax=ax)
    ax.set_title("Top 10 Match-Log Domains by Sampled Traffic")
    ax.set_xlabel("Sampled Requests")
    ax.set_ylabel("Domain")
    fig.tight_layout()
    p1 = out / "domain_traffic_concentration.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(str(p1))

    # 2. Score distribution: match vs miss vs match without realtor.com
    m_scores = [r.score for r in match_records]
    x_scores = [r.score for r in miss_records]
    m_nr_scores = [r.score for r in match_records if extract_domain(r.url) != "realtor.com"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
    bins = np.linspace(0, 100, 21)
    axes[0].hist(m_scores, bins=bins, alpha=0.65, label="Match log (all)", color="#2f855a")
    axes[0].hist(x_scores, bins=bins, alpha=0.60, label="Miss log", color="#c53030")
    axes[0].axvline(40, color="#718096", linestyle="--", linewidth=1)
    axes[0].axvline(70, color="#2d3748", linestyle="--", linewidth=1)
    axes[0].set_title("Hybrid Relevance Score Distribution (All URLs)")
    axes[0].set_xlabel("Score (0-100)")
    axes[0].set_ylabel("URL Count")
    axes[0].legend()

    axes[1].hist(m_nr_scores, bins=bins, alpha=0.65, label="Match log (excl. realtor.com)", color="#3182ce")
    axes[1].hist(x_scores, bins=bins, alpha=0.55, label="Miss log", color="#c53030")
    axes[1].axvline(40, color="#718096", linestyle="--", linewidth=1)
    axes[1].axvline(70, color="#2d3748", linestyle="--", linewidth=1)
    axes[1].set_title("Score Distribution (Without realtor.com)")
    axes[1].set_xlabel("Score (0-100)")
    axes[1].set_ylabel("URL Count")
    axes[1].legend()
    fig.tight_layout()
    p2 = out / "score_distribution_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(str(p2))

    # 3. URL path depth distribution
    depth_df = pd.DataFrame(
        {
            "depth": [min(p.path_depth, 8) for p in match_parsed] + [min(p.path_depth, 8) for p in miss_parsed],
            "log": ["match"] * len(match_parsed) + ["miss"] * len(miss_parsed),
        }
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    sns.countplot(data=depth_df, x="depth", hue="log", palette={"match": "#2f855a", "miss": "#dd6b20"}, ax=ax)
    ax.set_title("URL Path Depth Distribution (capped at 8+)")
    ax.set_xlabel("Path Segments")
    ax.set_ylabel("URL Count")
    fig.tight_layout()
    p3 = out / "url_path_depth.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    created.append(str(p3))

    # 4. Baseline comparison bar chart
    base = eval_summary.get("baseline_comparison") or {}
    if isinstance(base, dict) and base:
        rows = []
        for method, vals in base.items():
            if isinstance(vals, dict):
                rows.append({"method": method, "log": "Match (mean)", "score": vals["match_mean"]})
                rows.append({"method": method, "log": "Miss (mean)", "score": vals["miss_mean"]})
        bdf = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(8.5, 4.4))
        sns.barplot(data=bdf, x="method", y="score", hue="log", palette={"Match (mean)": "#2f855a", "Miss (mean)": "#c53030"}, ax=ax)
        ax.set_ylim(0, 100)
        ax.set_title("Baseline Comparison: Mean Score (Sanity Check Only, Not Accuracy)")
        ax.set_xlabel("Scoring Method")
        ax.set_ylabel("Mean Score (0-100)")
        fig.tight_layout()
        p4 = out / "baseline_comparison.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        created.append(str(p4))

    logger.info("Generated %d evaluation plots in %s", len(created), out)
    return created
