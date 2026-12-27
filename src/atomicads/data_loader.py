"""Input data loading and validation utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DatasetBundle:
    """Container for validated input datasets."""

    targets: pd.DataFrame
    matches: pd.DataFrame
    misses: pd.DataFrame
    validation_summary: Dict[str, object]


def _validate_non_empty_strings(series: pd.Series, name: str) -> int:
    """Return count of missing or blank string entries."""
    return int(series.isna().sum() + (series.fillna("").astype(str).str.strip() == "").sum())


def load_datasets(
    data_dir: str | Path,
    target_filename: str = "target_list.csv",
    match_filename: str = "match_log.csv",
    miss_filename: str = "miss_log.csv",
    strict: bool = True,
) -> DatasetBundle:
    """Load and validate target_list, match_log, and miss_log CSV files.

    Preserves exact original URL/target strings without mutation.
    """
    base = Path(data_dir)
    target_path = base / target_filename
    match_path = base / match_filename
    miss_path = base / miss_filename

    for path in (target_path, match_path, miss_path):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    targets = pd.read_csv(target_path, dtype={"target": str}, keep_default_na=False)
    matches = pd.read_csv(match_path, dtype={"url": str}, keep_default_na=False)
    misses = pd.read_csv(miss_path, dtype={"url": str}, keep_default_na=False)

    errors: List[str] = []

    if list(targets.columns) != ["target"]:
        errors.append(f"target_list columns mismatch: {list(targets.columns)}")
    if list(matches.columns) != ["url", "sampled_count"]:
        errors.append(f"match_log columns mismatch: {list(matches.columns)}")
    if list(misses.columns) != ["url", "sampled_count"]:
        errors.append(f"miss_log columns mismatch: {list(misses.columns)}")

    if errors and strict:
        raise ValueError("Schema validation failed: " + "; ".join(errors))

    # Validate sampled_count as nonnegative integers
    for df_name, df in (("match_log", matches), ("miss_log", misses)):
        numeric = pd.to_numeric(df["sampled_count"], errors="coerce")
        if numeric.isna().any():
            msg = f"{df_name} has {int(numeric.isna().sum())} non-numeric sampled_count values"
            errors.append(msg)
        elif (numeric < 0).any() or (numeric % 1 != 0).any():
            msg = f"{df_name} has negative or non-integer sampled_count values"
            errors.append(msg)
        else:
            df["sampled_count"] = numeric.astype(int)

    target_nulls = _validate_non_empty_strings(targets["target"], "target")
    match_nulls = _validate_non_empty_strings(matches["url"], "match_log.url")
    miss_nulls = _validate_non_empty_strings(misses["url"], "miss_log.url")

    target_dups = int(targets["target"].duplicated().sum())
    match_dups = int(matches["url"].duplicated().sum())
    miss_dups = int(misses["url"].duplicated().sum())

    match_url_set = set(matches["url"])
    miss_url_set = set(misses["url"])
    cross_overlap = len(match_url_set & miss_url_set)

    url_has_scheme_match = int(matches["url"].str.contains("://", regex=False).sum())
    url_has_scheme_miss = int(misses["url"].str.contains("://", regex=False).sum())
    url_has_query_match = int(matches["url"].str.contains("?", regex=False).sum())
    url_has_query_miss = int(misses["url"].str.contains("?", regex=False).sum())

    summary: Dict[str, object] = {
        "target_rows": len(targets),
        "unique_targets": int(targets["target"].nunique()),
        "target_duplicates": target_dups,
        "target_null_or_blank": target_nulls,
        "match_rows": len(matches),
        "unique_match_urls": int(matches["url"].nunique()),
        "match_duplicates": match_dups,
        "match_null_or_blank": match_nulls,
        "match_sampled_traffic": int(matches["sampled_count"].sum()),
        "miss_rows": len(misses),
        "unique_miss_urls": int(misses["url"].nunique()),
        "miss_duplicates": miss_dups,
        "miss_null_or_blank": miss_nulls,
        "miss_sampled_traffic": int(misses["sampled_count"].sum()),
        "cross_log_url_overlap": cross_overlap,
        "match_urls_with_scheme": url_has_scheme_match,
        "miss_urls_with_scheme": url_has_scheme_miss,
        "match_urls_with_query": url_has_query_match,
        "miss_urls_with_query": url_has_query_miss,
        "validation_errors": errors,
    }

    if errors and strict:
        raise ValueError("Data validation failed: " + "; ".join(errors))

    logger.info(
        "Loaded datasets: %d targets, %d matches (traffic=%d), %d misses (traffic=%d), cross_overlap=%d",
        len(targets),
        len(matches),
        int(matches["sampled_count"].sum()),
        len(misses),
        int(misses["sampled_count"].sum()),
        cross_overlap,
    )
    return DatasetBundle(
        targets=targets,
        matches=matches,
        misses=misses,
        validation_summary=summary,
    )
