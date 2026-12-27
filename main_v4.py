"""CLI entrypoint for the AtomicAds Contextual Targeting Feedback Loop."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

# Ensure src/ is importable when invoked as `python main.py`
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from atomicads.pipeline import run_pipeline, validate_outputs
from atomicads.v3 import V3Preprocessor, RecoveryCache, RetryingCrawler
from atomicads.v4 import V4HybridScorer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AtomicAds Contextual Targeting Feedback Loop")
    p.add_argument("--data-dir", default="data/raw", help="Directory containing input CSV files")
    p.add_argument("--output-dir", default="outputs_v4_fresh", help="Directory for outputs and evaluations (V4 default)")
    p.add_argument("--config", default="config/settings.yaml", help="Path to settings YAML config")
    p.add_argument("--crawl", action="store_true", help="Enable selective live web crawling")
    p.add_argument("--url-only", action="store_true", help="Force offline URL-only scoring (no crawling)")
    p.add_argument("--crawl-budget", type=int, default=None, help="Override selective crawl budget (V4 live default: 4000)")
    p.add_argument("--require-bge", action="store_true", help="Fail if the local BGE model cannot load")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None, help="Compute device override")
    p.add_argument("--seed", type=int, default=None, help="Random seed override")
    p.add_argument("--validate-only", action="store_true", help="Validate existing output CSVs only")
    p.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return p


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    if args.validate_only:
        res = validate_outputs(args.data_dir, args.output_dir)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    destination = Path(args.output_dir).resolve()
    protected = [ROOT / "outputs", ROOT / "experiments", ROOT / "outputs_v3_fresh", ROOT / "outputs_v3_replay"]
    if any(destination == p or p in destination.parents for p in protected):
        raise SystemExit("Choose a separate output directory to preserve historical results.")
    if args.url_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    crawl_flag = False if args.url_only else (True if args.crawl else None)
    def make_scorer(campaign, settings, device_override=None):
        scorer = V4HybridScorer(campaign, settings, device_override=device_override)
        if args.require_bge and not scorer.semantic_scorer.backend.startswith("bge:"):
            raise RuntimeError("--require-bge enabled, but BGE weights/dependencies are unavailable")
        return scorer
    summary = run_pipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        config_path=args.config,
        crawl_enabled=crawl_flag,
        crawl_budget=args.crawl_budget if args.crawl_budget is not None else (4000 if crawl_flag else None),
        device_override=args.device,
        seed_override=args.seed,
        preprocessor_factory=V3Preprocessor, scorer_factory=make_scorer,
        cache_factory=RecoveryCache, crawler_factory=RetryingCrawler,
    )
    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    manifest = {
        "version": "V4 fresh inference",
        "embedding_backend": summary["benchmark"]["embedding_backend"],
        "crawl_stats": summary["crawl_stats"],
        "input_hashes": {p.name: sha(p) for p in Path(args.data_dir).glob("*.csv")},
        "source_hashes": {p.name: sha(p) for p in (ROOT/"src/atomicads").glob("*.py")},
        "config_hashes": {p.name: sha(p) for p in (ROOT/"config").glob("*.yaml")},
        "output_hashes": {p.name: sha(p) for p in destination.glob("*.csv")},
    }
    (destination/"evaluation/run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(
        {
            "benchmark": summary["benchmark"],
            "recommendation_counts": summary["recommendation_counts"],
            "validation": summary["validation"],
        },
        indent=2,
    ))
    return 0 if summary["validation"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
