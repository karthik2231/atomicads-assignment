# AtomicAds | Contextual Targeting Feedback Loop

Final V5 internship assignment. URL-first contextual relevance scoring for a US homebuilder, selective content crawling, and traffic-weighted target-list recommendations.

## Deliverables

| File | Rows | Description |
| --- | ---: | --- |
| [scored_matches.csv](outputs_v5_improved/scored_matches.csv) | 10,000 | Scores, evidence source, reasons and longest matched target |
| [scored_misses.csv](outputs_v5_improved/scored_misses.csv) | 10,000 | Scores, evidence source and reasons |
| [recommendations.csv](outputs_v5_improved/recommendations.csv) | 16 | 10 proposed additions and 6 removals |
| [TECHNICAL_REPORT.pdf](TECHNICAL_REPORT.pdf) | 2 pages | Methods, evaluation, production design and scale estimates |

The public repository includes source, configuration, tests, required output CSVs and aggregate evaluation evidence. The input files, cached webpage content, frozen inference records and individual annotations are intentionally excluded from this public repository. The complete reproducible submission ZIP is available separately to the authorized hiring team; it is not published here.

## Method

1. Tokenize URL domain, section and slug; detect explicit geography and campaign exclusions.
2. Use BAAI/bge-small-en-v1.5 topic similarity, keyword evidence and geography (weights 0.60/0.28/0.12). Preserve keyword-only and TF-IDF baselines for sanity checks.
3. Select uncertain, opaque or conflicting URLs for crawling. Use retrieved page evidence if available; retain URL evidence for failed crawls. Enforce robots.txt and per-domain rate limits.
4. Blend usable content and URL scores (80/20 before rule adjustments), then apply V5 contextual exclusions and narrow recovery rules. Relevant: 70–100; Review: 40–69; Irrelevant: 0–39. Scores are operational heuristics, not calibrated probabilities.
5. Use slash-boundary prefix matching and traffic-weighted target aggregation. Human approval is required before deploying proposed changes.

## Final results

| Quantity | Final |
| --- | ---: |
| Match Relevant / Review / Irrelevant | 8,725 / 949 / 326 |
| Miss Relevant / Review / Irrelevant | 19 / 2,769 / 7,212 |
| Selected for crawl | 6,717 |
| Usable content / failed crawl | 3,793 / 2,924 |
| Not selected | 13,283 |
| Original label agreement | 65/137 (47.45%) → 98/137 (71.53%) |
| Separate audited-label agreement | 77/137 (56.20%) → 112/137 (81.75%) |
| Older development label agreement | 93/97 → 92/97 |

The 137-label sample informed development fixes; the final results are not independent blind test accuracy. No annotation was overwritten. The separate audit documented 14 corrections. Three skipped labels are excluded consistently.

Counterfactual estimates on the provided top-page samples: 1,332 predicted irrelevant sampled requests removed, 106 predicted relevant sampled requests recovered, no predicted relevant matched traffic lost, and no newly captured predicted irrelevant traffic. Nine additions are URL-only and require verification. These are model-based estimates, not observed production outcomes.

## Run and verify

Python 3.11 or 3.12 recommended. From the repository root:

```sh
python verify_public.py
python -m pip install -r requirements-offline.txt
python tests/test_v5_policy.py
python -m pytest tests -q
```

The first command checks the public CSV schemas, exact published hashes, rows, score bounds, classification counts and proposal structure without any dependencies. The published CSVs match the final verified private outputs.

For full offline reproduction, extract the private submission ZIP (available to the hiring team), which contains the input files, frozen BGE-backed base and cache, annotations and inference manifests, then run:

```sh
python -m pip install -r requirements-offline.txt
python verify_v5.py
python main_v5.py --output-dir outputs_v5_reproduced
```

The included full verifier and replay entrypoint require those private inputs. V5 final replay performed no new crawling or new embedding inference. `main_v4.py` implements the initial pipeline with support for new data and optional BGE inference/crawling; `main_v5.py` applies the deterministic V5 policy to its complete base. For fresh inference install `requirements.txt` and use a separate working copy with authorized input data and cache.

## Repository structure

- `src/atomicads/`: ingestion, matching, preprocessing, keyword and semantic scoring, crawl/cache/extraction, V3/V4 base rules, V5 policy, hierarchy proposals, simulation.
- `config/`: campaign and scoring configuration.
- `main_v4.py`, `main_v5.py`: base pipeline, final replay.
- `tests/`: synthetic and regression checks.
- `outputs_v5_improved/`: final required deliverables.
- `evaluation/summary.json`: aggregate verification and evaluation only.
- `verify_public.py`: standalone public-output integrity checker.
- `verify_v5.py`: full private-package verification code.

## Limitations

All 20,000 records and 39 V5 policy tests passed in the final offline check. The pre-packaging full suite reported 141 tests and 10 subtests passed; the full suite was not independently rerun after the final product-list filter. There are 25 remaining audited disagreements, one regression on the older development set, geographical ambiguity and unavailable pages. Additional independent evaluation is needed to estimate true generalization. No recommendations have been deployed.
