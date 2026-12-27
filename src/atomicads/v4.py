"""V4 review-band refinement. Frozen V3 source and artifacts are untouched.

Rules classify explicit topics or specialist publisher sections. No human labels
are read by scoring. New rules only change existing Review decisions and respect
housing protection and historical evidence provenance.
"""
from __future__ import annotations
from pathlib import Path
import re
from urllib.parse import unquote
import yaml
from .v3 import CampaignEvidenceLayer, Evidence, V3HybridScorer, V3Preprocessor, has, normalized
from .scoring import classify_band

POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "v4_policy.yaml"

class V4ReviewRefinement:
    def __init__(self, policy_path=POLICY_PATH):
        self.config = yaml.safe_load(Path(policy_path).read_text(encoding="utf-8"))
        prior = CampaignEvidenceLayer().config
        self.protect = tuple(prior["housing_phrases"] + prior["property_types"] + self.config["extra_housing_phrases"])

    @staticmethod
    def _sections_match(segments, patterns):
        return any(tuple(segments[i:i+len(p)]) == tuple(p)
                   for p in patterns for i in range(len(segments)-len(p)+1))

    def detect(self, parsed, title=""):
        domain = parsed.domain.lower().removeprefix("www.")
        segs = [unquote(s).lower() for s in parsed.path_segments]
        path, heading = normalized(parsed.path), normalized(title)
        # Use entire path for URLs ending in opaque IDs; title is the only
        # additional content signal when genuinely retrieved in fresh inference.
        texts = (path, heading)
        if any(has(t, p) for p in self.protect for t in texts):
            return None
        for category, specs in self.config["rules"].items():
            for spec in specs:
                evidence=[]
                if "hosts" in spec:
                    if domain not in spec["hosts"]:
                        continue
                    evidence.append("specialist publisher "+domain)
                if "segments" in spec:
                    hit=next((s for s in spec["segments"] if s in segs), None)
                    if hit is None:
                        continue
                    evidence.append("section "+hit)
                if "sections" in spec:
                    if not self._sections_match(segs, spec["sections"]):
                        continue
                    evidence.append("subject-specific section")
                if "phrases" in spec:
                    found=[next((p for p in group if any(has(t,p) for t in texts)),None)
                           for group in spec["phrases"]]
                    if not all(found):
                        continue
                    evidence.extend(found)
                if spec.get("require_slug") and (not segs or parsed.informative_token_count<1):
                    continue
                if spec.get("dated_article"):
                    if len(segs)<4 or not re.fullmatch(r"\d{4}",segs[0]) or not all(re.fullmatch(r"\d{1,2}",s) for s in segs[1:3]):
                        continue
                    evidence.append("dated article")
                if evidence:
                    return Evidence(category,"cap",30,category.replace("_"," ")+": "+", ".join(evidence))
        return None

    def apply(self, record, parsed, title=""):
        # This is deliberately a refinement of the abstention band. Confident
        # relevant and irrelevant V3 predictions are preserved.
        if not 40 <= record.score < 70 or record.band != "review":
            return None
        evidence=self.detect(parsed,title)
        if evidence is not None:
            old=record.score
            record.score=min(old,evidence.bound)
            record.band=classify_band(record.score)
            record.top_neg_topic=evidence.rule.replace("_"," ")
            record.reason=f"V4 {'title/URL' if title else 'URL'} evidence: {evidence.description}. Prior V3 score {old}; adjusted to {record.score}."
            if record.scored_from=="crawl":
                record.reason += " Historical or retrieved content score remains a component."
            elif record.scored_from=="crawl_failed":
                record.reason += " Previous crawl failed; URL evidence only."
            return evidence
        # Generic update feeds and opaque video identifiers lack topical evidence.
        # Improve explanations while preserving their score and review decision.
        if not title and record.scored_from!="crawl":
            path=normalized(parsed.path)
            if parsed.is_opaque or (has(path,"live updates") and has(path,"liveblog") and parsed.informative_token_count<=5):
                record.reason="V4: Insufficient topical URL evidence; keep Review until reliable page content is available."
                if record.scored_from=="crawl_failed":
                    record.reason+=" Previous crawl failed."
        return None


class V4HybridScorer(V3HybridScorer):
    def __init__(self,campaign_config,settings,device_override=None):
        super().__init__(campaign_config,settings,device_override=device_override)
        self.refinement=V4ReviewRefinement()

    def score_urls(self,parsed_urls):
        records=super().score_urls(parsed_urls)
        for record,parsed in zip(records,parsed_urls):
            self.refinement.apply(record,parsed)
        return records

    def rescore_with_content(self,record,parsed,title,headings,body_text):
        super().rescore_with_content(record,parsed,title,headings,body_text)
        self.refinement.apply(record,parsed,title)
        return record
