"""Hierarchical prefix tree aggregating all observed URLs for candidate mining."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from .preprocessing import canonicalize_for_matching


@dataclass
class PrefixNodeStats:
    """Aggregated relevance and traffic statistics under a URL prefix."""

    prefix: str
    level: str  # "site" | "section" | "page"
    depth: int
    url_count: int = 0
    total_traffic: int = 0
    weighted_score_sum: float = 0.0
    relevant_urls: int = 0
    irrelevant_urls: int = 0
    uncertain_urls: int = 0
    relevant_traffic: int = 0
    irrelevant_traffic: int = 0
    uncertain_traffic: int = 0
    confidence_sum: float = 0.0
    children: List[str] = field(default_factory=list)

    @property
    def weighted_score(self) -> float:
        if self.total_traffic <= 0:
            return 0.0
        return self.weighted_score_sum / self.total_traffic

    @property
    def relevant_url_ratio(self) -> float:
        return self.relevant_urls / self.url_count if self.url_count > 0 else 0.0

    @property
    def irrelevant_url_ratio(self) -> float:
        return self.irrelevant_urls / self.url_count if self.url_count > 0 else 0.0

    @property
    def relevant_traffic_ratio(self) -> float:
        return self.relevant_traffic / self.total_traffic if self.total_traffic > 0 else 0.0

    @property
    def irrelevant_traffic_ratio(self) -> float:
        return self.irrelevant_traffic / self.total_traffic if self.total_traffic > 0 else 0.0

    @property
    def uncertain_traffic_ratio(self) -> float:
        return self.uncertain_traffic / self.total_traffic if self.total_traffic > 0 else 0.0

    @property
    def mean_confidence(self) -> float:
        return self.confidence_sum / self.url_count if self.url_count > 0 else 0.0


def build_prefix_stats(
    rows: Iterable[tuple[str, int, int, float, str]],
    max_depth: int = 4,
) -> Dict[str, PrefixNodeStats]:
    """Aggregate ALL observed URLs (relevant, irrelevant, uncertain) across prefixes.

    Each tuple in rows is: (url, sampled_count, score, confidence, band).
    """
    nodes: Dict[str, PrefixNodeStats] = {}
    children_map: Dict[str, set[str]] = {}

    for url, count, score, conf, band in rows:
        canon = canonicalize_for_matching(url)
        if not canon:
            continue
        parts = canon.split("/")
        host = parts[0]
        segs = parts[1:]

        prefixes: List[tuple[str, str, int]] = [(host, "site", 0)]
        limit = min(len(segs), max_depth)
        for d in range(1, limit + 1):
            p = host + "/" + "/".join(segs[:d])
            lvl = "page" if (d == len(segs) and (d >= 2 or len(segs[-1].split("-")) >= 4)) else "section"
            prefixes.append((p, lvl, d))

        # Always ensure exact full URL exists as a page-level entry if it has a path
        if segs and len(segs) > max_depth:
            prefixes.append((canon, "page", len(segs)))

        for idx, (pref, lvl, depth) in enumerate(prefixes):
            node = nodes.get(pref)
            if node is None:
                node = PrefixNodeStats(prefix=pref, level=lvl, depth=depth)
                nodes[pref] = node
            elif lvl == "section":
                # If any descendant passes through a prefix, it is a section
                node.level = "section"

            node.url_count += 1
            node.total_traffic += int(count)
            node.weighted_score_sum += float(score) * int(count)
            node.confidence_sum += float(conf)
            if band == "relevant":
                node.relevant_urls += 1
                node.relevant_traffic += int(count)
            elif band == "irrelevant":
                node.irrelevant_urls += 1
                node.irrelevant_traffic += int(count)
            else:
                node.uncertain_urls += 1
                node.uncertain_traffic += int(count)

            if idx > 0:
                parent_pref = prefixes[idx - 1][0]
                children_map.setdefault(parent_pref, set()).add(pref)

    for parent_pref, ch_set in children_map.items():
        if parent_pref in nodes:
            nodes[parent_pref].children = sorted(ch_set)

    return nodes
