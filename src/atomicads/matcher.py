"""Exact slash-boundary hierarchical target matcher using a segment prefix trie."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

from .preprocessing import canonicalize_for_matching


@dataclass
class MatchResult:
    """Result of matching a URL against the target prefix trie."""

    matched: bool
    longest_target: Optional[str]
    all_targets: List[str]


class _TrieNode:
    __slots__ = ("children", "target")

    def __init__(self) -> None:
        self.children: Dict[str, _TrieNode] = {}
        self.target: Optional[str] = None


class TargetPrefixTrie:
    """Segment-level prefix trie enforcing exact assignment matching rules.

    A target T matches URL U iff:
      1. T == U (exact match), OR
      2. U starts with T + "/" (slash-boundary prefix match).

    Subdomains are treated as distinct hosts because matching starts on the
    full hostname segment (e.g., 'example.com' != 'news.example.com').
    """

    def __init__(self, targets: Iterable[str] = ()) -> None:
        self._roots: Dict[str, _TrieNode] = {}
        self._count = 0
        for t in targets:
            self.add(t)

    @staticmethod
    def _split_key(value: str) -> tuple[str, List[str]]:
        canon = canonicalize_for_matching(value)
        if not canon:
            return "", []
        parts = canon.split("/")
        return parts[0], parts[1:]

    def add(self, raw_target: str) -> None:
        """Insert a target preserving its original string verbatim."""
        host, segments = self._split_key(raw_target)
        if not host:
            return
        node = self._roots.get(host)
        if node is None:
            node = _TrieNode()
            self._roots[host] = node
        for seg in segments:
            nxt = node.children.get(seg)
            if nxt is None:
                nxt = _TrieNode()
                node.children[seg] = nxt
            node = nxt
        if node.target is None:
            self._count += 1
        node.target = raw_target

    def __len__(self) -> int:
        return self._count

    def match(self, raw_url: str) -> MatchResult:
        """Return all matching targets and the longest (most specific) match."""
        host, segments = self._split_key(raw_url)
        if not host:
            return MatchResult(matched=False, longest_target=None, all_targets=[])
        node = self._roots.get(host)
        if node is None:
            return MatchResult(matched=False, longest_target=None, all_targets=[])

        matches: List[str] = []
        if node.target is not None:
            matches.append(node.target)
        for seg in segments:
            node = node.children.get(seg)
            if node is None:
                break
            if node.target is not None:
                matches.append(node.target)

        if not matches:
            return MatchResult(matched=False, longest_target=None, all_targets=[])
        # Deepest segment match is always the longest/most specific matching prefix
        return MatchResult(matched=True, longest_target=matches[-1], all_targets=matches)


def classify_target_level(
    target: str,
    observed_urls: Optional[Iterable[str]] = None,
) -> str:
    """Classify a target as 'site', 'section', or 'page'.

    Uses slash structure together with observed descendant URLs when available.
    """
    canon = canonicalize_for_matching(target)
    if not canon or "/" not in canon:
        return "site"

    host, path = canon.split("/", 1)
    segs = [s for s in path.split("/") if s]
    if not segs:
        return "site"

    if observed_urls is not None:
        prefix = canon + "/"
        descendants = 0
        exact_only = True
        for u in observed_urls:
            uc = canonicalize_for_matching(u)
            if uc == canon:
                continue
            if uc.startswith(prefix):
                descendants += 1
                exact_only = False
                if descendants >= 2:
                    return "section"
        if descendants == 1:
            return "section"
        if exact_only:
            # No descendants observed: inspect slug shape
            last = segs[-1]
            if any(ext in last for ext in (".html", ".htm", ".php", ".aspx")) or "-" in last and len(last.split("-")) >= 4:
                return "page"
            if len(segs) == 1 and len(last.split("-")) <= 2:
                return "section"
            return "page"

    # Fallback heuristic without observed descendants
    last = segs[-1]
    if any(ext in last for ext in (".html", ".htm", ".php", ".aspx")):
        return "page"
    if len(segs) == 1 and len(last.split("-")) <= 2:
        return "section"
    if len(segs[-1].split("-")) >= 4 or any(c.isdigit() for c in last[-6:]):
        return "page"
    if len(segs) >= 3:
        return "page"
    return "section"
