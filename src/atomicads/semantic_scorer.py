"""Baseline B (TF-IDF cosine) and Baseline C (Sentence-Transformer semantic scorer).

Supports BAAI/bge-small-en-v1.5 with automatic CUDA/CPU detection, batched
inference, and normalized cached topic embeddings. When sentence-transformers or
local model weights are unavailable (e.g., offline environment without cached
weights), cleanly falls back to a pure-NumPy/TF-IDF lexical-semantic vector
model and clearly reports the active backend name.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def _simple_tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


class SimpleTFIDFVectorizer:
    """Lightweight pure-Python/NumPy TF-IDF vectorizer with L2 normalization.

    Used when scikit-learn is not installed, ensuring full reproducibility
    without external dependencies.
    """

    def __init__(self, ngram_range: Tuple[int, int] = (1, 2)) -> None:
        self.ngram_range = ngram_range
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.array([], dtype=np.float32)

    def _ngrams(self, text: str) -> List[str]:
        toks = _simple_tokenize(text)
        out: List[str] = []
        lo, hi = self.ngram_range
        n = len(toks)
        for k in range(lo, hi + 1):
            if k == 1:
                out.extend(toks)
            else:
                for i in range(n - k + 1):
                    out.append(" ".join(toks[i : i + k]))
        return out

    def fit(self, corpus: Sequence[str]) -> "SimpleTFIDFVectorizer":
        df: Counter[str] = Counter()
        n_docs = max(1, len(corpus))
        for doc in corpus:
            seen = set(self._ngrams(doc))
            for term in seen:
                df[term] += 1
        self.vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        idf_vals = [math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0 for term in sorted(df.keys())]
        self.idf = np.array(idf_vals, dtype=np.float32)
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        n_docs = len(texts)
        v = len(self.vocab)
        mat = np.zeros((n_docs, v), dtype=np.float32)
        for i, doc in enumerate(texts):
            counts = Counter(self._ngrams(doc))
            if not counts:
                continue
            for term, cnt in counts.items():
                idx = self.vocab.get(term)
                if idx is not None:
                    mat[i, idx] = (1.0 + math.log(cnt)) * self.idf[idx]
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0.0:
                mat[i] /= norm
        return mat


@dataclass
class SemanticScoreBatch:
    """Batch output from TF-IDF or embedding similarity scoring."""

    pos_sim: np.ndarray  # shape (N,), max/top-k positive similarity
    neg_sim: np.ndarray  # shape (N,), max/top-k negative similarity
    top_pos_topics: List[str]
    top_neg_topics: List[str]
    scores: np.ndarray  # standalone 0..100 baseline score
    backend: str


def _build_topic_corpus(campaign_config: Dict[str, object]) -> Tuple[List[str], List[str], List[str], List[str]]:
    pos_texts: List[str] = []
    pos_labels: List[str] = []
    for name, cfg in (campaign_config.get("positive_topics") or {}).items():
        label = str(cfg.get("label", name))
        for desc in (cfg.get("descriptions") or []):
            pos_texts.append(str(desc))
            pos_labels.append(label)
        phrases = [str(p) for p in (cfg.get("phrases") or [])]
        if phrases:
            pos_texts.append(" ".join(phrases[:12]))
            pos_labels.append(label)

    neg_texts: List[str] = []
    neg_labels: List[str] = []
    for name, cfg in (campaign_config.get("negative_topics") or {}).items():
        label = str(cfg.get("label", name))
        for desc in (cfg.get("descriptions") or []):
            neg_texts.append(str(desc))
            neg_labels.append(label)
        phrases = [str(p) for p in (cfg.get("phrases") or [])]
        if phrases:
            neg_texts.append(" ".join(phrases[:12]))
            neg_labels.append(label)

    return pos_texts, pos_labels, neg_texts, neg_labels


class TFIDFScorer:
    """Baseline B: Transparent TF-IDF cosine similarity against topic profiles."""

    def __init__(self, campaign_config: Dict[str, object], top_k: int = 2) -> None:
        self.top_k = max(1, top_k)
        self.pos_texts, self.pos_labels, self.neg_texts, self.neg_labels = _build_topic_corpus(campaign_config)
        self._use_sklearn = False
        self.backend = "simple_tfidf"

        corpus = self.pos_texts + self.neg_texts
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore

            self._vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
            self._vec.fit(corpus)
            self.pos_mat = self._vec.transform(self.pos_texts).toarray().astype(np.float32)
            self.neg_mat = self._vec.transform(self.neg_texts).toarray().astype(np.float32)
            self._use_sklearn = True
            self.backend = "sklearn_tfidf"
        except Exception:
            self._simple = SimpleTFIDFVectorizer(ngram_range=(1, 2)).fit(corpus)
            self.pos_mat = self._simple.transform(self.pos_texts)
            self.neg_mat = self._simple.transform(self.neg_texts)

    def _transform_chunk(self, texts: Sequence[str]) -> np.ndarray:
        if self._use_sklearn:
            return self._vec.transform(texts).toarray().astype(np.float32)
        return self._simple.transform(texts)

    def score_texts(self, texts: Sequence[str], batch_size: int = 2048) -> SemanticScoreBatch:
        n = len(texts)
        if n == 0:
            empty = np.array([], dtype=np.float32)
            return SemanticScoreBatch(empty, empty, [], [], empty, self.backend)

        pos_sim = np.zeros(n, dtype=np.float32)
        neg_sim = np.zeros(n, dtype=np.float32)
        top_pos_topics: List[str] = [""] * n
        top_neg_topics: List[str] = [""] * n

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            mat = self._transform_chunk(texts[start:end])

            p_sims = mat @ self.pos_mat.T
            n_sims = mat @ self.neg_mat.T

            kp = min(self.top_k, p_sims.shape[1])
            kn = min(self.top_k, n_sims.shape[1])

            p_idx = np.argsort(-p_sims, axis=1)
            n_idx = np.argsort(-n_sims, axis=1)

            for i in range(end - start):
                row_p = p_sims[i, p_idx[i, :kp]]
                row_n = n_sims[i, n_idx[i, :kn]]
                # Blend top-1 strongly with top-k mean for stability
                pos_sim[start + i] = float(0.65 * row_p[0] + 0.35 * row_p.mean())
                neg_sim[start + i] = float(0.65 * row_n[0] + 0.35 * row_n.mean())
                top_pos_topics[start + i] = self.pos_labels[int(p_idx[i, 0])] if row_p[0] > 0 else ""
                top_neg_topics[start + i] = self.neg_labels[int(n_idx[i, 0])] if row_n[0] > 0 else ""

        signed = np.clip((pos_sim - 1.15 * neg_sim) * 2.2, -1.0, 1.0)
        scores = np.clip(50.0 + 45.0 * signed, 0.0, 100.0)
        return SemanticScoreBatch(
            pos_sim=pos_sim,
            neg_sim=neg_sim,
            top_pos_topics=top_pos_topics,
            top_neg_topics=top_neg_topics,
            scores=scores,
            backend=self.backend,
        )


def resolve_device(requested: str = "auto") -> str:
    """Detect CUDA device cleanly with CPU fallback."""
    req = (requested or "auto").lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch  # type: ignore

        if req == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class SemanticEmbeddingScorer:
    """Baseline C: Sentence-Transformer semantic scorer (BAAI/bge-small-en-v1.5).

    Falls back gracefully to a documented TF-IDF/character-ngram cosine scorer
    when sentence-transformers or local weights are unavailable offline.
    """

    def __init__(
        self,
        campaign_config: Dict[str, object],
        embedding_config: Dict[str, object],
        device_override: Optional[str] = None,
    ) -> None:
        self.model_name = str(embedding_config.get("model_name", "BAAI/bge-small-en-v1.5"))
        self.query_instruction = str(
            embedding_config.get("query_instruction", "Represent this sentence for searching relevant passages: ")
        )
        self.batch_size = int(embedding_config.get("batch_size", 128))
        self.normalize = bool(embedding_config.get("normalize", True))
        self.top_k = max(1, int(embedding_config.get("top_k_topics", 2)))
        self.allow_download = bool(embedding_config.get("allow_download", False))
        self.device = resolve_device(device_override or str(embedding_config.get("device", "auto")))

        self.pos_texts, self.pos_labels, self.neg_texts, self.neg_labels = _build_topic_corpus(campaign_config)
        self._model = None
        self._tfidf_fallback: Optional[TFIDFScorer] = None
        self._char_fallback: Optional[SimpleTFIDFVectorizer] = None
        self._pos_emb: Optional[np.ndarray] = None
        self._neg_emb: Optional[np.ndarray] = None
        self.backend = "uninitialized"

        self._try_load_model()

    def _try_load_model(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            local_only = not self.allow_download
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                local_files_only=local_only,
            )
            self._pos_emb = self._model.encode(
                self.pos_texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
            ).astype(np.float32)
            self._neg_emb = self._model.encode(
                self.neg_texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
            ).astype(np.float32)
            self.backend = f"bge:{self.model_name}@{self.device}"
            logger.info("Loaded embedding model %s on %s", self.model_name, self.device)
        except Exception as exc:
            logger.warning(
                "Could not load %s locally (%s); using offline TF-IDF+subword semantic fallback.",
                self.model_name,
                type(exc).__name__,
            )
            self._tfidf_fallback = TFIDFScorer(
                {"positive_topics": {}, "negative_topics": {}},
                top_k=self.top_k,
            )
            # Rebuild with actual texts
            self._tfidf_fallback.pos_texts = self.pos_texts
            self._tfidf_fallback.pos_labels = self.pos_labels
            self._tfidf_fallback.neg_texts = self.neg_texts
            self._tfidf_fallback.neg_labels = self.neg_labels
            corpus = self.pos_texts + self.neg_texts
            self._tfidf_fallback._simple = SimpleTFIDFVectorizer(ngram_range=(1, 2)).fit(corpus)
            self._tfidf_fallback.pos_mat = self._tfidf_fallback._simple.transform(self.pos_texts)
            self._tfidf_fallback.neg_mat = self._tfidf_fallback._simple.transform(self.neg_texts)
            self._tfidf_fallback._use_sklearn = False
            # Add character 3-5gram subword similarity for morphological robustness
            self._char_pos_vecs = [self._char_ngrams(t) for t in self.pos_texts]
            self._char_neg_vecs = [self._char_ngrams(t) for t in self.neg_texts]
            self.backend = "offline_word_char_cosine_fallback"

    @staticmethod
    def _char_ngrams(text: str) -> Counter[str]:
        s = re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).strip()
        if not s:
            return Counter()
        padded = f" {s} "
        counts: Counter[str] = Counter()
        for n in (3, 4):
            for i in range(len(padded) - n + 1):
                g = padded[i : i + n]
                if "  " not in g:
                    counts[g] += 1
        return counts

    @staticmethod
    def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
        if not a or not b:
            return 0.0
        common = set(a.keys()) & set(b.keys())
        if not common:
            return 0.0
        dot = sum(a[k] * b[k] for k in common)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)

    def encode_texts(self, texts: Sequence[str]) -> Optional[np.ndarray]:
        if self._model is None:
            return None
        prefixed = [f"{self.query_instruction}{t}" if t else "" for t in texts]
        return self._model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        ).astype(np.float32)

    def score_texts(self, texts: Sequence[str]) -> SemanticScoreBatch:
        n = len(texts)
        if n == 0:
            empty = np.array([], dtype=np.float32)
            return SemanticScoreBatch(empty, empty, [], [], empty, self.backend)

        if self._model is not None and self._pos_emb is not None and self._neg_emb is not None:
            embs = self.encode_texts(texts)
            assert embs is not None
            p_sims = embs @ self._pos_emb.T
            n_sims = embs @ self._neg_emb.T
            pos_sim = np.zeros(n, dtype=np.float32)
            neg_sim = np.zeros(n, dtype=np.float32)
            top_pos_topics: List[str] = [""] * n
            top_neg_topics: List[str] = [""] * n
            kp = min(self.top_k, p_sims.shape[1])
            kn = min(self.top_k, n_sims.shape[1])
            p_idx = np.argsort(-p_sims, axis=1)
            n_idx = np.argsort(-n_sims, axis=1)
            for i in range(n):
                if not texts[i].strip():
                    continue
                row_p = p_sims[i, p_idx[i, :kp]]
                row_n = n_sims[i, n_idx[i, :kn]]
                pos_sim[i] = float(0.65 * row_p[0] + 0.35 * row_p.mean())
                neg_sim[i] = float(0.65 * row_n[0] + 0.35 * row_n.mean())
                top_pos_topics[i] = self.pos_labels[int(p_idx[i, 0])]
                top_neg_topics[i] = self.neg_labels[int(n_idx[i, 0])]
            # BGE cosine similarities sit roughly in [0.45, 0.85]; use difference!
            diff = pos_sim - neg_sim
            signed = np.clip(diff * 4.5, -1.0, 1.0)
            scores = np.clip(50.0 + 45.0 * signed, 0.0, 100.0)
            return SemanticScoreBatch(
                pos_sim=pos_sim,
                neg_sim=neg_sim,
                top_pos_topics=top_pos_topics,
                top_neg_topics=top_neg_topics,
                scores=scores,
                backend=self.backend,
            )

        # Offline fallback: blend word TF-IDF cosine with char 3-4gram cosine
        assert self._tfidf_fallback is not None
        word_batch = self._tfidf_fallback.score_texts(texts)
        pos_sim = np.zeros(n, dtype=np.float32)
        neg_sim = np.zeros(n, dtype=np.float32)
        top_pos_topics = list(word_batch.top_pos_topics)
        top_neg_topics = list(word_batch.top_neg_topics)

        for i, txt in enumerate(texts):
            if not txt.strip():
                continue
            cg = self._char_ngrams(txt)
            best_p = 0.0
            best_p_lbl = top_pos_topics[i]
            for j, ref in enumerate(self._char_pos_vecs):
                c = self._cosine_counter(cg, ref)
                if c > best_p:
                    best_p = c
                    best_p_lbl = self.pos_labels[j]
            best_n = 0.0
            best_n_lbl = top_neg_topics[i]
            for j, ref in enumerate(self._char_neg_vecs):
                c = self._cosine_counter(cg, ref)
                if c > best_n:
                    best_n = c
                    best_n_lbl = self.neg_labels[j]

            pos_sim[i] = float(0.55 * word_batch.pos_sim[i] + 0.45 * best_p)
            neg_sim[i] = float(0.55 * word_batch.neg_sim[i] + 0.45 * best_n)
            # Apply the same minimum support to weak word matches as to subwords.
            # Only affects descriptive labels in the offline fallback, never cosine scores.
            if word_batch.neg_sim[i] <= 0.12:
                top_neg_topics[i] = ""
            if word_batch.pos_sim[i] <= 0.12:
                top_pos_topics[i] = ""
            if not top_pos_topics[i] and best_p > 0.12:
                top_pos_topics[i] = best_p_lbl
            if not top_neg_topics[i] and best_n > 0.12:
                top_neg_topics[i] = best_n_lbl

        signed = np.clip((pos_sim - 1.12 * neg_sim) * 2.6, -1.0, 1.0)
        scores = np.clip(50.0 + 45.0 * signed, 0.0, 100.0)
        return SemanticScoreBatch(
            pos_sim=pos_sim,
            neg_sim=neg_sim,
            top_pos_topics=top_pos_topics,
            top_neg_topics=top_neg_topics,
            scores=scores,
            backend=self.backend,
        )
