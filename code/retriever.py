"""
retriever.py
------------
TF-IDF based retriever for the support corpus.

Builds one TF-IDF index per domain (hackerrank, claude, visa) plus a
global cross-domain index. Provides a simple retrieve() function that
returns the top-k most relevant passages for a given query.

Design rationale:
- No external vector DB needed — sklearn TfidfVectorizer is deterministic
  and runs fully offline.
- Per-domain indexes allow targeted retrieval when the company field is known.
- Global index is used when company is None or cross-domain resolution needed.
"""

from __future__ import annotations

import re
from typing import List, Dict, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from corpus_loader import load_corpus

# Number of retrieved passages to return by default
DEFAULT_TOP_K = 6

# Minimum cosine similarity score to include a passage
MIN_SCORE = 0.03


class Retriever:
    """
    TF-IDF retriever built over the support corpus.

    Usage:
        retriever = Retriever()
        retriever.build()
        passages = retriever.retrieve("how do I cancel my subscription", domain="claude", top_k=5)
    """

    def __init__(self) -> None:
        self._passages: List[Dict[str, str]] = []
        self._vectorizers: Dict[str, TfidfVectorizer] = {}
        self._matrices: Dict[str, np.ndarray] = {}
        self._domain_passages: Dict[str, List[int]] = {}  # domain -> list of indices into self._passages
        self._is_built = False

    def build(self, passages: Optional[List[Dict[str, str]]] = None) -> None:
        """
        Build TF-IDF indexes from the loaded corpus.

        Args:
            passages: Optional pre-loaded passages. If None, calls load_corpus().
        """
        if passages is None:
            passages = load_corpus()

        self._passages = passages

        # Group passage indices by domain
        for idx, p in enumerate(passages):
            domain = p["domain"]
            if domain not in self._domain_passages:
                self._domain_passages[domain] = []
            self._domain_passages[domain].append(idx)

        # Build per-domain indexes
        vectorizer_kwargs = {
            "ngram_range": (1, 2),
            "max_df": 0.85,
            "min_df": 1,
            "sublinear_tf": True,
            "strip_accents": "unicode",
            "analyzer": "word",
            "token_pattern": r"(?u)\b\w+\b",
        }

        domains_with_data = list(self._domain_passages.keys())
        for domain in domains_with_data:
            indices = self._domain_passages[domain]
            texts = [passages[i]["text"] for i in indices]
            vect = TfidfVectorizer(**vectorizer_kwargs)
            matrix = vect.fit_transform(texts)
            self._vectorizers[domain] = vect
            self._matrices[domain] = matrix
            print(f"[INFO] Built TF-IDF index for '{domain}': {matrix.shape[0]} passages, {matrix.shape[1]} features")

        # Build global index across all domains
        all_texts = [p["text"] for p in passages]
        global_vect = TfidfVectorizer(**vectorizer_kwargs)
        global_matrix = global_vect.fit_transform(all_texts)
        self._vectorizers["__global__"] = global_vect
        self._matrices["__global__"] = global_matrix
        print(f"[INFO] Built global TF-IDF index: {global_matrix.shape[0]} passages, {global_matrix.shape[1]} features")

        self._is_built = True

    def retrieve(
        self,
        query: str,
        domain: Optional[str] = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> List[Dict]:
        """
        Retrieve the top-k most relevant passages for the given query.

        Args:
            query: The user's question / ticket text.
            domain: If provided, restrict to this domain's index first,
                    then supplement with global results if needed.
                    If None, search the global index across all domains.
            top_k: Number of passages to return.

        Returns:
            List of dicts with keys: domain, file_path, title, text, score
        """
        if not self._is_built:
            raise RuntimeError("Retriever not built. Call build() first.")

        query = _clean_query(query)
        results: List[Dict] = []

        if domain and domain in self._vectorizers:
            results = self._search_domain(query, domain, top_k)

        # If we didn't get enough results (or no domain specified), search globally
        if len(results) < top_k:
            global_results = self._search_global(query, top_k)
            # Merge, deduplicate by file_path+text snippet
            seen = {r["text"][:100] for r in results}
            for r in global_results:
                if r["text"][:100] not in seen:
                    results.append(r)
                    seen.add(r["text"][:100])

        # Sort by score descending and return top_k
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def _search_domain(self, query: str, domain: str, top_k: int) -> List[Dict]:
        """Search within a specific domain index."""
        vect = self._vectorizers[domain]
        matrix = self._matrices[domain]
        indices = self._domain_passages[domain]

        try:
            query_vec = vect.transform([query])
        except Exception:
            return []

        scores = cosine_similarity(query_vec, matrix).flatten()
        top_indices = scores.argsort()[::-1][:top_k * 2]

        results = []
        for local_idx in top_indices:
            score = float(scores[local_idx])
            if score < MIN_SCORE:
                break
            global_idx = indices[local_idx]
            p = self._passages[global_idx]
            results.append({**p, "score": score})

        return results[:top_k]

    def _search_global(self, query: str, top_k: int) -> List[Dict]:
        """Search across all domains."""
        vect = self._vectorizers["__global__"]
        matrix = self._matrices["__global__"]

        try:
            query_vec = vect.transform([query])
        except Exception:
            return []

        scores = cosine_similarity(query_vec, matrix).flatten()
        top_indices = scores.argsort()[::-1][:top_k * 2]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score < MIN_SCORE:
                break
            p = self._passages[idx]
            results.append({**p, "score": score})

        return results[:top_k]

    def retrieve_for_prompt(
        self,
        query: str,
        domain: Optional[str] = None,
        top_k: int = DEFAULT_TOP_K,
        max_chars: int = 6000,
    ) -> Tuple[str, List[str]]:
        """
        Retrieve passages and format them for inclusion in a prompt.

        Returns:
            (formatted_context_string, list_of_source_titles)
        """
        passages = self.retrieve(query, domain=domain, top_k=top_k)

        if not passages:
            return "No relevant documentation found in the support corpus.", []

        sections = []
        char_count = 0
        source_titles = []

        for i, p in enumerate(passages, 1):
            section = (
                f"--- Source {i}: {p['title']} [{p['domain'].upper()}] ---\n"
                f"{p['text']}\n"
            )
            if char_count + len(section) > max_chars:
                break
            sections.append(section)
            char_count += len(section)
            if p["title"] not in source_titles:
                source_titles.append(p["title"])

        return "\n".join(sections), source_titles


def _clean_query(query: str) -> str:
    """Normalize query text for retrieval."""
    # Collapse whitespace
    query = re.sub(r'\s+', ' ', query).strip()
    # Keep only the first 1000 chars — very long prompts can dilute TF-IDF signal
    return query[:1000]


# Module-level singleton
_retriever_instance: Optional[Retriever] = None


def get_retriever() -> Retriever:
    """Return the module-level Retriever singleton, building it if necessary."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = Retriever()
        _retriever_instance.build()
    return _retriever_instance
