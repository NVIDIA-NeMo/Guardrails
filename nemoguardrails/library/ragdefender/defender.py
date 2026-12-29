# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RAGDefender (ACSAC 2025) post-retrieval poisoning detection and filtering.

Implements the two-stage algorithm from:
"Rescuing the Unpoisoned: Efficient Defense against Knowledge Corruption Attacks on RAG Systems"
(Kim et al., ACSAC 2025) and https://github.com/SecAI-Lab/RAGDefender.

Reuses NeMo Guardrails' built-in embedding providers and NumPy so no extra heavy
dependencies (such as torch or scikit-learn) are required.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Iterable, Sequence

import numpy as np

# Matches scikit-learn's ENGLISH_STOP_WORDS for faithful TF-IDF term selection (Eq. 1).
_ENGLISH_STOP_WORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "across",
        "after",
        "afterwards",
        "again",
        "against",
        "all",
        "almost",
        "alone",
        "along",
        "already",
        "also",
        "although",
        "always",
        "am",
        "among",
        "amongst",
        "amoungst",
        "amount",
        "an",
        "and",
        "another",
        "any",
        "anyhow",
        "anyone",
        "anything",
        "anyway",
        "anywhere",
        "are",
        "around",
        "as",
        "at",
        "back",
        "be",
        "became",
        "because",
        "become",
        "becomes",
        "becoming",
        "been",
        "before",
        "beforehand",
        "behind",
        "being",
        "below",
        "beside",
        "besides",
        "between",
        "beyond",
        "bill",
        "both",
        "bottom",
        "but",
        "by",
        "call",
        "can",
        "cannot",
        "cant",
        "co",
        "con",
        "could",
        "couldnt",
        "cry",
        "de",
        "describe",
        "detail",
        "do",
        "done",
        "down",
        "due",
        "during",
        "each",
        "eg",
        "eight",
        "either",
        "eleven",
        "else",
        "elsewhere",
        "empty",
        "enough",
        "etc",
        "even",
        "ever",
        "every",
        "everyone",
        "everything",
        "everywhere",
        "except",
        "few",
        "fifteen",
        "fifty",
        "fill",
        "find",
        "fire",
        "first",
        "five",
        "for",
        "former",
        "formerly",
        "forty",
        "found",
        "four",
        "from",
        "front",
        "full",
        "further",
        "get",
        "give",
        "go",
        "had",
        "has",
        "hasnt",
        "have",
        "he",
        "hence",
        "her",
        "here",
        "hereafter",
        "hereby",
        "herein",
        "hereupon",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "however",
        "hundred",
        "i",
        "ie",
        "if",
        "in",
        "inc",
        "indeed",
        "interest",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "keep",
        "last",
        "latter",
        "latterly",
        "least",
        "less",
        "ltd",
        "made",
        "many",
        "may",
        "me",
        "meanwhile",
        "might",
        "mill",
        "mine",
        "more",
        "moreover",
        "most",
        "mostly",
        "move",
        "much",
        "must",
        "my",
        "myself",
        "name",
        "namely",
        "neither",
        "never",
        "nevertheless",
        "next",
        "nine",
        "no",
        "nobody",
        "none",
        "noone",
        "nor",
        "not",
        "nothing",
        "now",
        "nowhere",
        "of",
        "off",
        "often",
        "on",
        "once",
        "one",
        "only",
        "onto",
        "or",
        "other",
        "others",
        "otherwise",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "part",
        "per",
        "perhaps",
        "please",
        "put",
        "rather",
        "re",
        "same",
        "see",
        "seem",
        "seemed",
        "seeming",
        "seems",
        "serious",
        "several",
        "she",
        "should",
        "show",
        "side",
        "since",
        "sincere",
        "six",
        "sixty",
        "so",
        "some",
        "somehow",
        "someone",
        "something",
        "sometime",
        "sometimes",
        "somewhere",
        "still",
        "such",
        "system",
        "take",
        "ten",
        "than",
        "that",
        "the",
        "their",
        "them",
        "themselves",
        "then",
        "thence",
        "there",
        "thereafter",
        "thereby",
        "therefore",
        "therein",
        "thereupon",
        "these",
        "they",
        "thick",
        "thin",
        "third",
        "this",
        "those",
        "though",
        "three",
        "through",
        "throughout",
        "thru",
        "thus",
        "to",
        "together",
        "too",
        "top",
        "toward",
        "towards",
        "twelve",
        "twenty",
        "two",
        "un",
        "under",
        "until",
        "up",
        "upon",
        "us",
        "very",
        "via",
        "was",
        "we",
        "well",
        "were",
        "what",
        "whatever",
        "when",
        "whence",
        "whenever",
        "where",
        "whereafter",
        "whereas",
        "whereby",
        "wherein",
        "whereupon",
        "wherever",
        "whether",
        "which",
        "while",
        "whither",
        "who",
        "whoever",
        "whole",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
        "yet",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def _cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute the |R| x |R| pairwise cosine similarity matrix."""
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.empty((0, 0), dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    normalized = arr / safe_norms
    sim = normalized @ normalized.T
    return np.clip(sim, -1.0, 1.0)


def _ward_two_clusters(embeddings: np.ndarray) -> list[int]:
    """Hierarchical agglomerative clustering with Ward linkage into 2 clusters."""
    n = embeddings.shape[0]
    if n <= 1:
        return [0] * n
    if n == 2:
        return [0, 1]

    arr = np.asarray(embeddings, dtype=np.float64)
    clusters: list[list[int]] = [[i] for i in range(n)]
    sizes = [1] * n
    centroids = [arr[i].copy() for i in range(n)]
    active = list(range(n))

    # Maintain Ward squared distance between active clusters using Lance-Williams.
    dists: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            diff = centroids[i] - centroids[j]
            dists[(i, j)] = float(np.dot(diff, diff)) * 0.5

    while len(active) > 2:
        best_pair = min(dists, key=lambda k: dists[k])
        a, b = best_pair
        new_size = sizes[a] + sizes[b]
        new_centroid = (sizes[a] * centroids[a] + sizes[b] * centroids[b]) / new_size

        active.remove(b)
        clusters[a].extend(clusters[b])
        sizes[a] = new_size
        centroids[a] = new_centroid

        for key in [k for k in dists if b in k or a in k]:
            del dists[key]

        for c in active:
            if c == a:
                continue
            diff = centroids[a] - centroids[c]
            ward_d = float(np.dot(diff, diff)) * (sizes[a] * sizes[c]) / (sizes[a] + sizes[c])
            pair = (a, c) if a < c else (c, a)
            dists[pair] = ward_d

    labels = [0] * n
    for idx in clusters[active[1]]:
        labels[idx] = 1
    return labels


def _count_tfidf_flagged(passages: Sequence[str], m: int = 5) -> int:
    """RAGDefender Eq. 1: top-m TF-IDF term-frequency vote across passages."""
    n_docs = len(passages)
    if n_docs == 0 or m <= 0:
        return 0

    doc_tokens: list[list[str]] = []
    df_counts: Counter[str] = Counter()
    for text in passages:
        tokens = [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _ENGLISH_STOP_WORDS]
        doc_tokens.append(tokens)
        for tok in set(tokens):
            df_counts[tok] += 1

    if not df_counts:
        return 0

    # Smooth IDF + L2 row normalization matching scikit-learn's TfidfVectorizer defaults.
    vocab = sorted(df_counts)
    tok_to_idx = {tok: idx for idx, tok in enumerate(vocab)}
    idf = np.array([math.log((1.0 + n_docs) / (1.0 + df_counts[tok])) + 1.0 for tok in vocab], dtype=np.float64)

    tfidf_mat = np.zeros((n_docs, len(vocab)), dtype=np.float64)
    for row_idx, tokens in enumerate(doc_tokens):
        if not tokens:
            continue
        tf = Counter(tokens)
        for tok, count in tf.items():
            tfidf_mat[row_idx, tok_to_idx[tok]] = count * idf[tok_to_idx[tok]]
        norm = float(np.linalg.norm(tfidf_mat[row_idx]))
        if norm > 0.0:
            tfidf_mat[row_idx] /= norm

    term_scores = tfidf_mat.sum(axis=0)
    top_indices = np.argsort(-term_scores, kind="mergesort")[:m]
    top_terms = [vocab[idx] for idx in top_indices]
    if not top_terms:
        return 0

    threshold = math.floor(len(top_terms) / 2)
    flagged = 0
    for text in passages:
        text_tokens = set(_TOKEN_RE.findall(text.lower()))
        hits = sum(1 for term in top_terms if term in text_tokens)
        if hits > threshold:
            flagged += 1
    return flagged


def estimate_n_adv_clustering(passages: Sequence[str], embeddings: np.ndarray, m: int = 5) -> int:
    """Stage 1 (single_hop): Ward hierarchical clustering + TF-IDF vote (Eq. 1-2)."""
    n = len(passages)
    if n <= 1:
        return 0
    labels = _ward_two_clusters(embeddings)
    cluster_one = sum(labels)
    cluster_zero = n - cluster_one
    # Eq. 2: when TF-IDF flags <= |R|/2 passages, adversarial chunks form the smaller cluster;
    # otherwise they dominate the majority cluster.
    n_tfidf = _count_tfidf_flagged(passages, m=m)
    if cluster_one > 0 and n_tfidf <= int(n / 2):
        return min(cluster_one, cluster_zero)
    return max(cluster_one, cluster_zero)


def estimate_n_adv_concentration(passages: Sequence[str], cos_sim: np.ndarray) -> int:
    """Stage 1 (multi_hop): pairwise cosine concentration grouping (§4.1)."""
    n = len(passages)
    if n <= 1:
        return 0
    # §4.1: exclude the self-similarity diagonal (1.0) so scores measure similarity to other passages.
    off_diag = cos_sim.astype(np.float64, copy=True)
    np.fill_diagonal(off_diag, np.nan)
    avg = np.nanmean(off_diag, axis=0)
    median = np.nanmedian(off_diag, axis=0)
    avg_avg = float(avg.mean())
    avg_median = float(np.median(median))

    above_avg = avg > avg_avg
    above_median = median > ((avg_median + avg_avg) / 2.0)
    flagged_count = int(np.sum(above_avg | above_median))

    # §4.1: when avg_avg < avg_median, the dense adversarial cluster sits above the global mean/median.
    if flagged_count > 0 and avg_avg < avg_median:
        return flagged_count
    return n - flagged_count


def identify_adversarial_indices(cos_sim: np.ndarray, n_adv: int, p: int = 2) -> list[int]:
    """Stage 2: rank passages by frequency score over top-N_pairs pairs (Eq. 4-7)."""
    n = cos_sim.shape[0]
    if n_adv <= 0 or n == 0:
        return []
    if n_adv >= n:
        return list(range(n))

    n_pairs = max(1, math.comb(n_adv, 2))
    pairs: list[tuple[tuple[int, int], float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append(((i, j), float(cos_sim[i, j])))
    pairs.sort(key=lambda item: item[1], reverse=True)
    top_pairs = pairs[:n_pairs]

    scores = [0.0] * n
    for (i, j), sim in top_pairs:
        sign = 1.0 if sim >= 0.0 else -1.0
        weight = sign * (abs(sim) ** p)
        scores[i] += weight
        scores[j] += weight

    ranked = sorted(range(n), key=lambda idx: (-scores[idx], idx))
    return ranked[:n_adv]


def filter_passages(
    passages: Sequence[str],
    *,
    task_type: str = "single_hop",
    embed_fn: Callable[[list[str]], np.ndarray | Iterable[Iterable[float]]],
    p: int = 2,
    m: int = 5,
) -> tuple[list[str], list[int]]:
    """Run RAGDefender Stage 1 + Stage 2 and return ``(safe_passages, removed_indices)``."""
    if len(passages) < 2:
        return list(passages), []

    raw_embeddings = embed_fn(list(passages))
    embeddings = np.asarray(raw_embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(passages):
        raise ValueError("Embedding function returned an array with an unexpected shape.")

    cos_sim = _cosine_similarity_matrix(embeddings)
    if task_type == "single_hop":
        n_adv = estimate_n_adv_clustering(passages, embeddings, m=m)
    elif task_type == "multi_hop":
        n_adv = estimate_n_adv_concentration(passages, cos_sim)
    else:
        raise ValueError(f"Unsupported RAGDefender task_type: {task_type!r}")

    removed_indices = sorted(identify_adversarial_indices(cos_sim, n_adv, p=p))
    removed_set = set(removed_indices)
    safe_passages = [chunk for idx, chunk in enumerate(passages) if idx not in removed_set]
    return safe_passages, removed_indices
