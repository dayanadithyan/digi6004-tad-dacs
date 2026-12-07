"""Topic model: NMF on paragraph units, with K chosen by coherence and stability.

Ported from the Methodology v2 pipeline (text_as_data_analysis.ipynb, section 3) and
run on the paragraph units of Step 1.5. Topics are fitted on units with at least
``MIN_TOPIC_TOKENS`` topic tokens; shorter units are projected onto the topics.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

SEED = 42
MIN_TOPIC_TOKENS = 8       # units shorter than this are scored but not used to fit
MIN_DF, MAX_DF = 5, 0.2    # drop very rare words and words in >20% of units (government, people ...)
K_RANGE = tuple(range(5, 11))
STABILITY_RUNS = 10
SUB_MIN_UNITS = 150
SUB_K_RANGE = tuple(range(2, 6))
SUB_STABILITY_RUNS = 5

# A topic is a conflict topic (for A2) if at least three of its top 15 terms are here.
CONFLICT_LEMMAS = {"ltte", "tiger", "war", "troop", "army", "military", "civilian", "tamil", "terrorist",
                   "terrorism", "eelam", "prabhakaran", "idp", "displace", "ceasefire", "security_force",
                   "war_crime"}


def tfidf(docs: pd.Series, min_df: int = MIN_DF, max_df: float = MAX_DF):
    """Fits sublinear TF-IDF on pre-tokenised documents; returns (matrix, vectoriser)."""
    vec = TfidfVectorizer(analyzer=lambda x: x, min_df=min_df, max_df=max_df, sublinear_tf=True)
    return vec.fit_transform(docs), vec


def fit_nmf(x: sparse.csr_matrix, k: int, seed: int = SEED, init: str = "nndsvda") -> NMF:
    """Fits NMF; deterministic with NNDSVDa initialisation."""
    return NMF(n_components=k, init=init, max_iter=1000, random_state=seed).fit(x)


def top_terms(components: np.ndarray, vocab: np.ndarray, n: int = 10) -> list[list[str]]:
    """The n highest-weight terms of each topic, ignoring zero-weight terms."""
    return [[vocab[i] for i in np.argsort(row)[::-1][:n] if row[i] > 0] or ["(empty)"] for row in components]


def npmi_coherence(topics: list[list[str]], binary: sparse.csc_matrix, index: dict[str, int]) -> float:
    """Mean normalised PMI of top-term pairs, with co-occurrence counted within units."""
    n_docs = binary.shape[0]
    scores = []
    for terms in topics:
        cols = binary[:, [index[t] for t in terms]]
        df = np.asarray(cols.sum(axis=0)).ravel() / n_docs
        co = (cols.T @ cols).toarray() / n_docs
        iu = np.triu_indices(len(terms), 1)
        p_ij, p_i, p_j = co[iu], df[iu[0]], df[iu[1]]
        with np.errstate(divide="ignore", invalid="ignore"):
            npmi = np.where(p_ij > 0, np.log(p_ij / (p_i * p_j)) / -np.log(p_ij), -1.0)
        scores.append(npmi.mean())
    return float(np.mean(scores))


def stability(x: sparse.csr_matrix, k: int, reference: list[list[str]], vocab: np.ndarray,
              runs: int, rng: np.random.Generator) -> float:
    """Mean top-term Jaccard agreement between the full fit and fits on 80% subsamples."""
    ref_sets, agreement = [set(t) for t in reference], []
    for _ in range(runs):
        rows = rng.choice(x.shape[0], int(0.8 * x.shape[0]), replace=False)
        sub = [set(t) for t in top_terms(fit_nmf(x[rows], k, init="nndsvdar",
                                                 seed=int(rng.integers(1e9))).components_, vocab)]
        jac = np.array([[len(a & b) / len(a | b) for b in sub] for a in ref_sets])
        r, c = linear_sum_assignment(-jac)
        agreement.append(jac[r, c].mean())
    return float(np.mean(agreement))


def choose_k(x: sparse.csr_matrix, vocab: np.ndarray, k_range: Iterable[int] = K_RANGE,
             runs: int = STABILITY_RUNS, seed: int = SEED) -> pd.DataFrame:
    """Scores each K on coherence and stability; the best combined rank wins, ties to smaller K."""
    rng = np.random.default_rng(seed)
    binary = (x > 0).astype(np.float32).tocsc()
    index = {t: i for i, t in enumerate(vocab)}
    rows = []
    for k in k_range:
        topics = top_terms(fit_nmf(x, k).components_, vocab)
        rows.append({"k": k, "coherence": npmi_coherence(topics, binary, index),
                     "stability": stability(x, k, topics, vocab, runs, rng)})
    scores = pd.DataFrame(rows)
    scores["rank"] = scores["coherence"].rank(ascending=False) + scores["stability"].rank(ascending=False)
    scores["chosen"] = scores.index == scores.sort_values(["rank", "k"]).index[0]
    return scores


def fit_topics(topic_tokens: pd.Series, k: int, fit_mask: pd.Series) -> dict:
    """Fits the parent model on ``fit_mask`` units and projects every unit onto it.

    Returns a dict with the vectoriser, model, vocabulary, top-15 terms per topic, and
    ``weights``: an (n_units x k) array of L1-normalised topic shares.
    """
    x, vec = tfidf(topic_tokens[fit_mask])
    vocab = vec.get_feature_names_out()
    model = fit_nmf(x, k)
    w = normalize(model.transform(vec.transform(topic_tokens)), norm="l1")
    return {"vectoriser": vec, "model": model, "vocab": vocab, "x": x,
            "terms": top_terms(model.components_, vocab, 15), "weights": w}


def fit_subtopics(topic_tokens: pd.Series, dominant: np.ndarray, fit_mask: pd.Series, parent: int,
                  seed: int = SEED) -> dict | None:
    """Refits TF-IDF and NMF on the units dominated by one parent topic (None if too few)."""
    docs = topic_tokens[(dominant == parent) & fit_mask.to_numpy()]
    if len(docs) < SUB_MIN_UNITS:
        return None
    x, vec = tfidf(docs, min_df=3, max_df=0.6)
    vocab = vec.get_feature_names_out()
    scores = choose_k(x, vocab, SUB_K_RANGE, SUB_STABILITY_RUNS, seed)
    k = int(scores.loc[scores["chosen"], "k"].iloc[0])
    model = fit_nmf(x, k)
    return {"k": k, "terms": top_terms(model.components_, vocab, 10),
            "sizes": np.bincount(model.transform(x).argmax(axis=1), minlength=k)}


def editorial_shares(weights: np.ndarray, units: pd.DataFrame, n_tokens: pd.Series) -> pd.DataFrame:
    """Length-weighted mean of unit topic shares for each editorial (rows sum to 1)."""
    w = weights * n_tokens.to_numpy()[:, None]
    agg = pd.DataFrame(w, columns=range(weights.shape[1])).groupby(units["editorial_id"].to_numpy()).sum()
    return agg.div(agg.sum(axis=1).replace(0, np.nan), axis=0).fillna(0).rename_axis("editorial_id")


def conflict_topics(terms: list[list[str]], min_overlap: int = 3) -> list[int]:
    """Topics with at least ``min_overlap`` conflict lemmas among their top terms."""
    return [k for k, t in enumerate(terms) if len(CONFLICT_LEMMAS & set(t)) >= min_overlap]
