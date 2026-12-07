"""Measure B: framing with Latent Semantic Scaling (Watanabe 2021), plus the validation sample.

Second-run design:
* word vectors are learned from every sentence in the corpus (SVD of a sentence-by-term matrix);
* each word's polarity is its closeness to the reconciliation seeds minus its closeness to the
  security seeds (or, with security seeds only, minus its closeness to the security seeds);
* only in-scope paragraph units are scored, and words that define the scope (the Measure A
  dictionary) or the seeds themselves never contribute to a score;
* editorial score = word-weighted mean of its in-scope units, standardised across editorials.

Nothing here runs until the seed list is frozen (seeds.freeze_seeds).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from . import paths

SVD_DIMS = 300
MIN_DF = 5
MIN_TERM_FREQ = 10
SEED = 42

# Lemma forms of the Measure A dictionary plus the removed topic seeds: they decide which
# units are scored, so they must not also decide the score.
SCOPE_LEMMAS = {
    "ltte", "tiger", "prabhakaran", "eelam", "wanni", "vanni", "kilinochchi", "mullaitivu", "ceasefire",
    "separatism", "separatist", "security_force", "idp", "displace", "displaced", "menik", "tamil_diaspora",
    "war_crime", "devolution", "thirteenth_amendment", "war", "troop", "army", "military", "offensive",
    "battle", "civilian", "tamil", "north", "northern", "refugee", "resettle", "resettlement",
    "security", "defence",
}


def load_frozen(path: Path = paths.PROCESSED / "seeds_frozen.csv") -> dict[str, list[str]] | None:
    """The frozen seeds as {pole: [seeds]}, or None if the list has not been frozen yet."""
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return {pole: g["seed"].tolist() for pole, g in df.groupby("pole")}


def term_embeddings(lemma_lists: pd.Series, dims: int = SVD_DIMS, min_df: int = MIN_DF,
                    seed: int = SEED) -> tuple[np.ndarray, dict[str, int]]:
    """Unit-length word vectors from a truncated SVD of the sentence-by-term count matrix."""
    vec = CountVectorizer(analyzer=lambda x: x, min_df=min_df)
    dfm = vec.fit_transform(lemma_lists)
    svd = TruncatedSVD(n_components=dims, random_state=seed).fit(dfm)
    return normalize(svd.components_.T), {t: i for i, t in enumerate(vec.get_feature_names_out())}


def polarity(vectors: np.ndarray, index: dict[str, int], seeds: dict[str, list[str]]) -> pd.Series:
    """Word polarity: + towards reconciliation, - towards security.

    With both poles: cosine to the reconciliation centroid minus cosine to the security centroid.
    With security seeds only: minus the cosine to the security centroid.
    """
    centroid = {p: vectors[[index[w] for w in ws if w in index]].mean(axis=0) for p, ws in seeds.items()}
    axis = centroid.get("reconciliation", 0) - centroid["security"]
    return pd.Series(vectors @ axis, index=list(index), name="polarity")


def score_units(units: pd.DataFrame, g: pd.Series, seeds: dict[str, list[str]],
                min_term_freq: int = MIN_TERM_FREQ) -> tuple[pd.DataFrame, list[str]]:
    """Scores in-scope units; returns (units with ``b_raw`` and ``n_scored``, scoring vocabulary)."""
    scope = units[units["in_scope"]]
    freq = Counter(t for ts in scope["lemmas"] for t in ts)
    seed_set = {w for ws in seeds.values() for w in ws}
    vocab = sorted(t for t, c in freq.items()
                   if c >= min_term_freq and t not in seed_set and t not in SCOPE_LEMMAS and t in g.index)
    gv = g[vocab]
    raw, n = [], []
    for ts in scope["lemmas"]:
        hits = [gv[t] for t in ts if t in gv.index]
        raw.append(np.mean(hits) if hits else np.nan)
        n.append(len(hits))
    out = units.copy()
    out.loc[scope.index, "b_raw"] = raw
    out.loc[scope.index, "n_scored"] = n
    return out, vocab


def editorial_scores(units: pd.DataFrame) -> pd.Series:
    """Word-weighted mean of unit scores per editorial, standardised across editorials."""
    s = units.dropna(subset=["b_raw"])
    s = s[s["n_scored"] > 0]
    raw = (s["b_raw"] * s["n_scored"]).groupby(s["editorial_id"]).sum() / s.groupby("editorial_id")["n_scored"].sum()
    return ((raw - raw.mean()) / raw.std()).rename("B")


def validation_sample(units: pd.DataFrame, n: int = 100, bands: int = 5, seed: int = SEED,
                      out_dir: Path = paths.PROCESSED) -> pd.DataFrame:
    """Draws a blind coding sample from in-window, in-scope scored units.

    Equal numbers per score band (quintiles) and, within a band, per side of the break.
    Writes two files: ``validation_to_code.csv`` (id and text only, plus empty coding columns)
    and ``validation_key.csv`` (id -> unit, date, window, score). Keep the key closed until coding is done.
    """
    pool = units[units["in_scope"] & units["period"].isin(["before", "after"]) & units["b_raw"].notna()].copy()
    pool["band"] = pd.qcut(pool["b_raw"], bands, labels=False)
    per_cell = n // (bands * 2)
    rng = np.random.default_rng(seed)
    picks = [g.sample(min(per_cell, len(g)), random_state=int(rng.integers(1e9)))
             for _, g in pool.groupby(["band", "period"])]
    sample = pd.concat(picks).sample(frac=1, random_state=seed).reset_index(drop=True)
    sample["code_id"] = [f"V{i:03d}" for i in range(1, len(sample) + 1)]
    to_code = sample[["code_id", "text"]].assign(
        frame="", problem="", cause="", moral_evaluation="", remedy="", notes="")
    key = sample[["code_id", "unit_id", "editorial_id", "period", "band", "b_raw"]]
    to_code.to_csv(out_dir / "validation_to_code.csv", index=False)
    key.to_csv(out_dir / "validation_key.csv", index=False)
    return key
