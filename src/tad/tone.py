"""Tone (descriptive only): VADER and the Hu & Liu opinion lexicon on entity-masked sentences.

Both lexicons were built for social media and product reviews, so tone is reported
by topic and period but never tested. Names are masked first so that words such as
*Tiger* or *Liberation* in names carry no lexicon valence.
"""

from __future__ import annotations

import re

import nltk
import numpy as np
import pandas as pd

MASK_LABELS = {"PERSON", "ORG", "GPE", "NORP", "LOC", "FAC", "EVENT", "LAW", "WORK_OF_ART"}
_WORD = re.compile(r"[a-z]+(?:-[a-z]+)?")


def _ensure_nltk() -> None:
    for res, path in (("vader_lexicon", "sentiment/vader_lexicon.zip"), ("opinion_lexicon", "corpora/opinion_lexicon")):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(res, quiet=True)


def masked_sentences(tokens: pd.DataFrame) -> pd.DataFrame:
    """Sentence text rebuilt from tokens, with each named entity replaced by 'ENTITY'."""
    t = tokens[["editorial_id", "para_id", "sent_id", "token", "ent_type", "ent_iob"]].copy()
    masked = t["ent_type"].astype(str).isin(MASK_LABELS)
    t["out"] = t["token"].where(~masked, "ENTITY")
    t = t[~(masked & t["ent_iob"].astype(str).eq("I"))]      # one placeholder per entity
    out = t.groupby(["editorial_id", "sent_id"], observed=True, sort=False).agg(
        para_id=("para_id", "first"), masked=("out", " ".join))
    return out.reset_index()


def score_sentences(sents: pd.DataFrame) -> pd.DataFrame:
    """Adds VADER compound and Hu & Liu (positive - negative words per word) scores."""
    _ensure_nltk()
    from nltk.corpus import opinion_lexicon
    from nltk.sentiment import SentimentIntensityAnalyzer
    vader = SentimentIntensityAnalyzer()
    pos, neg = set(opinion_lexicon.positive()), set(opinion_lexicon.negative())

    def hu_liu(text: str) -> float:
        words = _WORD.findall(text.lower())
        return (sum(w in pos for w in words) - sum(w in neg for w in words)) / max(len(words), 1)

    out = sents.copy()
    out["vader"] = [vader.polarity_scores(t)["compound"] for t in out["masked"]]
    out["hu_liu"] = out["masked"].map(hu_liu)
    return out


def unit_tone(scored: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Mean sentence tone per unit, aligned to ``units`` row order."""
    pmap = units.explode("para_ids").set_index(["editorial_id", "para_ids"])["unit_id"]
    uid = [pmap.get((e, p)) for e, p in zip(scored["editorial_id"].astype(str), scored["para_id"])]
    tone = scored.assign(unit_id=uid).groupby("unit_id")[["vader", "hu_liu"]].mean()
    return tone.reindex(units["unit_id"]).reset_index(drop=True)


def topic_tone(units: pd.DataFrame, weights: np.ndarray, n_tokens: pd.Series, score: str,
               labels: dict[int, str], n_boot: int = 2_000, seed: int = 42) -> pd.DataFrame:
    """Topic-weighted tone per window with 95% bootstrap intervals over editorials."""
    rng = np.random.default_rng(seed)
    w = weights * n_tokens.to_numpy()[:, None]
    rows = []
    for period in ("before", "after"):
        in_p = units["period"].eq(period).to_numpy() & units[score].notna().to_numpy()
        ed = units.loc[in_p, "editorial_id"].to_numpy()
        for k in range(weights.shape[1]):
            f = pd.DataFrame({"ed": ed, "num": w[in_p, k] * units.loc[in_p, score].to_numpy(),
                              "den": w[in_p, k]}).groupby("ed").sum()
            num, den = f["num"].to_numpy(), f["den"].to_numpy()
            idx = rng.integers(0, len(num), size=(n_boot, len(num)))
            boot = num[idx].sum(axis=1) / den[idx].sum(axis=1)
            rows.append({"topic": labels[k], "period": period, "tone": num.sum() / den.sum(),
                         "low": np.nanpercentile(boot, 2.5), "high": np.nanpercentile(boot, 97.5)})
    return pd.DataFrame(rows)


def vader_drivers(scored: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """The lexicon words that move VADER most in this corpus (count x |valence|)."""
    from nltk.sentiment import SentimentIntensityAnalyzer
    lex = SentimentIntensityAnalyzer().lexicon
    words = pd.Series([w for t in scored["masked"] for w in _WORD.findall(t.lower()) if w in lex])
    out = words.value_counts().rename("count").to_frame()
    out["valence"] = out.index.map(lex)
    out["weight"] = out["count"] * out["valence"].abs()
    return out.nlargest(n, "weight")
