"""Corpus-linguistic summary statistics, per editorial and per year.

Conventions used throughout
---------------------------
* A *word* is an alphabetic token (spaCy ``is_alpha``): punctuation, numbers and
  clitics such as 's / n't are excluded. Word *types* are lower-cased forms.
* Lexical-diversity measures are computed per editorial and then averaged by year,
  because pooled measures (e.g. a year's total vocabulary) grow with the number of
  words in that year and years differ in size. ``rarefied_types`` gives the pooled
  view at an equal sample size instead.
* Frequencies are reported per 10,000 words so years of different size compare.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import gammaln

CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}   # lexical (content) word classes
DOMAIN_STOPWORDS = {"sri", "lanka", "lankan"}            # per methodology: drop the country name


# --------------------------------------------------------------------------- lexical diversity

def ttr(words: list[str]) -> float:
    """Type-token ratio. Falls as texts get longer, so compare only like-sized texts."""
    return len(set(words)) / len(words) if words else np.nan


def mattr(words: list[str], window: int = 100) -> float:
    """Moving-average TTR (Covington & McFall 2010): mean TTR over every window of ``window`` words.

    Largely independent of text length. The shortest editorial has ~110 words, so
    the window is 100 rather than the more usual 500.
    """
    n = len(words)
    if n == 0:
        return np.nan
    if n <= window:
        return ttr(words)
    counts = Counter(words[:window])
    total = len(counts)
    for i in range(window, n):
        out_w, in_w = words[i - window], words[i]
        counts[out_w] -= 1
        if counts[out_w] == 0:
            del counts[out_w]
        counts[in_w] += 1
        total += len(counts)
    return total / ((n - window + 1) * window)


def _mtld_pass(words: list[str], threshold: float) -> float:
    factors, types, count = 0.0, set(), 0
    for w in words:
        count += 1
        types.add(w)
        if len(types) / count <= threshold:
            factors += 1
            types, count = set(), 0
    if count:
        factors += (1 - len(types) / count) / (1 - threshold)
    return len(words) / factors if factors else np.nan


def mtld(words: list[str], threshold: float = 0.72) -> float:
    """Measure of Textual Lexical Diversity (McCarthy & Jarvis 2010), mean of forward and backward passes.

    Roughly: the average number of words before the running TTR falls to 0.72.
    Higher = more varied vocabulary.
    """
    if not words:
        return np.nan
    return (_mtld_pass(words, threshold) + _mtld_pass(words[::-1], threshold)) / 2


def yules_k(words: list[str]) -> float:
    """Yule's K: vocabulary *repetitiveness*, roughly length-independent. Higher = more repetition."""
    n = len(words)
    if n == 0:
        return np.nan
    freq_of_freqs = Counter(Counter(words).values())
    s2 = sum(i * i * v for i, v in freq_of_freqs.items())
    return 1e4 * (s2 - n) / (n * n)


def hapax_ratio(words: list[str]) -> float:
    """Share of types that occur exactly once (hapax legomena / types)."""
    c = Counter(words)
    return sum(1 for v in c.values() if v == 1) / len(c) if c else np.nan


# --------------------------------------------------------------------------- readability

@lru_cache(maxsize=200_000)
def _syllables(word: str) -> int:
    import textstat
    return max(1, textstat.syllable_count(word))


def flesch_scores(words: list[str], n_sents: int) -> tuple[float, float]:
    """Flesch Reading Ease and Flesch-Kincaid Grade from our own word/sentence counts.

    Uses spaCy's sentence split (not textstat's) so readability agrees with the
    sentence-length figures. Reading Ease: higher = easier (30-50 = 'difficult',
    typical of broadsheet editorials). Grade: approximate US school grade.
    """
    if not words or not n_sents:
        return np.nan, np.nan
    wps = len(words) / n_sents
    spw = sum(_syllables(w) for w in words) / len(words)
    return 206.835 - 1.015 * wps - 84.6 * spw, 0.39 * wps + 11.8 * spw - 15.59


# --------------------------------------------------------------------------- per-editorial table

def editorial_metrics(tokens: pd.DataFrame, mattr_window: int = 100) -> pd.DataFrame:
    """One row per editorial with size, sentence, lexical-diversity, density and readability measures."""
    rows = []
    for eid, d in tokens.groupby("editorial_id", observed=True, sort=False):
        alpha = d[d["is_alpha"]]
        words = alpha["lower"].tolist()
        n_w = len(words)
        sent_len = alpha.groupby("sent_id").size().reindex(d["sent_id"].unique(), fill_value=0)
        n_s = int(d["sent_id"].nunique())
        fre, fkg = flesch_scores(words, n_s)
        rows.append({
            "editorial_id": eid,
            "year": int(d["year"].iat[0]),
            "n_tokens": len(d),
            "n_words": n_w,
            "n_types": len(set(words)),
            "n_lemma_types": alpha["lemma"].nunique(),
            "n_sentences": n_s,
            "n_paragraphs": int(d["para_id"].nunique()),
            "mean_sent_len": sent_len.mean(),
            "sd_sent_len": sent_len.std(),
            "mean_word_len": float(np.mean([len(w) for w in words])) if words else np.nan,
            "ttr": ttr(words),
            "mattr": mattr(words, mattr_window),
            "mtld": mtld(words),
            "yules_k": yules_k(words),
            "hapax_ratio": hapax_ratio(words),
            "lexical_density": alpha["pos"].isin(CONTENT_POS).mean() if n_w else np.nan,
            "stopword_share": alpha["is_stop"].mean() if n_w else np.nan,
            "flesch_reading_ease": fre,
            "fk_grade": fkg,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- per-year tables

SIZE_COLS = ["n_words", "n_sentences", "n_paragraphs"]
STYLE_COLS = ["mean_sent_len", "mean_word_len", "mattr", "mtld", "yules_k", "hapax_ratio",
              "lexical_density", "stopword_share", "flesch_reading_ease", "fk_grade", "ttr"]


def yearly_overview(editorials: pd.DataFrame, metrics: pd.DataFrame, tokens: pd.DataFrame) -> pd.DataFrame:
    """Corpus size per year: editorials, editions, words, and pooled vocabulary."""
    ed = editorials.groupby("year").agg(
        n_editorials=("editorial_id", "size"),
        n_editions=("edition_code", "nunique"),
        first_edition=("edition_date", "min"),
        last_edition=("edition_date", "max"),
    )
    m = metrics.groupby("year").agg(
        words_total=("n_words", "sum"), words_mean=("n_words", "mean"),
        words_median=("n_words", "median"), words_min=("n_words", "min"), words_max=("n_words", "max"),
        sentences_total=("n_sentences", "sum"), paragraphs_total=("n_paragraphs", "sum"),
    )
    alpha = tokens[tokens["is_alpha"]]
    v = alpha.groupby("year").agg(types_pooled=("lower", "nunique"), lemma_types_pooled=("lemma", "nunique"))
    out = ed.join(m).join(v)
    out["pieces_per_edition"] = out["n_editorials"] / out["n_editions"]
    out["share_of_corpus_words"] = out["words_total"] / out["words_total"].sum()
    return out


def yearly_style(metrics: pd.DataFrame, cols: list[str] = STYLE_COLS) -> pd.DataFrame:
    """Mean and standard deviation by year of each per-editorial measure (wide table, (measure, stat) columns)."""
    return metrics.groupby("year")[cols].agg(["mean", "std"])


def yearly_means(metrics: pd.DataFrame, cols: list[str] = STYLE_COLS) -> pd.DataFrame:
    return metrics.groupby("year")[cols].mean()


def rarefied_types(tokens: pd.DataFrame, n: int | None = None, by: str = "year",
                   unit: str = "lower") -> pd.Series:
    """Expected number of distinct word types in a random sample of ``n`` words from each group.

    Rarefaction (Hurlbert 1971) puts every year on the same footing: it answers
    'how many different words would we see if every year had exactly n words?'.
    Computed exactly (no random draws). ``n`` defaults to the smallest group size.
    """
    alpha = tokens[tokens["is_alpha"]]
    sizes = alpha.groupby(by).size()
    n = int(n or sizes.min())
    out = {}
    for key, d in alpha.groupby(by):
        f = d[unit].value_counts().to_numpy()
        N = f.sum()
        # P(type absent from sample) = C(N - f, n) / C(N, n)
        with np.errstate(invalid="ignore"):
            log_absent = (gammaln(N - f + 1) - gammaln(N - f - n + 1)
                          - gammaln(N + 1) + gammaln(N - n + 1))
        absent = np.where(N - f >= n, np.exp(log_absent), 0.0)
        out[key] = float((1 - absent).sum())
    return pd.Series(out, name=f"types_in_{n}_words")


def pos_profile(tokens: pd.DataFrame, by: str = "year") -> pd.DataFrame:
    """Share of each universal POS tag among words (alphabetic tokens), by group. Rows sum to 1."""
    alpha = tokens[tokens["is_alpha"]]
    tab = pd.crosstab(alpha[by], alpha["pos"].astype(str), normalize="index")
    return tab[tab.mean().sort_values(ascending=False).index]


def entity_rates(entities: pd.DataFrame, words_per_group: pd.Series, by: str = "year",
                 labels: tuple[str, ...] = ("PERSON", "ORG", "GPE", "NORP", "DATE", "LAW", "EVENT")) -> pd.DataFrame:
    """Named-entity mentions per 1,000 words, by group and entity label."""
    tab = pd.crosstab(entities[by], entities["label"])
    tab = tab.reindex(columns=[l for l in labels if l in tab.columns])
    return tab.div(words_per_group.reindex(tab.index), axis=0) * 1000


def top_entities(entities: pd.DataFrame, label: str, n: int = 10, by: str = "year") -> pd.DataFrame:
    """Most frequent entity strings of one label, by group (wide: one column per group)."""
    e = entities[entities["label"] == label]
    out = {}
    for key, d in e.groupby(by):
        vc = d["text"].value_counts().head(n)
        out[key] = [f"{t} ({c})" for t, c in vc.items()] + [""] * (n - len(vc))
    return pd.DataFrame(out, index=range(1, n + 1))


# --------------------------------------------------------------------------- frequency & keyness

def content_mask(tokens: pd.DataFrame, extra_stop: set[str] = DOMAIN_STOPWORDS) -> pd.Series:
    """Alphabetic content tokens: not a stopword, not in ``extra_stop``, and at least 2 letters."""
    return (tokens["is_alpha"] & ~tokens["is_stop"] & tokens["lemma"].str.len().ge(2)
            & ~tokens["lemma"].isin(extra_stop))


def frequency_table(tokens: pd.DataFrame, by: str = "year", unit: str = "lemma",
                    content_only: bool = True) -> pd.DataFrame:
    """Term counts by group (rows = terms, columns = groups). ``unit`` is 'lemma' or 'lower'."""
    t = tokens[content_mask(tokens)] if content_only else tokens[tokens["is_alpha"]]
    return pd.crosstab(t[unit], t[by])


def words_per_group(tokens: pd.DataFrame, by: str = "year") -> pd.Series:
    """Total alphabetic words per group: the denominator for every per-10k rate."""
    return tokens[tokens["is_alpha"]].groupby(by).size()


def top_terms(freq: pd.DataFrame, n: int = 15, per: float = 1e4,
              denom: pd.Series | None = None) -> pd.DataFrame:
    """Top-n terms per group, shown as 'term (rate per 10k words)'."""
    denom = denom if denom is not None else freq.sum()
    rates = freq.div(denom, axis=1) * per
    out = {}
    for col in rates.columns:
        s = rates[col].nlargest(n)
        out[col] = [f"{t} ({v:.0f})" for t, v in s.items()]
    return pd.DataFrame(out, index=range(1, n + 1))


def log_likelihood(a: np.ndarray, b: np.ndarray, c: float, d: float) -> np.ndarray:
    """Unsigned log-likelihood G2 (Dunning 1993) for counts ``a`` and ``b`` in corpora of size ``c`` and ``d``."""
    e1 = c * (a + b) / (c + d)
    e2 = d * (a + b) / (c + d)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * (np.where(a > 0, a * np.log(a / e1), 0) + np.where(b > 0, b * np.log(b / e2), 0))


def keyness(target: pd.Series, reference: pd.Series, target_size: int, reference_size: int,
            min_freq: int = 10) -> pd.DataFrame:
    """Keywords of a target corpus against a reference corpus.

    * ``g2``: log-likelihood (Dunning 1993; Rayson & Garside 2000), signed + for
      overuse in the target. |G2| > 15.13 is p < 0.0001 (1 d.f.).
    * ``log_ratio``: effect size (Hardie 2014) = log2 of the ratio of relative
      frequencies; +1 means twice as frequent in the target. Zero counts get 0.5.
    """
    terms = target.index.union(reference.index)
    a = target.reindex(terms, fill_value=0).astype(float)
    b = reference.reindex(terms, fill_value=0).astype(float)
    c, d = float(target_size), float(reference_size)
    g2 = log_likelihood(a.to_numpy(), b.to_numpy(), c, d)
    rel_a, rel_b = a / c, b / d
    sign = np.where(rel_a >= rel_b, 1, -1)
    log_ratio = np.log2(np.maximum(a, 0.5) / c) - np.log2(np.maximum(b, 0.5) / d)
    out = pd.DataFrame({
        "freq_target": a.astype(int), "freq_ref": b.astype(int),
        "per10k_target": rel_a * 1e4, "per10k_ref": rel_b * 1e4,
        "g2": sign * g2, "log_ratio": log_ratio,
    }, index=terms)
    return out[out["freq_target"] >= min_freq].sort_values("g2", ascending=False)


def keyness_by_group(freq: pd.DataFrame, sizes: pd.Series, n: int = 15, min_freq: int = 10,
                     min_g2: float = 15.13) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Keywords of each group against all other groups combined.

    Returns (wide table of the top-n positive keywords per group as 'term (log ratio)',
    dict of full keyness tables per group).
    """
    total = freq.sum(axis=1)
    full, wide = {}, {}
    for col in freq.columns:
        k = keyness(freq[col], total - freq[col], int(sizes[col]), int(sizes.sum() - sizes[col]), min_freq)
        full[col] = k
        top = k[k["g2"] >= min_g2].head(n)
        wide[col] = [f"{t} ({lr:+.1f})" for t, lr in top["log_ratio"].items()] + [""] * (n - len(top))
    return pd.DataFrame(wide, index=range(1, n + 1)), full


def doc_term_matrix(sent_lemmas: pd.DataFrame, mask: pd.Series | None = None) -> pd.DataFrame:
    """Editorial x term counts from a sentence lemma table (``units.sentence_lemmas``).

    Args:
      sent_lemmas: one row per sentence with ``editorial_id`` and a ``lemmas`` list.
      mask: optional boolean Series aligned with ``sent_lemmas``; only these sentences count.

    Returns:
      Counts with editorials as rows and terms (joined phrases included) as columns.
    """
    s = sent_lemmas if mask is None else sent_lemmas[mask.to_numpy()]
    # explode() repeats index labels; reset them so crosstab's alignment works on every pandas 3.x
    long = s[["editorial_id", "lemmas"]].explode("lemmas").dropna(subset=["lemmas"]).reset_index(drop=True)
    return pd.crosstab(long["editorial_id"], long["lemmas"]).rename_axis(index="editorial_id", columns="term")


def window_keyness(dtm: pd.DataFrame, period: pd.Series, min_freq: int = 5) -> pd.DataFrame:
    """Keywords of the 'after' window against the 'before' window, with range in each.

    Unlike ``keyness_by_group`` this keeps both directions: positive ``g2`` and
    ``log_ratio`` = more frequent after the cut-off, negative = more frequent before.
    Corpus sizes are the content tokens in ``dtm``, so rates are per 10,000 content words.

    Args:
      dtm: editorial x term counts (``doc_term_matrix``).
      period: 'before' / 'after' / 'other' per editorial (``io.assign_period``); other rows are ignored.
      min_freq: minimum combined frequency in the two windows.

    Returns:
      One row per term, sorted by signed G2, with ``range`` = number of editorials using the
      term in the window where it is more frequent (Egbert & Biber 2019).
    """
    period = period.reindex(dtm.index)
    after, before = dtm[period.eq("after").to_numpy()], dtm[period.eq("before").to_numpy()]
    a, b = after.sum(), before.sum()
    out = keyness(a, b, int(a.sum()), int(b.sum()), min_freq=0)
    out = out.rename(columns={"freq_target": "freq_after", "freq_ref": "freq_before",
                              "per10k_target": "per10k_after", "per10k_ref": "per10k_before"})
    out["range_after"] = after.gt(0).sum().reindex(out.index)
    out["range_before"] = before.gt(0).sum().reindex(out.index)
    out["window"] = np.where(out["g2"] > 0, "after", "before")
    out["range"] = np.where(out["g2"] > 0, out["range_after"], out["range_before"])
    out = out[out["freq_after"] + out["freq_before"] >= min_freq]
    return out.rename_axis("term").sort_values("g2", ascending=False)


def term_rates(tokens: pd.DataFrame, terms: list[str], by: str = "year", unit: str = "lemma") -> pd.DataFrame:
    """Rate per 10,000 words of selected terms (single tokens), by group."""
    denom = words_per_group(tokens, by)
    sub = tokens[tokens[unit].isin(terms)]
    tab = pd.crosstab(sub[by], sub[unit]).reindex(index=denom.index, columns=terms, fill_value=0)
    return tab.div(denom, axis=0) * 1e4


def dispersion_dp(tokens: pd.DataFrame, terms: list[str], by: str = "year", unit: str = "lemma") -> pd.Series:
    """Gries' DP (deviation of proportions) of each term across groups.

    0 = spread evenly in proportion to group size; close to 1 = concentrated in a
    few groups. Useful for spotting 'bursty' words tied to one period.
    """
    sizes = words_per_group(tokens, by)
    expected = sizes / sizes.sum()
    sub = tokens[tokens[unit].isin(terms)]
    tab = pd.crosstab(sub[unit], sub[by]).reindex(index=terms, columns=sizes.index, fill_value=0)
    observed = tab.div(tab.sum(axis=1).replace(0, np.nan), axis=0)
    return (observed.sub(expected, axis=1).abs().sum(axis=1) / 2).rename("DP")


# --------------------------------------------------------------------------- reading words in context

def keyword_range(tokens: pd.DataFrame, terms: list[str], group_value, by: str = "year",
                  unit: str = "lemma") -> pd.Series:
    """Number of editorials in one group that use each term at least once ('range').

    A keyword used heavily in a single editorial has range 1: it marks one text, not
    the year's agenda (cf. Egbert & Biber 2019 on text-dispersion keyness).
    """
    sub = tokens[(tokens[by] == group_value) & tokens[unit].isin(terms)]
    return sub.groupby(unit, observed=True)["editorial_id"].nunique().reindex(terms, fill_value=0).rename("n_editorials")


def kwic(editorials: pd.DataFrame, pattern: str, year: int | None = None, width: int = 60,
         n: int | None = 10, flags=0) -> pd.DataFrame:
    """Key word in context: concordance lines for a regex ``pattern`` in the tidied texts.

    Use it to check what a number means before interpreting it (Grimmer & Stewart:
    'validate, validate, validate').
    """
    import re
    d = editorials if year is None else editorials[editorials["year"] == year]
    rows = []
    rx = re.compile(pattern, flags)
    for eid, date, title, text in zip(d["editorial_id"], d["edition_date"], d["title"], d["text"]):
        flat = text.replace("\n\n", " ¶ ")
        for m in rx.finditer(flat):
            rows.append({"editorial_id": eid, "date": pd.Timestamp(date).date(), "title": title,
                         "left": flat[max(0, m.start() - width): m.start()],
                         "match": m.group(), "right": flat[m.end(): m.end() + width]})
            if n and len(rows) >= n:
                return pd.DataFrame(rows)
    return pd.DataFrame(rows)
