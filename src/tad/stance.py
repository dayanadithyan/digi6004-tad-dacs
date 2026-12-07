"""What a bag-of-words scale cannot see: negation and stance words (descriptive only).

Measure B (LSS) scores content lemmas, so spaCy stopwords never reach it. That list
includes negators (*not*, *no*, *never*), modal verbs (*must*, *should*) and pronouns
(*we*, *they*). This module measures what is lost, on the conflict-scope units of the
two test windows:

* how often a seed candidate is negated, and whether negation differs by window;
* the rate of a few stance-word groups per editorial, so the windows can be compared.

Nothing here is a test of the hypothesis: no direction was declared in advance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NEGATORS = frozenset({"not", "n't", "no", "never", "nor", "neither", "without", "nothing",
                      "none", "nobody", "cannot"})
NEGATION_WINDOW = 3   # a word counts as negated if a negator is among the 3 tokens before it

# Lower-cased word forms. All are on spaCy's stopword list, so LSS never sees them.
STANCE_GROUPS = {
    "we / our / us": ("we", "our", "ours", "us", "ourselves"),
    "they / their / them": ("they", "their", "theirs", "them", "themselves"),
    "must": ("must",),
    "should": ("should",),
    "negators": tuple(sorted(NEGATORS - {"n't"})) + ("n't",),
    "but / however": ("but", "however"),
}


def scoped_tokens(tokens: pd.DataFrame, units: pd.DataFrame,
                  periods: tuple[str, ...] = ("before", "after")) -> pd.DataFrame:
    """Tokens of in-scope units in the given windows, in text order, with ``unit_id`` and ``period``.

    Args:
      tokens: the spaCy token table.
      units: unit table with ``para_ids``, ``in_scope`` and ``period``.
      periods: windows to keep.

    Returns:
      The matching token rows, sorted by editorial, sentence and token.
    """
    u = units[units["in_scope"] & units["period"].isin(periods)]
    para_map = (u[["unit_id", "editorial_id", "period", "para_ids"]].explode("para_ids")
                .rename(columns={"para_ids": "para_id"}).astype({"para_id": int, "editorial_id": str}))
    t = tokens.astype({"editorial_id": str}).merge(para_map, on=["editorial_id", "para_id"])
    return t.sort_values(["editorial_id", "sent_id", "tok_id"], ignore_index=True)


def flag_negated(t: pd.DataFrame, window: int = NEGATION_WINDOW) -> pd.Series:
    """True where a negator occurs among the ``window`` tokens before, in the same sentence."""
    neg = t["lower"].isin(NEGATORS)
    sent = t["editorial_id"] + "|" + t["sent_id"].astype(str)
    out = pd.Series(False, index=t.index)
    for k in range(1, window + 1):
        out |= neg.shift(k, fill_value=False) & sent.shift(k).eq(sent)
    return out.rename("negated")


def negation_check(t: pd.DataFrame, terms: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Negation of content words overall and of the given lemmas, by window.

    Args:
      t: output of ``scoped_tokens``.
      terms: lemmas to check (the seed candidates).

    Returns:
      (share of content words negated per window, per-term counts and negated uses by window).
    """
    t = t.assign(negated=flag_negated(t))
    content = t[t["is_alpha"] & ~t["is_stop"] & t["lemma"].str.len().ge(2)]
    overall = content.groupby("period")["negated"].agg(words="size", negated="sum", share="mean")
    per_term = (content[content["lemma"].isin(terms)]
                .pivot_table(index="lemma", columns="period", values="negated", aggfunc=["size", "sum"], fill_value=0))
    per_term.columns = [f"{'uses' if a == 'size' else 'negated'}_{p}" for a, p in per_term.columns]
    return overall.loc[["before", "after"]], per_term


def stance_rates(t: pd.DataFrame, groups: dict[str, tuple[str, ...]] = STANCE_GROUPS,
                 per: float = 1_000) -> pd.DataFrame:
    """Per-editorial rate of each stance group per ``per`` words of in-scope text.

    Returns:
      One row per editorial: ``period``, ``n_words`` and one column per group.
    """
    t = t[t["is_alpha"] | t["lower"].eq("n't")]
    words = t.groupby("editorial_id").agg(period=("period", "first"), n_words=("lower", "size"))
    for name, forms in groups.items():
        hits = t["lower"].isin(forms).groupby(t["editorial_id"]).sum()
        words[name] = hits.reindex(words.index, fill_value=0) / words["n_words"] * per
    return words
