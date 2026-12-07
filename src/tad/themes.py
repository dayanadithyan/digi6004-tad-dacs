"""Theme lists from the close reading: justification and delegitimising critics (descriptive).

The first pass of close reading (section 21) suggested two ways the editorials take a
position on the war. Before its end: justifying a military solution (sacrifice and cost,
necessity, a righteous war, historical analogy and whataboutism; cf. Herman & Chomsky
1988 on manufacturing consent, Buzan et al. 1998 on securitisation). After it:
delegitimising international critics (hypocrisy, a witch hunt, interference, suspect
critics). The lists below turn these into countable patterns.

Fixed on 7 December 2026, from the reading and the literature, **before any rate was
computed**. They are not changed after results are seen. Because the lists came from
reading the 26 close-reading editorials, every comparison is also run without them.

Patterns run on sentence text rebuilt from spaCy tokens, where hyphens appear as
" - ", so hyphenated forms are matched with optional spaces.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import io, tests

H = r"\s*-?\s*"   # an optional hyphen, as spaCy text has it ("witch - hunt")

THEMES: dict[str, dict[str, list[str]]] = {
    "justification": {
        "sacrifice and cost": [r"\bsacrific\w*", r"\bcost(?:s|ly)?\b(?!\s+of\s+living)",
                               r"\b(?:heavy|high|terrible|huge) price\b", r"\bprice (?:to pay|paid)\b"],
        "necessity of force": [r"\bno (?:other )?(?:alternative|choice|option)\b",
                               r"\bmilitary (?:solution|option|means)\b",
                               r"\bonly (?:way|option|solution|language)\b",
                               r"\bcrush\w*", r"\beradicat\w*", r"\bwip(?:e|ed|ing) out\b"],
        "righteous war": [r"\bjust (?:war|cause)\b", r"\bhumanitarian (?:operation|mission)s?\b",
                          r"\bliberat\w*", r"\bheroe?s?\b", r"\bheroic\w*", r"\bmotherland\b", r"\bpatriot\w*"],
        "analogy and whataboutism": [r"\bChurchill\b", r"\bHitler\b", r"\bNazis?\b",
                                     r"\b(?:Second World War|World War (?:II|Two|2))\b", r"\bDresden\b",
                                     r"\bHiroshima\b", r"\bIraq\w*", r"\bAfghan\w*", r"\bGuantanamo\b",
                                     r"\bAbu Ghraib\b", r"\bFallujah\b", r"\bGaza\b", r"\bVietnam\b"],
    },
    "delegitimising critics": {
        "hypocrisy": [r"\bhypocri\w*", rf"\bdouble{H}standards?\b", r"\bduplicit\w*", r"\bselectiv\w*",
                      rf"\bholier{H}than{H}thou\b"],
        "witch hunt and persecution": [rf"\bwitch{H}hunt\w*", r"\bvendetta\b", r"\bvilif\w*", r"\bdemoni[sz]\w*",
                                       r"\bconspir\w*", r"\bbull(?:y|ied|ying)\b", r"\bcampaign against\b"],
        "sovereignty and interference": [r"\binterfer\w*", r"\bmeddl\w*", r"\bsovereign\w*",
                                         rf"\bneo{H}coloni\w*", r"\bimperialis\w*", r"\binternal affairs\b",
                                         r"\bdictat(?:e|es|ed|ing)\b"],
        "suspect critics": [r"\bdiaspora\b", r"\bNGOs?\b", rf"\bpro{H}LTTE\b",
                            r"\b(?:LTTE|Tiger) (?:sympathi[sz]ers?|lobby|rump|remnants|front|proxies)\b"],
    },
}

# Predicted direction (after minus before), from the close reading: -1 = falls, +1 = rises.
DIRECTION = {"justification": -1, "delegitimising critics": 1}

# Concordance for coding stance towards accountability: reports, rejects or endorses?
ACCOUNTABILITY = re.compile(r"\bwar crimes?\b|\binternational community\b|\bhuman rights\b|\bUNHRC\b|"
                            r"\bGeneva\b|\bUnited Nations\b|\bUN\b|\b[Tt]he West\b|\bWestern\b")

_GROUPS = {g: re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE)
           for groups in THEMES.values() for g, pats in groups.items()}


def in_scope_sentences(sentences_scoped: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Sentences of conflict-scope paragraph units (the text section 20 uses), across the whole corpus."""
    keep = units.loc[units["in_scope"], "unit_id"]
    return sentences_scoped[sentences_scoped["unit_id"].isin(keep)].copy()


def theme_hits(sents: pd.DataFrame) -> pd.DataFrame:
    """Pattern matches per sentence for every group (one column per group)."""
    return pd.DataFrame({g: sents["text"].str.count(rx) for g, rx in _GROUPS.items()}, index=sents.index)


def theme_rates(sents: pd.DataFrame, per: float = 1_000) -> pd.DataFrame:
    """Per-editorial rate of each group and each theme per ``per`` words of in-scope text.

    Returns:
      One row per editorial with ``n_words``, one column per group and one per theme.
    """
    hits = theme_hits(sents).groupby(sents["editorial_id"].astype(str)).sum()
    words = sents.groupby(sents["editorial_id"].astype(str))["n_words"].sum()
    out = hits.div(words, axis=0) * per
    for theme, groups in THEMES.items():
        out[theme] = out[list(groups)].sum(axis=1)
    return out.assign(n_words=words).rename_axis("editorial_id")


def yearly_theme_rates(sents: pd.DataFrame, per: float = 1_000) -> pd.DataFrame:
    """Pooled rate of each theme per ``per`` in-scope words, by year (for context, not testing)."""
    hits = theme_hits(sents)
    out = pd.DataFrame({t: hits[list(g)].sum(axis=1) for t, g in THEMES.items()})
    out["n_words"] = sents["n_words"]
    by_year = out.groupby(sents["year"]).sum()
    return by_year[list(THEMES)].div(by_year["n_words"], axis=0) * per


def compare_themes(rates: pd.DataFrame, dates: pd.Series, held_out: pd.Index) -> pd.DataFrame:
    """Window comparison of every theme and group, with placebo years and a held-out check.

    For each column: after-minus-before difference in editorial means with a 95% interval
    (``tests.compare``); how many placebo years show a shift as large in the same direction;
    and the same difference without the editorials in ``held_out`` (the close-reading set).
    """
    # Windows are counted in editions, so every editorial must be passed: those without
    # in-scope text enter as missing (dropped by ``tests.compare``), not left out.
    rates = rates.reindex(dates.index)
    held = rates.copy()
    held.loc[held.index.isin(held_out)] = np.nan
    rows = []
    for theme, groups in THEMES.items():
        sign = DIRECTION[theme]
        for col in [theme, *groups]:
            main = tests.compare(rates[col], dates, sign=sign)
            plac = tests.placebo(rates[col], dates, sign=sign)["diff"]
            ho = tests.compare(held[col], dates, sign=sign)
            rows.append({
                "theme": theme, "measure": col, "level": "theme" if col == theme else "group",
                "predicted": "rise" if sign > 0 else "fall",
                "n_before": main["n_before"], "n_after": main["n_after"],
                "before": main["before"], "after": main["after"], "diff": main["diff"],
                "ci_low": main["ci_low"], "ci_high": main["ci_high"],
                "placebos_as_large": int((sign * plac >= sign * main["diff"]).sum()), "n_placebos": len(plac),
                "held_out_n_before": ho["n_before"], "held_out_n_after": ho["n_after"], "held_out_diff": ho["diff"],
                "held_out_ci_low": ho["ci_low"], "held_out_ci_high": ho["ci_high"],
            })
    return pd.DataFrame(rows)


def accountability_concordance(sents: pd.DataFrame, period: pd.Series) -> pd.DataFrame:
    """Every in-scope sentence of the two windows that mentions accountability or its critics.

    One row per sentence, with an empty ``stance`` column to code by hand:
    reports / rejects / endorses / other.
    """
    p = sents["editorial_id"].astype(str).map(period)
    s = sents[p.isin(["before", "after"]) & sents["text"].str.contains(ACCOUNTABILITY)].copy()
    s["period"] = p[s.index]
    s["terms"] = s["text"].map(lambda t: "; ".join(sorted({m.group() for m in ACCOUNTABILITY.finditer(t)})))
    s["stance"] = ""
    cols = ["editorial_id", "period", "sent_id", "terms", "text", "stance"]
    return s.sort_values(["editorial_id", "sent_id"])[cols].reset_index(drop=True)
