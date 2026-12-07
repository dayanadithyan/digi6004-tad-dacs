"""Stance towards international scrutiny, coded once per editorial (Option B).

The sentence-level concordance (``accountability_concordance.csv``, section 22) drifted towards
each editorial's overall stance and clusters heavily (one editorial gives 9 of 33 'before'
sentences). The unit is therefore the editorial: one judgement per editorial that mentions
scrutiny, informed by its concordance sentences and the sentence codes already made.

Codebook (fixed 7 December 2026, before the editorial-level coding):

* ``rejects``: dismisses scrutiny, questions the critics' motives or standing, turns the
  charge back on them (whataboutism) or invokes sovereignty and interference.
* ``reports``: relays scrutiny or pressure without evaluating it.
* ``endorses``: treats the claim or demand as one Sri Lanka should answer or act on.
* ``mixed``: rejects and endorses in roughly equal measure (say which in ``key_quote``).
* ``none``: no sentence is about scrutiny of Sri Lanka (false hits such as 'Western Province').

``target`` names what is being scrutinised or demanded, one or more of ``TARGETS``, joined by '; '.
"""

from __future__ import annotations

import pandas as pd

from . import paths

STANCES = ("rejects", "reports", "endorses", "mixed", "none")
TARGETS = (
    "humanitarian pause",      # calls to pause or halt the offensive, protect trapped civilians
    "past inaction on LTTE",   # the UN / West failed to act against the LTTE earlier
    "war crimes",              # war-crimes charges, investigations, accountability for May 2009
    "Geneva / UNHRC",          # Human Rights Council sessions and resolutions
    "political solution",      # pressure for devolution or a political settlement
    "human rights",            # IDP camps, detention, media freedom and other rights concerns
    "other",
)

SHEET = paths.PROCESSED / "accountability_by_editorial.csv"
CODED_COLUMNS = ["stance", "target", "key_quote"]


def build_sheet(concordance: pd.DataFrame, editorials: pd.DataFrame) -> pd.DataFrame:
    """One row per editorial in the concordance, with its sentences and their codes.

    Args:
      concordance: the coded sentence concordance (``editorial_id``, ``period``, ``sent_id``,
        ``terms``, ``text``, ``stance``).
      editorials: cleaned editorials (``editorial_id``, ``edition_date``, ``title``).

    Returns:
      The coding sheet, in date order, with empty ``CODED_COLUMNS``.
    """
    c = concordance.sort_values(["editorial_id", "sent_id"]).copy()
    c["stance"] = c["stance"].fillna("uncoded").str.strip().replace({"re": "rejects?"})
    c["line"] = "[" + c["stance"] + "] " + c["text"].str.replace(r"\s+", " ", regex=True).str.strip()

    by_ed = c.groupby("editorial_id").agg(
        period=("period", "first"),
        n_sentences=("text", "size"),
        sentence_codes=("stance", lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items())),
        western_province_only=("text", lambda s: s.str.contains("Western Province").all()),
        sentences=("line", " || ".join),
    )
    meta = editorials.set_index("editorial_id")[["edition_date", "title"]]
    sheet = by_ed.join(meta).reset_index().sort_values("edition_date")
    for col in CODED_COLUMNS:
        sheet[col] = ""
    sheet.loc[sheet["western_province_only"], "stance"] = "none"  # false hits, no judgement needed
    first = ["editorial_id", "period", "edition_date", "title", "n_sentences", "sentence_codes"]
    return sheet[first + CODED_COLUMNS + ["sentences"]]


def write_sheet(sheet: pd.DataFrame) -> bool:
    """Writes the sheet once; an existing file (with coding in it) is never overwritten."""
    if SHEET.exists():
        return False
    sheet.to_csv(SHEET, index=False)
    return True


def tabulate(sheet: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Editorial counts by stance and by target, before vs after the break.

    Returns (stance table, target table). Raises if any row is uncoded or off the codebook.
    """
    s = sheet.copy()
    s["stance"] = s["stance"].fillna("").str.strip().str.lower()
    bad = s.loc[~s["stance"].isin(STANCES), "editorial_id"].tolist()
    if bad:
        raise ValueError(f"Uncoded or unknown stance for: {bad}")

    order = ["before", "after"]
    stance = (pd.crosstab(s["stance"], s["period"]).reindex(index=list(STANCES), columns=order, fill_value=0))
    stance.loc["editorials about scrutiny"] = stance.drop(index="none").sum()

    t = s[s["stance"] != "none"].assign(target=lambda d: d["target"].fillna("").str.split(r"\s*;\s*"))
    t = t.explode("target").query("target != ''")
    target = pd.crosstab(t["target"], t["period"]).reindex(columns=order, fill_value=0)
    target = target.reindex([x for x in TARGETS if x in target.index])
    return stance, target
