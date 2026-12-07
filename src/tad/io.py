"""Step 1a: read, check, de-duplicate and tidy the editorials.

The raw text is kept unchanged in ``text_raw``; every later step works from ``text``,
the tidied version.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths

# Columns kept for analysis. Scraper provenance (URLs, extractor, layout, ...) is kept
# too, but these are the ones later steps rely on.
CORE_COLUMNS = [
    "editorial_id", "edition_code", "edition_date", "year", "piece_no",
    "pieces_in_edition", "title", "text", "word_count", "paragraph_count",
    "qc_flags", "qc_severity", "source_url", "text_sha1",
]

# The war ended on 18 May 2009. The split falls between the 17 May and 24 May editions.
WAR_END = pd.Timestamp("2009-05-18")
WINDOW_EDITIONS = 52   # editions either side of a cut-off; one year, as in Methodology v2

# Alternative cut-offs, each the first day of the new period. A shift at WAR_END counts
# as evidence only if it is larger than the shifts found at these dates.
# Dates other than the ceasefire and the election are approximate: verify before citing.
BREAKS = {
    "war_end": WAR_END,
    "ceasefire": pd.Timestamp("2002-02-22"),        # Ceasefire Agreement signed
    "fonseka_resigns": pd.Timestamp("2009-11-12"),   # Army chief resigns, then stands for president
    "presidential_election": pd.Timestamp("2010-01-26"),
    "eighteenth_amendment": pd.Timestamp("2010-09-08"),
    "war_end_minus_2w": WAR_END - pd.Timedelta(weeks=2),
    "war_end_plus_2w": WAR_END + pd.Timedelta(weeks=2),
}
# 18 May of other years; 2008 and 2010 are left out because their windows overlap the test window.
PLACEBO_YEARS = tuple(y for y in range(1997, 2015) if y not in (2008, 2009, 2010))


# --------------------------------------------------------------------------- reading

def load_editorials(path: str | Path = paths.EDITORIALS_JSON) -> pd.DataFrame:
    """Read editorials.json into a DataFrame sorted by date and piece number."""
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    df = pd.DataFrame.from_records(records)
    df["edition_date"] = pd.to_datetime(df["edition_date"], format="%Y-%m-%d", errors="coerce")
    df["qc_flags"] = df["qc_flags"].apply(lambda x: list(x) if isinstance(x, list) else [])
    df = df.sort_values(["edition_date", "piece_no"]).reset_index(drop=True)
    return df


def validate_editorials(df: pd.DataFrame) -> pd.DataFrame:
    """Run integrity checks. Returns one row per check with the number of failing records.

    A check with ``n_failing > 0`` is not necessarily fatal; read ``examples``.
    """
    checks = {
        "editorial_id unique": df["editorial_id"].duplicated(keep=False),
        "edition_date parses": df["edition_date"].isna(),
        "edition_date is a Sunday": df["edition_date"].dt.dayofweek.ne(6),
        "year matches edition_date": df["year"].ne(df["edition_date"].dt.year),
        "edition_code matches date (YYMMDD)": df["edition_code"].ne(df["edition_date"].dt.strftime("%y%m%d")),
        "piece_no <= pieces_in_edition": df["piece_no"].gt(df["pieces_in_edition"]),
        "text not empty": df["text"].fillna("").str.strip().eq(""),
        "title present": df["title"].isna() | df["title"].fillna("").str.strip().eq(""),
        "text unique (sha1)": df["text_sha1"].duplicated(keep=False),
        "qc_severity != error": df["qc_severity"].eq("error"),
    }
    rows = []
    for name, failing in checks.items():
        ids = df.loc[failing, "editorial_id"].tolist()
        rows.append({"check": name, "n_failing": len(ids), "examples": ", ".join(ids[:6])})
    return pd.DataFrame(rows)


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop records whose text is identical to an earlier record (by text_sha1).

    The earlier copy is kept. In this corpus that removes 120212-1, which repeats
    the 29 Jan 2012 editorial (the known duplicate named in the methodology).
    Returns (deduplicated df, log of dropped records).
    """
    dup = df["text_sha1"].duplicated(keep="first")
    first_id = df.groupby("text_sha1")["editorial_id"].transform("first")
    log = df.loc[dup, ["editorial_id", "edition_date", "title"]].assign(
        duplicate_of=first_id[dup].values, reason="identical text (text_sha1)"
    )
    return df.loc[~dup].reset_index(drop=True), log.reset_index(drop=True)


# --------------------------------------------------------------------------- tidying

_QUOTE_MAP = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    " ": " ", " ": " ", "​": "",
})


def _repair_replacement_chars(text: str) -> str:
    """Repair U+FFFD (and its mojibake form 'ï¿½') from position.

    In this corpus the lost character is almost always an apostrophe, a dash or a
    quote mark, and its neighbours tell which:
      letter�letter -> apostrophe   (country�s -> country's)
      space�space   -> dash         (argue � and -> argue - and)
      otherwise     -> double quote (�pack the bench�)
    """
    text = text.replace("ï¿½", "�")
    text = re.sub(r"(?<=\w)�(?=\w)", "'", text)
    text = re.sub(r"(?<=\s)�(?=\s)", "-", text)
    return text.replace("�", '"')


def tidy_text(text: str) -> str:
    """Normalise one editorial while keeping paragraph breaks (blank lines).

    Fixes broken characters, straightens quotes, standardises dashes and ellipses
    and collapses stray whitespace. Accented words (façade, détente) are kept.
    """
    text = _repair_replacement_chars(text)
    text = unicodedata.normalize("NFKC", text)  # also turns '…' into '...'
    text = text.translate(_QUOTE_MAP)
    text = re.sub(r"\s*[—–‒―]\s*", " - ", text)  # em/en dashes as spaced hyphen
    paras = [re.sub(r"[ \t\r\f\v]+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    paras = [re.sub(r"\s*\n\s*", " ", p) for p in paras if p]
    return "\n\n".join(paras)


def window_dates(dates: pd.Series, cutoff: pd.Timestamp,
                 n: int = WINDOW_EDITIONS) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Returns the first and last edition date of the n editions either side of a cut-off.

    Windows are counted in editions, not calendar days, so each side holds the same
    number of Sundays whatever gaps the archive has.
    """
    unique = np.sort(dates.dropna().unique())
    before, after = unique[unique < cutoff][-n:], unique[unique >= cutoff][:n]
    return {"before": (pd.Timestamp(before[0]), pd.Timestamp(before[-1])),
            "after": (pd.Timestamp(after[0]), pd.Timestamp(after[-1]))}


def assign_period(dates: pd.Series, cutoff: pd.Timestamp = WAR_END,
                  n: int = WINDOW_EDITIONS) -> pd.Series:
    """Labels each date 'before', 'after' or 'other' for the n-edition windows around a cut-off.

    With the defaults: 'before' = the 52 editions up to 17 May 2009,
    'after' = the 52 editions from 24 May 2009.
    """
    out = pd.Series("other", index=dates.index, dtype="string")
    for name, (start, end) in window_dates(dates, cutoff, n).items():
        out[dates.between(start, end)] = name
    return out


def break_table(dates: pd.Series, n: int = WINDOW_EDITIONS) -> pd.DataFrame:
    """One row per cut-off (main break, alternative breaks and placebo years) with its windows.

    Every later test is run at each of these cut-offs with the same code.
    """
    cutoffs = {**BREAKS, **{f"placebo_{y}": pd.Timestamp(f"{y}-05-18") for y in PLACEBO_YEARS}}
    rows = []
    for name, cutoff in cutoffs.items():
        w = window_dates(dates, cutoff, n)
        labels = assign_period(dates, cutoff, n)
        rows.append({
            "break": name,
            "kind": "main" if name == "war_end" else "placebo" if name.startswith("placebo") else "alternative",
            "cutoff": cutoff.date(),
            "before_start": w["before"][0].date(), "after_end": w["after"][1].date(),
            "n_before": int(labels.eq("before").sum()), "n_after": int(labels.eq("after").sum()),
        })
    return pd.DataFrame(rows)


def prepare_editorials(path: str | Path = paths.EDITORIALS_JSON) -> tuple[pd.DataFrame, dict]:
    """Load -> validate -> de-duplicate -> tidy, in one call.

    Returns (editorials, report) where report holds the validation table, the
    dropped-duplicate log and the list of untitled records.
    """
    raw = load_editorials(path)
    validation = validate_editorials(raw)
    df, dropped = drop_duplicates(raw)
    df = df.rename(columns={"text": "text_raw"})
    df["text"] = df["text_raw"].map(tidy_text)
    df["n_paragraphs"] = df["text"].str.count("\n\n") + 1
    df["period"] = assign_period(df["edition_date"])
    df["month"] = df["edition_date"].dt.to_period("M")
    untitled = df.loc[df["title"].isna(), ["editorial_id", "edition_date"]].reset_index(drop=True)
    report = {"validation": validation, "dropped": dropped, "untitled": untitled, "n_raw": len(raw)}
    return df, report
