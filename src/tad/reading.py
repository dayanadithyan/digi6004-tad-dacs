"""Close-reading set (completion guide, task 6): which editorials to read, and a sheet to read them with.

The set is fixed by rule, not by hand:

* every editorial from 1 January to 17 May 2009 (the war's last months);
* the 24 May 2009 editorial, the first after the war's end;
* the ``n_post`` post-war editorials (after window) with the highest Measure A1,
  i.e. those that say most about the conflict, where any change in framing should be visible.

The sheet's columns are Entman's (1993) four functions plus voice and silence (guide section 6.3),
and the two themes from the first reading pass (section 22): justification and delegitimising critics.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import io, paths

WAR_END_EDITORIAL = "090524-1"
MUST_INCLUDE = ("Souring a great victory", "Great hopes of freedom dashed")
READING_COLUMNS = ["problem_definition", "cause", "moral_evaluation", "remedy", "voice", "silence",
                   "justification", "delegitimising_critics", "key_quotations", "notes"]


def reading_set(measures: pd.DataFrame, editorials: pd.DataFrame, n_post: int = 5) -> pd.DataFrame:
    """Selects the close-reading editorials.

    Args:
      measures: per-editorial A1 and A2, indexed by ``editorial_id``, with ``edition_date`` and ``period``.
      editorials: cleaned editorials (for title, length and URL).
      n_post: number of post-war editorials to take by A1.

    Returns:
      One row per editorial in reading order, with ``group`` and the reason for selection.
    """
    m = measures.join(editorials.set_index("editorial_id")[["word_count", "source_url"]])
    m["A1_rank_in_window"] = m.groupby("period")["A1"].rank(ascending=False, method="min")

    pre = m[(m["edition_date"] >= "2009-01-01") & (m["edition_date"] < io.WAR_END)].assign(
        group="1. Before the war's end (Jan–May 2009)", reason="every editorial in the war's last months")
    end = m.loc[[WAR_END_EDITORIAL]].assign(group="2. The war's end", reason="first editorial after 18 May 2009")
    post = (m[(m["period"] == "after") & (m.index != WAR_END_EDITORIAL)].nlargest(n_post, "A1")
            .assign(group="3. After the war: highest salience", reason=f"top {n_post} by A1 in the after window"))

    out = pd.concat([pre, end, post]).sort_values(["group", "edition_date"])
    missing = [t for t in MUST_INCLUDE if not out["title"].str.contains(t, case=False, regex=False).any()]
    if missing:
        raise ValueError(f"Required editorials not in the set: {missing}")
    cols = ["group", "edition_date", "title", "word_count", "A1", "A2", "A1_rank_in_window", "reason", "source_url"]
    return out[cols].rename_axis("editorial_id")


def write_reading_pack(selection: pd.DataFrame, editorials: pd.DataFrame,
                       out_dir: Path = paths.PROCESSED) -> tuple[Path, Path]:
    """Writes the reading sheet (CSV, empty coding columns) and a pack of full texts (Markdown).

    Both go to ``data/processed`` because they contain archive text, which is not to be shared.
    An existing sheet is never overwritten, so notes already made are safe.

    Returns:
      (sheet path, pack path).
    """
    sheet_path, pack_path = out_dir / "close_reading_sheet.csv", out_dir / "close_reading_pack.md"
    if not sheet_path.exists():
        sheet = selection[["group", "edition_date", "title"]].copy()
        sheet[READING_COLUMNS] = ""
        sheet.to_csv(sheet_path)

    texts = editorials.set_index("editorial_id")["text"]
    lines = ["# Close-reading pack", "",
             "Read with section 6.3 of the guide: problem definition, cause, moral evaluation, remedy, "
             "voice, silence; then justification and delegitimising critics (section 22). "
             "Record notes in `close_reading_sheet.csv`.", ""]
    for group, g in selection.groupby("group", sort=True):
        lines += [f"## {group}", ""]
        for eid, r in g.iterrows():
            lines += [f"### {r['edition_date']:%d %B %Y} · {r['title']}",
                      f"`{eid}` · {r['word_count']} words · A1 {r['A1']:.2f} · A2 {r['A2']:.2f} · {r['source_url']}",
                      "", texts[eid], ""]
    pack_path.write_text("\n".join(lines), encoding="utf-8")
    return sheet_path, pack_path
