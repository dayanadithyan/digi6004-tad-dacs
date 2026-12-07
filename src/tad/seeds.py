"""Measure B seed words: candidates, screening rules, and a frozen final list.

Two problems in the first run are fixed here:

* **Topic words are not seeds.** *security*, *military* and *defence* name what a
  paragraph is about, not a view of it; *devolution* is also a Measure A core term,
  so it decides which paragraphs are scored. A seed that also defines scope pulls
  every in-scope paragraph towards its pole.
* **Seeds are fixed before Measure B is re-run.** ``freeze_seeds`` writes the list
  once with the date and refuses to overwrite it with a different list unless told to.

Screening rules (unchanged from Methodology v2): a seed must occur at least
``MIN_TERM_FREQ`` times, appear in at least ``MIN_EDITORIALS`` editorials, and its
rate may differ by at most ``MAX_ABS_LOG2_RATIO`` (a factor of two) between the
before and after windows, so it cannot simply track the date.
"""

from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths

MIN_TERM_FREQ = 10
MIN_EDITORIALS = 20
MAX_ABS_LOG2_RATIO = 1.0
MIN_SEEDS_PER_POLE = 4      # fewer than this and the pole is too thin to anchor a scale

# Candidates as lemmas (joined phrases use underscores). The first eight of each pole
# come from Methodology v2 minus the topic words; the rest are additions for this run.
CANDIDATES = {
    "security": ["terrorism", "terrorist", "threat", "eliminate", "ruthless",
                 "enemy", "sovereignty", "sacrifice"],
    "reconciliation": ["reconciliation", "grievance", "accountability", "human_right", "minority",
                       "rehabilitation", "heal", "coexistence", "power_sharing", "equality"],
}

# Removed from the Methodology v2 lists, with the reason (reported in the notebook).
REMOVED = {
    "security": "names the topic, not a view of it",
    "military": "names the topic; also a Measure A context term",
    "defence": "names the topic, not a view of it",
    "devolution": "Measure A core term: it decides which paragraphs are scored",
}


def screen_seeds(units: pd.DataFrame, lemmas: pd.Series, period: pd.Series,
                 candidates: dict[str, list[str]] = CANDIDATES) -> pd.DataFrame:
    """Applies the screening rules to every candidate.

    Args:
      units: unit table with ``unit_id`` and ``editorial_id``.
      lemmas: lemma list per unit, indexed by ``unit_id``.
      period: 'before' / 'after' / 'other' per editorial, indexed by ``editorial_id``.

    Returns one row per candidate with its counts, the rule results and ``kept``.
    """
    eid = units.set_index("unit_id")["editorial_id"]
    total = Counter(t for ts in lemmas for t in ts)
    per_ed = {e: set() for e in eid.unique()}
    for u, ts in lemmas.items():
        per_ed[eid[u]].update(ts)
    by_period = {p: Counter() for p in ("before", "after")}
    for u, ts in lemmas.items():
        p = period.get(eid[u])
        if p in by_period:
            by_period[p].update(ts)
    size = {p: sum(c.values()) for p, c in by_period.items()}

    rows = []
    for pole, words in candidates.items():
        for w in words:
            rate = {p: (by_period[p][w] + 0.5) / size[p] * 1e4 for p in by_period}
            rows.append({
                "pole": pole, "seed": w, "freq": total[w],
                "editorials": sum(w in s for s in per_ed.values()),
                "per10k_before": rate["before"], "per10k_after": rate["after"],
                "log2_ratio": np.log2(rate["after"] / rate["before"]),
            })
    out = pd.DataFrame(rows)
    out["ok_freq"] = out["freq"].ge(MIN_TERM_FREQ)
    out["ok_spread"] = out["editorials"].ge(MIN_EDITORIALS)
    out["ok_balance"] = out["log2_ratio"].abs().le(MAX_ABS_LOG2_RATIO)
    out["kept"] = out[["ok_freq", "ok_spread", "ok_balance"]].all(axis=1)
    return out


def freeze_seeds(report: pd.DataFrame, path: Path = paths.PROCESSED / "seeds_frozen.csv",
                 force: bool = False) -> pd.DataFrame:
    """Writes the kept seeds once, with today's date.

    If a frozen list already exists and differs, raises instead of overwriting, since
    changing seeds after seeing results is the forking-paths problem the freeze guards
    against. Pass ``force=True`` only with a recorded reason.
    """
    kept = report.loc[report["kept"], ["pole", "seed", "freq", "editorials", "log2_ratio"]].reset_index(drop=True)
    thin = kept.groupby("pole").size().reindex(report["pole"].unique(), fill_value=0)
    if (thin < MIN_SEEDS_PER_POLE).any():
        print(f"Warning: pole(s) below {MIN_SEEDS_PER_POLE} seeds: {thin[thin < MIN_SEEDS_PER_POLE].to_dict()}")
    if path.exists() and not force:
        old = pd.read_csv(path)
        if set(zip(old["pole"], old["seed"])) != set(zip(kept["pole"], kept["seed"])):
            raise RuntimeError(f"{path.name} already holds a different seed list (frozen {old['frozen_on'][0]}).")
        print(f"Seeds already frozen on {old['frozen_on'][0]}; list unchanged.")
        return old
    kept["frozen_on"] = date.today().isoformat()
    kept.to_csv(path, index=False)
    print(f"Froze {len(kept)} seeds to {path.name}")
    return kept
