"""Inference: after-minus-before comparisons, the decision rule, placebo years and alternative breaks.

Ported from the Methodology v2 pipeline (section 7). The editorial is the unit of
inference: every measure arrives as one value per editorial.

Decision rule (fixed before the first run):
* Supported        - interval excludes zero in the predicted direction, one-sided p < 0.05,
                     and the difference is larger than every placebo-year difference;
* Partly supported - the first two only;
* Not supported    - anything else.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import io, stats

N_RESAMPLES = 10_000
ALPHA = 0.05


def compare(values: pd.Series, dates: pd.Series, cutoff: pd.Timestamp = io.WAR_END,
            n: int = io.WINDOW_EDITIONS, sign: int = -1, n_resamples: int = N_RESAMPLES,
            seed: int = 42) -> dict:
    """After-minus-before difference in editorial means, with a bootstrap 95% interval and a
    one-sided permutation p-value in the predicted direction (``sign`` = -1 for a fall, +1 for a rise).

    ``values`` and ``dates`` share an index (one row per editorial); missing values are dropped.
    """
    rng = np.random.default_rng(seed)
    period = io.assign_period(dates, cutoff, n)
    data = pd.DataFrame({"v": values, "p": period}).dropna(subset=["v"])
    before = data.loc[data["p"] == "before", "v"].to_numpy(float)
    after = data.loc[data["p"] == "after", "v"].to_numpy(float)
    diff = after.mean() - before.mean()
    boot = (after[rng.integers(0, len(after), (n_resamples, len(after)))].mean(axis=1)
            - before[rng.integers(0, len(before), (n_resamples, len(before)))].mean(axis=1))
    pooled = np.concatenate([before, after])
    perm = rng.permuted(np.tile(pooled, (n_resamples, 1)), axis=1)
    perm_diff = perm[:, len(before):].mean(axis=1) - perm[:, :len(before)].mean(axis=1)
    return {"n_before": len(before), "n_after": len(after), "before": before.mean(), "after": after.mean(),
            "diff": diff, "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
            "p_one_sided": (np.sum(sign * perm_diff >= sign * diff) + 1) / (n_resamples + 1)}


def placebo(values: pd.Series, dates: pd.Series, sign: int, years=io.PLACEBO_YEARS) -> pd.DataFrame:
    """The same comparison at 18 May of every non-overlapping year."""
    return pd.DataFrame([{"year": y, **compare(values, dates, pd.Timestamp(f"{y}-05-18"), sign=sign)}
                         for y in years])


def alternative_breaks(values: pd.Series, dates: pd.Series, sign: int) -> pd.DataFrame:
    """The same comparison at each cut-off in ``io.BREAKS`` (the main break included)."""
    return pd.DataFrame([{"break": name, "cutoff": cut.date(), **compare(values, dates, cut, sign=sign)}
                         for name, cut in io.BREAKS.items()])


def verdict(main: dict, placebos: pd.DataFrame, sign: int) -> str:
    """Applies the decision rule."""
    ci_ok = main["ci_low"] > 0 if sign > 0 else main["ci_high"] < 0
    p_ok = main["p_one_sided"] < ALPHA
    beats = abs(main["diff"]) > placebos["diff"].abs().max()
    if ci_ok and p_ok and beats:
        return "Supported"
    return "Partly supported" if ci_ok and p_ok else "Not supported"


def run_measure(name: str, values: pd.Series, dates: pd.Series, sign: int) -> tuple[dict, pd.DataFrame]:
    """Main comparison + placebo years + verdict for one measure. Returns (summary row, placebo table)."""
    main = compare(values, dates, sign=sign)
    plac = placebo(values, dates, sign)
    row = {"measure": name, **main, "largest_placebo": plac["diff"].abs().max(),
           "largest_placebo_year": int(plac.loc[plac["diff"].abs().idxmax(), "year"]),
           "verdict": verdict(main, plac, sign)}
    return row, plac


# --------------------------------------------------------------------------- keyness at the break

KEY_G2 = 6.63        # p < 0.01 (1 d.f.): the windows hold only ~3,500 content words a side
KEY_MIN_RANGE = 3    # used in at least 3 editorials of the window where it is more frequent
KEY_MIN_FREQ = 5


def _n_keywords(after: np.ndarray, before: np.ndarray, g2_min: float, min_range: int,
                min_freq: int) -> int:
    """Number of terms that pass the keyword filters for one pair of window matrices."""
    a, b = after.sum(axis=0), before.sum(axis=0)
    c, d = a.sum(), b.sum()
    g2 = stats.log_likelihood(a, b, c, d)
    rng_ = np.where(a / c >= b / d, (after > 0).sum(axis=0), (before > 0).sum(axis=0))
    return int(((g2 >= g2_min) & (a + b >= min_freq) & (rng_ >= min_range)).sum())


def keyness_at_breaks(dtm: pd.DataFrame, dates: pd.Series, thin_to: int | None = None,
                      n_draws: int = 100, g2_min: float = KEY_G2, min_range: int = KEY_MIN_RANGE,
                      min_freq: int = KEY_MIN_FREQ, seed: int = 42) -> pd.DataFrame:
    """How much the vocabulary changes at each cut-off: the main break, alternatives and placebo years.

    The number of keywords grows with window size, and windows differ in how much
    conflict text they hold. Each window's counts are therefore thinned at random
    (binomial thinning, editorial by editorial) to the same number of words,
    ``thin_to``, and the keyword count is averaged over ``n_draws`` draws.

    Args:
      dtm: editorial x term counts.
      dates: edition date per editorial, for *all* editorials (windows are counted in editions).
      thin_to: words per window after thinning; defaults to the smallest window at any cut-off.

    Returns:
      One row per cut-off with window sizes, the raw keyword count and the size-matched count.
    """
    rng = np.random.default_rng(seed)
    cutoffs = {**io.BREAKS, **{f"placebo_{y}": pd.Timestamp(f"{y}-05-18") for y in io.PLACEBO_YEARS}}
    X = dtm.to_numpy()
    windows = {}
    for name, cut in cutoffs.items():
        p = io.assign_period(dates, cut).reindex(dtm.index).to_numpy()
        windows[name] = (cut, X[p == "after"], X[p == "before"])
    thin_to = thin_to or int(min(min(A.sum(), B.sum()) for _, A, B in windows.values()))

    rows = []
    for name, (cut, A, B) in windows.items():
        draws = [_n_keywords(rng.binomial(A, thin_to / A.sum()), rng.binomial(B, thin_to / B.sum()),
                             g2_min, min_range, min_freq) for _ in range(n_draws)]
        rows.append({
            "break": name,
            "kind": "main" if name == "war_end" else "placebo" if name.startswith("placebo") else "alternative",
            "cutoff": cut.date(), "words_before": int(B.sum()), "words_after": int(A.sum()),
            "n_keywords": _n_keywords(A, B, g2_min, min_range, min_freq),
            "n_keywords_matched": float(np.mean(draws)), "thin_to": thin_to,
        })
    return pd.DataFrame(rows)
