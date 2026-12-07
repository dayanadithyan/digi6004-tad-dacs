"""Step 1.5: paragraph units, conflict scope and phrase joining.

Methodology v2 scores framing (Measure B) on conflict text. The first run pooled
conflict *sentences* per editorial and dropped editorials with fewer than three,
which left 25 editorials on each side of the break. This module builds the units
for the second run:

* a **unit** is a paragraph; paragraphs under ``MIN_UNIT_WORDS`` are merged with a
  neighbour, and sub-headings inside bundled editorials are set aside;
* a unit is **in scope** if it holds at least one conflict sentence (the Measure A
  dictionary and context rule, unchanged from Methodology v2);
* multi-word names and terms are **joined** into one token before counting, so the
  LLRC's name no longer counts as the word *reconciliation*.
"""

from __future__ import annotations

import re

import pandas as pd

from . import stats

MIN_UNIT_WORDS = 25        # shorter paragraphs are merged with a neighbour
MAX_HEADING_WORDS = 10     # a sub-heading: short, not the first paragraph, no closing punctuation
_CLOSING = re.compile(r"""[.?!:"')]$""")

# --------------------------------------------------------------------------- Measure A dictionary
# Copied unchanged from Methodology v2. Patterns run on sentence text rebuilt from spaCy
# tokens, so hyphens appear as " - " (cease - fire) and are matched either way.
CORE_TERMS = [
    r"\bLTTE\b", r"\bTigers?\b", r"\bPrabhakaran\b", r"\bEelam\b", r"\b[WV]anni\b", r"\bKilinochchi\b",
    r"\bMullaitivu\b", r"\bcease(?:\s*-\s*)?fires?\b", r"\bseparatis[mt]s?\b", r"\bsecurity forces\b",
    r"\bhumanitarian operations?\b", r"\binternally displaced\b", r"\bIDPs?\b", r"\bwelfare villages?\b",
    r"\bMenik Farm\b", r"\bTamil diaspora\b", r"\bwar crimes?\b", r"\bdevolution\b",
    r"\b(?:13th|thirteenth) amendment\b",
]
CONTEXT_TERMS = [
    r"\bwar\b", r"\btroops?\b", r"\barmy\b", r"\bmilitary\b", r"\boffensive\b", r"\bbattles?\b",
    r"\bcivilians?\b", r"\bTamils?\b", r"\bnorth(?:ern)?\b", r"\bdisplaced\b", r"\brefugees?\b",
    r"\bresettle(?:ment|d)?\b", r"\breconciliation\b", r"\bterroris(?:m|ts?)\b",
]
EXCLUSIONS = [
    r"\bWestern Province\b", r"\bNorth\s*-?\s*Central Province\b", r"\bNorth Korea\b", r"\bcold war\b",
    r"\bprice war\b", r"\bwar on drugs\b", r"\bTamil Nadu\b",
]


def _compile_any(patterns: list[str]) -> re.Pattern:
    """Compiles a list of regular expressions into one case-insensitive alternation."""
    return re.compile("|".join(f"(?:{p})" for p in patterns), flags=re.IGNORECASE)


CORE_RE, CONTEXT_RE, EXCLUDE_RE = map(_compile_any, (CORE_TERMS, CONTEXT_TERMS, EXCLUSIONS))

# --------------------------------------------------------------------------- phrases
# Lower-cased token sequences joined into one token. The LLRC is joined first so that
# its name stops counting as 'reconciliation' (42% of post-war uses; see section 10).
PHRASES: dict[str, list[tuple[str, ...]]] = {
    "llrc": [("lessons", "learnt", "and", "reconciliation", "commission"),
             ("lessons", "learned", "and", "reconciliation", "commission"), ("llrc",)],
    "truth_commission": [("truth", "and", "reconciliation", "commission")],
    "pta": [("prevention", "of", "terrorism", "act"), ("pta",)],
    "rule_of_law": [("rule", "of", "law")],
    "human_right": [("human", "rights"), ("human", "right")],
    "war_crime": [("war", "crimes"), ("war", "crime")],
    "security_force": [("security", "forces")],
    "executive_presidency": [("executive", "presidency")],
    "emergency_regulation": [("emergency", "regulations")],
    "tamil_diaspora": [("tamil", "diaspora")],
    "thirteenth_amendment": [("13th", "amendment"), ("thirteenth", "amendment")],
    "power_sharing": [("power", "-", "sharing"), ("power", "sharing")],
    "ceasefire": [("cease", "-", "fire"), ("cease", "-", "fires"), ("cease", "fire")],
    # Common names, so topics read 'tamil_nadu' rather than 'tamil' + 'nadu'
    "tamil_nadu": [("tamil", "nadu")],
    "prime_minister": [("prime", "minister"), ("prime", "ministers")],
    "new_delhi": [("new", "delhi")],
    "provincial_council": [("provincial", "council"), ("provincial", "councils")],
    "supreme_court": [("supreme", "court")],
    "peace_process": [("peace", "process")],
    "international_community": [("international", "community")],
    "united_nations": [("united", "nations")],
    "foreign_minister": [("foreign", "minister")],
}


def _phrase_index(phrases: dict[str, list[tuple[str, ...]]]) -> dict[str, list[tuple[tuple[str, ...], str]]]:
    """Maps a first word to its candidate phrases, longest first."""
    index: dict[str, list[tuple[tuple[str, ...], str]]] = {}
    for label, variants in phrases.items():
        for seq in variants:
            index.setdefault(seq[0], []).append((seq, label))
    for cands in index.values():
        cands.sort(key=lambda c: -len(c[0]))
    return index


# --------------------------------------------------------------------------- units

def paragraph_units(editorials: pd.DataFrame, tokens: pd.DataFrame,
                    min_words: int = MIN_UNIT_WORDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds scoring units from paragraphs.

    Rules, applied within each editorial in reading order:
      1. A sub-heading (not the first paragraph, at most ``MAX_HEADING_WORDS`` words,
         no closing punctuation) is set aside. It is a label, not argument, and it
         belongs to the item that follows it, so it is never merged backwards.
      2. A paragraph under ``min_words`` words joins the unit before it in the same
         item; if there is none (start of the editorial or of a sub-headed item),
         it joins the next paragraph.

    Returns (units, paragraph log). ``units`` has one row per unit; the log has one
    row per paragraph with its role and the unit it went to.
    """
    words = (tokens[tokens["is_alpha"]].groupby(["editorial_id", "para_id"], observed=True)
             .size().rename("n_words"))
    unit_rows, log_rows = [], []
    for eid, text in zip(editorials["editorial_id"], editorials["text"]):
        paras = text.split("\n\n")
        units: list[dict] = []
        carry: list[int] = []          # short paragraphs waiting for the next unit
        new_item = True                # True at the start of the editorial or after a sub-heading
        for pid, para in enumerate(paras):
            n = int(words.get((eid, pid), 0))
            if pid > 0 and len(para.split()) <= MAX_HEADING_WORDS and not _CLOSING.search(para):
                log_rows.append((eid, pid, n, "subheading", None))
                if carry and units:                    # flush an orphan short paragraph backwards
                    units[-1]["para_ids"] += carry
                    carry = []
                new_item = True
                continue
            if n < min_words and units and not new_item:
                units[-1]["para_ids"].append(pid)
                log_rows.append((eid, pid, n, "merged_back", len(units) - 1))
                continue
            if n < min_words:
                carry.append(pid)
                log_rows.append((eid, pid, n, "merged_forward", None))
                continue
            units.append({"para_ids": carry + [pid], "after_subheading": new_item and pid > 0})
            log_rows.append((eid, pid, n, "unit", len(units) - 1))
            carry, new_item = [], False
        if carry:                                       # trailing short paragraphs
            if units:
                units[-1]["para_ids"] += carry
            else:
                units.append({"para_ids": carry, "after_subheading": False})
        for k, u in enumerate(units):
            pids = sorted(u["para_ids"])
            unit_rows.append({
                "unit_id": f"{eid}-u{k:02d}", "editorial_id": eid, "para_ids": pids,
                "n_paragraphs": len(pids), "n_words": int(sum(words.get((eid, p), 0) for p in pids)),
                "after_subheading": u["after_subheading"],
                "text": "\n\n".join(paras[p] for p in pids),
            })
    units = pd.DataFrame(unit_rows)
    log = pd.DataFrame(log_rows, columns=["editorial_id", "para_id", "n_words", "role", "unit_k"])
    # resolve forward merges to the unit that finally received them
    pmap = units.explode("para_ids").set_index(["editorial_id", "para_ids"])["unit_id"]
    log["unit_id"] = [pmap.get((e, p)) for e, p in zip(log["editorial_id"], log["para_id"])]
    return units, log.drop(columns="unit_k")


def flag_conflict(sentences: pd.DataFrame, use_context: bool = True) -> pd.Series:
    """Flags sentences with a core term, or a context term within one sentence of a core term.

    Same rule as Methodology v2. ``sentences`` must be in reading order within each editorial.
    """
    clean = sentences["text"].str.replace(EXCLUDE_RE, " ", regex=True)
    core = clean.str.contains(CORE_RE)
    if not use_context:
        return core
    context = clean.str.contains(CONTEXT_RE)
    grp = core.groupby(sentences["editorial_id"], observed=True)
    near_core = core | grp.shift(1, fill_value=False) | grp.shift(-1, fill_value=False)
    return core | (context & near_core)


def add_scope(units: pd.DataFrame, sentences: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adds conflict-sentence counts per unit and the ``in_scope`` flag (at least one).

    Returns (units with scope columns, sentences with ``conflict`` and ``unit_id``).
    Sentences inside sub-headings have no unit.
    """
    s = sentences.sort_values(["editorial_id", "sent_id"]).copy()
    s["conflict"] = flag_conflict(s)
    pmap = units.explode("para_ids").set_index(["editorial_id", "para_ids"])["unit_id"]
    s["unit_id"] = [pmap.get((e, p)) for e, p in zip(s["editorial_id"].astype(str), s["para_id"])]
    agg = s.groupby("unit_id").agg(n_sentences=("conflict", "size"), n_conflict=("conflict", "sum"))
    out = units.join(agg, on="unit_id")
    out[["n_sentences", "n_conflict"]] = out[["n_sentences", "n_conflict"]].fillna(0).astype(int)
    out["in_scope"] = out["n_conflict"].ge(1)
    return out, s


TOPIC_POS = frozenset({"NOUN", "PROPN", "ADJ"})   # word classes used for the topic model


def sentence_lemmas(tokens: pd.DataFrame, phrases: dict[str, list[tuple[str, ...]]] = PHRASES,
                    pos: frozenset[str] | None = None, min_len: int = 2) -> pd.DataFrame:
    """Content lemmas per sentence, with phrases joined into single tokens.

    One pass over the token table, so every later step (topic model, seed screening,
    LSS) sees the same tokens. Phrases are matched on lower-cased forms within a
    sentence and always kept. Other tokens are kept if ``stats.content_mask`` keeps
    them, they have at least ``min_len`` letters, and (if ``pos`` is given) their
    part of speech is in ``pos``.

    Returns one row per sentence: editorial_id, para_id, sent_id, lemmas.
    """
    index = _phrase_index(phrases)
    keep = (stats.content_mask(tokens) & tokens["lemma"].str.len().ge(min_len)).to_numpy().copy()
    if pos is not None:
        keep &= tokens["pos"].isin(pos).to_numpy()
    lower, lemma = tokens["lower"].to_numpy(), tokens["lemma"].to_numpy()
    eids = tokens["editorial_id"].astype(str).to_numpy()
    sids, pids = tokens["sent_id"].to_numpy(), tokens["para_id"].to_numpy()

    rows, cur, key, pid = [], [], None, None
    n, i = len(tokens), 0
    while i < n:
        k = (eids[i], sids[i])
        if k != key:
            if key is not None:
                rows.append((key[0], pid, key[1], cur))
            key, cur, pid = k, [], pids[i]
        matched = False
        for seq, label in index.get(lower[i], ()):
            j = i + len(seq)
            if j <= n and tuple(lower[i:j]) == seq and eids[j - 1] == eids[i] and sids[j - 1] == sids[i]:
                cur.append(label)
                i, matched = j, True
                break
        if not matched:
            if keep[i]:
                cur.append(lemma[i])
            i += 1
    if key is not None:
        rows.append((key[0], pid, key[1], cur))
    return pd.DataFrame(rows, columns=["editorial_id", "para_id", "sent_id", "lemmas"])


def unit_lemmas(sent_lemmas: pd.DataFrame, units: pd.DataFrame) -> pd.Series:
    """Concatenates sentence lemma lists into units (sentences in sub-headings are dropped)."""
    pmap = units.explode("para_ids").set_index(["editorial_id", "para_ids"])["unit_id"]
    unit = [pmap.get((e, p)) for e, p in zip(sent_lemmas["editorial_id"], sent_lemmas["para_id"])]
    s = sent_lemmas.assign(unit_id=unit).dropna(subset=["unit_id"]).sort_values(["editorial_id", "sent_id"])
    out = s.groupby("unit_id", sort=False)["lemmas"].agg(lambda ls: [t for l in ls for t in l])
    return out.reindex(units["unit_id"]).map(lambda x: x if isinstance(x, list) else []).rename("lemmas")
