"""Step 1b: split editorials into paragraphs, sentences and tokens with spaCy.

The output is one long token table (one row per token) that every statistic in
``stats`` is computed from. Parsing takes a few minutes, so the table is cached
in data/interim and reused while the tidied texts are unchanged.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pandas as pd
import spacy

from . import paths

DEFAULT_MODEL = "en_core_web_lg"   # large model: better NER and lemmas on Sri Lankan names

TOKEN_COLUMNS = [
    "editorial_id", "year", "para_id", "sent_id", "tok_id", "token", "lower", "lemma",
    "pos", "tag", "is_alpha", "is_stop", "is_punct", "like_num", "ent_type", "ent_iob",
]


def load_nlp(model: str = DEFAULT_MODEL) -> spacy.language.Language:
    """Load the spaCy pipeline. Every component is needed: parser (sentences), lemmatiser, NER."""
    candidates = [model]
    if model == DEFAULT_MODEL:
        candidates.append("en_core_web_sm")

    last_error = None
    for candidate in candidates:
        try:
            nlp = spacy.load(candidate)
            if candidate != model:
                print(f"Large spaCy model unavailable; using fallback model '{candidate}'.")
            break
        except (OSError, IOError) as exc:
            last_error = exc
    else:
        raise RuntimeError(
            f"spaCy model '{model}' is not installed in the active kernel. "
            "Install it with: python -m spacy download en_core_web_lg"
        ) from last_error

    nlp.max_length = 2_000_000
    return nlp


def _corpus_fingerprint(df: pd.DataFrame, nlp) -> str:
    h = hashlib.sha1()
    h.update(f"{nlp.meta['name']}-{nlp.meta['version']}-{spacy.__version__}".encode())
    for eid, text in zip(df["editorial_id"], df["text"]):
        h.update(eid.encode())
        h.update(text.encode())
    return h.hexdigest()[:12]


def parse_corpus(df: pd.DataFrame, nlp=None, cache_dir: Path = paths.INTERIM,
                 force: bool = False, batch_size: int = 64, verbose: bool = True) -> pd.DataFrame:
    """Parse every editorial paragraph-by-paragraph and return the token table.

    Paragraphs are parsed separately so that no sentence crosses a paragraph break.
    ``sent_id`` is numbered within each editorial (0, 1, 2, ...) across paragraphs.

    The cache file name carries a fingerprint of the texts and model version, so
    changing tidy_text() or upgrading spaCy triggers a fresh parse automatically.
    """
    nlp = nlp or load_nlp()
    cache = Path(cache_dir) / f"tokens_{nlp.meta['name']}_{_corpus_fingerprint(df, nlp)}.parquet"
    if cache.exists() and not force:
        if verbose:
            print(f"Loaded cached token table: {cache.name}")
        return pd.read_parquet(cache)

    items = []  # ((editorial_id, year, para_id), paragraph text)
    for eid, year, text in zip(df["editorial_id"], df["year"], df["text"]):
        for pid, para in enumerate(text.split("\n\n")):
            items.append((para, (eid, int(year), pid)))

    t0 = time.time()
    cols = {c: [] for c in TOKEN_COLUMNS}
    sent_counter: dict[str, int] = {}
    for i, (doc, (eid, year, pid)) in enumerate(nlp.pipe(items, as_tuples=True, batch_size=batch_size)):
        s_base = sent_counter.get(eid, 0)
        n_sents = 0
        for s_i, sent in enumerate(doc.sents):
            n_sents += 1
            for tok in sent:
                cols["editorial_id"].append(eid)
                cols["year"].append(year)
                cols["para_id"].append(pid)
                cols["sent_id"].append(s_base + s_i)
                cols["tok_id"].append(tok.i)
                cols["token"].append(tok.text)
                cols["lower"].append(tok.lower_)
                cols["lemma"].append(tok.lemma_.lower())
                cols["pos"].append(tok.pos_)
                cols["tag"].append(tok.tag_)
                cols["is_alpha"].append(tok.is_alpha)
                cols["is_stop"].append(tok.is_stop)
                cols["is_punct"].append(tok.is_punct)
                cols["like_num"].append(tok.like_num)
                cols["ent_type"].append(tok.ent_type_)
                cols["ent_iob"].append(tok.ent_iob_)
        sent_counter[eid] = s_base + n_sents
        if verbose and (i + 1) % 2000 == 0:
            print(f"  {i + 1:,}/{len(items):,} paragraphs  ({time.time() - t0:.0f}s)")

    tokens = pd.DataFrame(cols)
    # whitespace-only tokens (spaCy 'SPACE') carry nothing for counting
    tokens = tokens[tokens["pos"] != "SPACE"].reset_index(drop=True)
    for c in ("editorial_id", "pos", "tag", "ent_type", "ent_iob"):
        tokens[c] = tokens[c].astype("category")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tokens.to_parquet(cache, index=False)
    if verbose:
        print(f"Parsed {len(items):,} paragraphs -> {len(tokens):,} tokens in {time.time() - t0:.0f}s; cached to {cache.name}")
    return tokens


def sentence_table(tokens: pd.DataFrame) -> pd.DataFrame:
    """One row per sentence: editorial, paragraph, length in tokens and in words, and its text."""
    g = tokens.groupby(["editorial_id", "sent_id"], observed=True, sort=False)
    out = g.agg(year=("year", "first"), para_id=("para_id", "first"),
                n_tokens=("token", "size"), n_words=("is_alpha", "sum"))
    out["text"] = g["token"].agg(" ".join)
    return out.reset_index()


def entity_table(tokens: pd.DataFrame) -> pd.DataFrame:
    """One row per named-entity mention (consecutive B/I tokens joined)."""
    ents = tokens[tokens["ent_iob"].isin(["B", "I"])][["editorial_id", "year", "sent_id", "token", "ent_type", "ent_iob"]]
    start = (ents["ent_iob"] == "B").cumsum()
    out = ents.groupby(start, sort=False).agg(
        editorial_id=("editorial_id", "first"), year=("year", "first"),
        label=("ent_type", "first"), text=("token", " ".join),
    )
    out["text"] = out["text"].str.replace(r" (?=['’]s\b)", "", regex=True)
    for c in ("editorial_id", "label"):
        out[c] = out[c].astype(str)
    return out.reset_index(drop=True)
