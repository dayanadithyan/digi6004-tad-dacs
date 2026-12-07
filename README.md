# DIGI6004 Text as Data - DACS on long-form news content

Did the *Sunday Times* (Sri Lanka) change how its editorials framed the armed conflict once the war ended on 18 May 2009? This repository holds the analysis code for the project. It follows *Methodology v2: Measuring shift in editorial perspectives on armed conflict in Sri Lanka* and covers the editorials from 1996 to 2015.

The notebook runs these steps in order:

1. **Corpus preparation.** Validation, de-duplication and text tidying.
2. **Corpus-linguistic profile by year.** spaCy `en_core_web_lg` parse; lexical diversity, readability, POS and entity profiles; keyness and dispersion.
3. **Framing measures.** NMF topics (Measure A); tone; stance and negation; theme lists from a close reading.
4. **Tests at the break.** The war's end is compared with 52-edition windows either side, alternative breaks and placebo years.

## Data

The editorials are **not included**. The source archive permits reproduction only unaltered and with a link, so `data/` is excluded from version control. To rerun the analysis, place the scraped corpus at `data/raw/editorials.json`; `src/tad/io.py` shows the fields it expects. The figures and aggregate tables in `outputs/`, and the outputs saved in the notebook, are included. The notebook outputs contain short quoted excerpts.

## Setup

```bash
python3.14 -m venv ~/.venvs/dh-soton
~/.venvs/dh-soton/bin/pip install -r requirements.txt
~/.venvs/dh-soton/bin/python -m spacy download en_core_web_lg
~/.venvs/dh-soton/bin/python -m ipykernel install --user --name dh-soton --display-name "dh-soton (3.14.2)"
```

Open `analysis.ipynb` with that kernel and run all cells. The first run parses the corpus with spaCy and caches the result in `data/interim/`; later runs take about 1–2 minutes.

## Layout

| Path | Contents |
|---|---|
| `analysis.ipynb` | the notebook; calls functions from `src/tad/` |
| `src/tad/io.py` | read, validate, de-duplicate, tidy; 52-edition windows, alternative breaks and placebo years |
| `src/tad/corpus.py` | spaCy parsing into a cached token table; sentence and entity tables |
| `src/tad/stats.py` | lexical diversity, readability, POS, entities, frequencies, keyness (by year and at the break), dispersion |
| `src/tad/plots.py` | chart style and year small-multiples |
| `src/tad/units.py` | Step 1.5: paragraph units, conflict scope, phrase joining |
| `src/tad/seeds.py` | Measure B seed screening and the one-time seed freeze |
| `src/tad/framing.py` | Measure B scaling (LSS); not run in the second run (Option 1, notebook section 19) |
| `src/tad/stance.py` | negation and stance words that a bag-of-words scale cannot see (section 20) |
| `src/tad/reading.py` | the close-reading set and its reading sheet (section 21) |
| `src/tad/themes.py` | theme lists from the close reading, fixed before computing; accountability concordance (section 22) |
| `src/tad/accountability.py` | stance towards international scrutiny, coded once per editorial (Option B) |
| `src/tad/tests.py` | comparisons, decision rule, placebo years, alternative breaks, keyness at every cut-off |
| `data/raw/` | `editorials.json` as scraped. Never edited. Not in the repository |
| `data/interim/` | rebuildable caches (token table) |
| `data/processed/` | cleaned tables for later steps |
| `outputs/tables/`, `outputs/figures/` | results |
| `archive/` | the notebook before the Option 1 decision, and superseded outputs (see `archive/README.md`) |
