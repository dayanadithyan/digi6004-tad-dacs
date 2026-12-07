"""Text-as-data helpers for the Sunday Times (Sri Lanka) editorial corpus.

Modules
-------
paths   : project folder locations
io      : read, validate, de-duplicate and tidy the editorials
corpus  : spaCy parsing into a cached token table
stats   : per-editorial and per-year corpus-linguistic statistics
plots   : shared plotting style and small-multiple year charts
units   : paragraph units, conflict scope and phrase joining (Step 1.5)
seeds   : Measure B seed screening and freezing
topics  : NMF topic model, K by coherence and stability, sub-topics, A2 shares
tone    : entity-masked VADER and Hu & Liu tone (descriptive)
framing : Measure B (LSS) scoring and the validation sample
tests   : comparisons, decision rule, placebo years, alternative breaks
stance  : negation and stance words that a bag-of-words scale cannot see (descriptive)
reading : the close-reading set and its reading sheet
themes  : theme lists from the close reading and the accountability concordance (descriptive)
"""

__all__ = ["paths", "io", "corpus", "stats", "plots", "units", "seeds", "topics", "tone", "framing", "tests", "stance", "reading", "themes"]
