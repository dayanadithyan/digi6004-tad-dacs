"""Project folder locations, resolved from this file so notebooks can run from anywhere."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"              # editorials.json exactly as scraped; never modified
INTERIM = DATA / "interim"      # caches that can be rebuilt (spaCy token table)
PROCESSED = DATA / "processed"  # cleaned tables used by later steps

OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"

EDITORIALS_JSON = RAW / "editorials.json"


def ensure_dirs() -> None:
    for p in (RAW, INTERIM, PROCESSED, FIGURES, TABLES):
        p.mkdir(parents=True, exist_ok=True)
