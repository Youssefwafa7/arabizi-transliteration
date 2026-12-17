"""Load separately provided Kaggle inputs and write validated local predictions."""

import csv
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re


REPOSITORY = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("ARABIZI_WORK_DIR", REPOSITORY / "local" / "v11")).resolve()
INPUTS = ROOT / "inputs"
OUT = ROOT / "out"
CACHE = ROOT.parent / "kaggle-cache"
EVALUATION = ROOT.parent / "evaluation"
COMP = Path(os.environ.get("ARABIZI_DATA_DIR", ROOT.parent / "competition_plan2")).resolve()
MODELS = Path(os.environ.get("ARABIZI_MODELS_DIR", REPOSITORY / "models")).resolve()
COMPETITION_ROWS = 5668
ARABIC_LETTER = re.compile("[ء-ي]")
FORBIDDEN_CONTROL = re.compile(r"[\r\n\0\ufffd]")


def read(path, column="Egyptian"):
    """Read prediction or source rows, preserving the order in the file."""
    path = Path(path)
    try:
        handle = path.open("r", encoding="utf-8-sig", newline="")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing competition input: {path}. See scripts/README.md.") from exc
    with handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames != ["ID", column]:
            raise ValueError(f"{path.name} must have columns ID,{column}")
        rows = {}
        for row in reader:
            if None in row or row[column] is None or not row["ID"] or row["ID"] in rows:
                raise ValueError(f"Invalid row or duplicate ID in {path.name} at line {reader.line_num}")
            rows[row["ID"]] = row[column]
    if len(rows) != COMPETITION_ROWS:
        raise ValueError(f"{path.name} has {len(rows)} rows, expected {COMPETITION_ROWS}")
    return rows


@lru_cache(maxsize=1)
def expected_ids():
    return tuple(read(COMP / "sample_submission.csv"))


def load(tag):
    if tag == "test":
        rows = read(COMP / "test.csv", "Franco")
    else:
        filename = f"{tag}.csv"
        path = INPUTS / filename
        rows = read(path if path.is_file() else OUT / filename)
    ids = expected_ids()
    if set(rows) != set(ids):
        raise ValueError(f"{tag} has different IDs from the official sample")
    return [rows[i] for i in ids]


def validate(rows):
    ids = expected_ids()
    if len(rows) != len(ids):
        raise ValueError(f"Expected {len(ids)} predictions, got {len(rows)}")
    for identifier, text, source in zip(ids, rows, load("test")):
        if not text or text != text.strip() or not ARABIC_LETTER.search(text) or FORBIDDEN_CONTROL.search(text):
            raise ValueError(f"Invalid prediction for {identifier}")
        if not 0.35 * len(source) <= len(text) <= 1.55 * len(source) + 5:
            raise ValueError(f"Length outlier for {identifier}: {len(source)} -> {len(text)}")


def save(tag, rows):
    if not re.fullmatch(r"[a-z0-9_]+", tag):
        raise ValueError(f"Invalid prediction name: {tag}")
    validate(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{tag}.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["ID", "Egyptian"])
        writer.writerows(zip(expected_ids(), rows))
    if tuple(read(path)) != expected_ids():
        raise ValueError(f"ID order changed while writing {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"{tag} {len(rows)} rows sha256={digest}", flush=True)
    return path
