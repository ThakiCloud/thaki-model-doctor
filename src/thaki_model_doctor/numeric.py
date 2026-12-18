"""Pure-Python numeric helpers and loaders for vector / score files (numpy only for .npy/.npz)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from .io import MAX_JSON_BYTES, DoctorInputError, read_json

Matrix = list[list[float]]


def _as_float(x: Any) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise DoctorInputError(f"expected a number, got {type(x).__name__}")
    return float(x)


def _to_matrix(obj: Any) -> Matrix:
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    if isinstance(obj, list) and obj and all(isinstance(r, list) for r in obj):
        return [[_as_float(v) for v in r] for r in obj]
    if isinstance(obj, list):
        return [[_as_float(v)] for v in obj]
    raise DoctorInputError("expected a list of numbers or a list of rows")


def load_vectors(path: Path) -> Matrix:
    """Load a 2-D array of floats (rows = items). A 1-D file becomes one column (e.g. reranker logits).

    Accepted: ``.json`` (list or list of lists, or ``{"vectors": ...}`` / ``{"scores": ...}``), ``.jsonl`` (one row or
    number per line), ``.csv`` / ``.tsv`` (numbers only), ``.npy`` (needs numpy, loaded with ``allow_pickle=False``).
    """
    suf = path.suffix.lower()
    if path.stat().st_size > MAX_JSON_BYTES * 16:
        raise DoctorInputError(f"{path.name}: file too large")
    if suf == ".npy":
        import numpy as np  # optional; caller reports skipped on ImportError

        return _to_matrix(np.load(path, allow_pickle=False))
    if suf == ".json":
        obj = read_json(path)
        if isinstance(obj, dict):
            for key in ("vectors", "embeddings", "scores", "logits"):
                if key in obj:
                    return _to_matrix(obj[key])
            raise DoctorInputError(f"{path.name}: object has none of vectors/embeddings/scores/logits")
        return _to_matrix(obj)
    if suf == ".jsonl":
        rows: list[Any] = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
        return _to_matrix(rows)
    if suf in (".csv", ".tsv"):
        delim = "\t" if suf == ".tsv" else ","
        with path.open(encoding="utf-8", newline="") as fh:
            return [[float(v) for v in row] for row in csv.reader(fh, delimiter=delim) if row]
    raise DoctorInputError(f"{path.name}: unsupported vector format (use .json/.jsonl/.csv/.tsv/.npy)")


def load_score_groups(path: Path) -> dict[str, list[float]]:
    """Scores for rank comparison. A JSON object maps group id -> list of scores (e.g. one query's candidates);
    any other accepted vector file is one group named ``all``."""
    if path.suffix.lower() == ".json":
        obj = read_json(path)
        if isinstance(obj, dict) and not any(k in obj for k in ("vectors", "embeddings", "scores", "logits")):
            return {str(k): [_as_float(v) for v in vals] for k, vals in obj.items()}
    m = load_vectors(path)
    if any(len(r) != 1 for r in m):
        raise DoctorInputError(f"{path.name}: expected one score per item")
    return {"all": [r[0] for r in m]}


def cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)


def all_finite(m: Matrix) -> bool:
    return all(math.isfinite(v) for r in m for v in r)


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation with average ranks for ties. NaN if either side is constant."""
    if len(a) != len(b) or len(a) < 2:
        raise DoctorInputError("spearman needs two equal-length lists with at least 2 items")
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    if va == 0 or vb == 0:
        return float("nan")
    return cov / (va * vb)
