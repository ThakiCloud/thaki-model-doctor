"""Untrusted-input readers: bounded JSON, safetensors headers, and path containment.

Nothing here unpickles anything or reads tensor bodies. Model repositories are treated as hostile input: file names
taken from index files or ``modules.json`` must stay inside the model directory, and every size is capped.
"""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path, PurePosixPath
from typing import Any

MAX_HEADER_BYTES = 100 * 1024 * 1024  # same ceiling as the reference safetensors implementation
MAX_JSON_BYTES = 64 * 1024 * 1024

DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1, "F8_E8M0": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
    "F4": 0.5, "F6_E2M3": 0.75, "F6_E3M2": 0.75,
}

PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")


class DoctorInputError(ValueError):
    """Raised when an input file is malformed, oversized, or tries to escape its directory."""


def safe_member(root: Path, name: str) -> Path:
    """Resolve ``name`` (taken from an untrusted manifest) as a path strictly inside ``root``.

    Rejects absolute paths, drive letters, backslashes, and ``..`` components *by name*, then re-checks the lexical
    result. Symlinks are allowed to point elsewhere (Hugging Face caches store files as symlinks to blobs), but the
    name itself can never climb out of ``root``.
    """
    if not isinstance(name, str) or not name or "\x00" in name:
        raise DoctorInputError(f"invalid member name: {name!r}")
    if "\\" in name or name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        raise DoctorInputError(f"member name must be a relative POSIX path: {name!r}")
    parts = PurePosixPath(name).parts
    if any(p == ".." for p in parts):
        raise DoctorInputError(f"member name escapes the model directory: {name!r}")
    candidate = Path(os.path.normpath(root / Path(*parts)))
    root_n = Path(os.path.normpath(root))
    if candidate != root_n and root_n not in candidate.parents:
        raise DoctorInputError(f"member name escapes the model directory: {name!r}")
    return candidate


def read_json(path: Path, max_bytes: int = MAX_JSON_BYTES) -> Any:
    size = path.stat().st_size
    if size > max_bytes:
        raise DoctorInputError(f"{path.name}: {size} bytes exceeds the {max_bytes}-byte limit")
    with path.open("rb") as fh:
        raw = fh.read(max_bytes + 1)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DoctorInputError(f"{path.name}: not valid JSON ({exc})") from exc


def read_json_if_exists(path: Path) -> Any | None:
    return read_json(path) if path.is_file() else None


def read_safetensors_header(path: Path, max_header: int = MAX_HEADER_BYTES) -> dict[str, Any]:
    """Return ``{"metadata": {...}, "tensors": {name: {"dtype", "shape", "data_offsets"}}, "file_bytes": n}``.

    Only the 8-byte length prefix and the JSON header are read. Offsets, shapes and dtypes are validated against
    the file size so a truncated or crafted file is reported instead of trusted.
    """
    file_bytes = path.stat().st_size
    if file_bytes < 8:
        raise DoctorInputError(f"{path.name}: too small to be safetensors ({file_bytes} bytes)")
    with path.open("rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        if hlen > max_header:
            raise DoctorInputError(f"{path.name}: header length {hlen} exceeds the {max_header}-byte limit")
        if hlen > file_bytes - 8:
            raise DoctorInputError(f"{path.name}: header length {hlen} is larger than the file")
        raw = fh.read(hlen)
    return parse_safetensors_header(raw, file_bytes, path.name)


def parse_safetensors_header(raw: bytes, file_bytes: int, name: str) -> dict[str, Any]:
    """Validate and parse the JSON header bytes of a safetensors file of ``file_bytes`` total bytes."""
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DoctorInputError(f"{name}: header is not valid JSON ({exc})") from exc
    if not isinstance(header, dict):
        raise DoctorInputError(f"{name}: header is not a JSON object")
    metadata = header.pop("__metadata__", {}) or {}
    data_bytes = file_bytes - 8 - len(raw)
    tensors: dict[str, Any] = {}
    for tname, info in header.items():
        if not isinstance(info, dict):
            raise DoctorInputError(f"{name}: tensor {tname!r} entry is not an object")
        dtype, shape, offs = info.get("dtype"), info.get("shape"), info.get("data_offsets")
        if dtype not in DTYPE_BYTES:
            raise DoctorInputError(f"{name}: tensor {tname!r} has unknown dtype {dtype!r}")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise DoctorInputError(f"{name}: tensor {tname!r} has an invalid shape {shape!r}")
        if (not isinstance(offs, list) or len(offs) != 2 or not all(isinstance(o, int) for o in offs)
                or not 0 <= offs[0] <= offs[1] <= data_bytes):
            raise DoctorInputError(f"{name}: tensor {tname!r} has offsets {offs!r} outside the data section")
        expected = math.ceil(math.prod(shape) * DTYPE_BYTES[dtype])
        if offs[1] - offs[0] != expected:
            raise DoctorInputError(
                f"{name}: tensor {tname!r} spans {offs[1] - offs[0]} bytes, dtype/shape imply {expected}")
        tensors[tname] = {"dtype": dtype, "shape": shape, "data_offsets": offs}
    return {"metadata": metadata, "tensors": tensors, "file_bytes": file_bytes}


def weight_files(model_dir: Path) -> list[Path]:
    """Safetensors files that make up the model, following ``*.safetensors.index.json`` when present."""
    if model_dir.is_file():
        return [model_dir]
    indexes = sorted(model_dir.glob("*.safetensors.index.json"))
    if indexes:
        out: list[Path] = []
        for idx in indexes:
            wmap = (read_json(idx) or {}).get("weight_map", {})
            if not isinstance(wmap, dict):
                raise DoctorInputError(f"{idx.name}: weight_map is not an object")
            for shard in sorted(set(wmap.values())):
                p = safe_member(model_dir, shard)
                if p not in out:
                    out.append(p)
        return out
    return sorted(model_dir.glob("*.safetensors"))


def collect_tensors(model_dir: Path) -> dict[str, dict[str, Any]]:
    """Merged tensor table (name -> dtype/shape/file) over all shards. Missing shards raise."""
    table: dict[str, dict[str, Any]] = {}
    for wf in weight_files(model_dir):
        if not wf.is_file():
            raise DoctorInputError(f"shard listed in the index is missing: {wf.name}")
        for name, info in read_safetensors_header(wf)["tensors"].items():
            table[name] = {"dtype": info["dtype"], "shape": info["shape"], "file": wf.name}
    return table
