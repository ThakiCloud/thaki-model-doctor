"""One view of a model repository for the ``doctor`` checks, whether it is a local directory or a Hub repository.

A :class:`ModelView` holds the directory with the metadata files (the model directory itself, or a temporary
directory with the JSON files fetched from the Hub), the full file listing with sizes and hashes, and optionally the
merged safetensors tensor table and GGUF metadata, all read without tensor data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from .io import DoctorInputError, read_json, read_safetensors_header, safe_member

MAX_LIST_FILES = 20000
MAX_HEADER_FILES = 64
MAX_GGUF_FILES = 32
GGUF_WANT = {"general.architecture", "general.file_type", "{arch}.context_length"}


@dataclass
class ModelView:
    root: Path
    target: str
    files: dict[str, int | None]
    hashes: dict[str, str] = field(default_factory=dict)
    remote: bool = False
    repo: str | None = None
    revision: str | None = None
    sha: str | None = None
    info: dict[str, Any] = field(default_factory=dict)
    tensors: dict[str, dict[str, Any]] | None = None
    tensor_notes: list[str] = field(default_factory=list)
    gguf: dict[str, dict[str, Any]] = field(default_factory=dict)
    fetched: dict[str, Any] = field(default_factory=dict)

    def has(self, name: str) -> bool:
        return name in self.files

    def json(self, name: str) -> Any | None:
        """Parsed JSON file from the metadata directory, or None if absent (raises on malformed input)."""
        p = safe_member(self.root, name)
        return read_json(p) if p.is_file() else None

    def json_or_empty(self, name: str) -> Any:
        try:
            v = self.json(name)
        except DoctorInputError:
            return {}
        return v if v is not None else {}

    def under(self, prefix: str) -> list[str]:
        pre = prefix.rstrip("/") + "/"
        return [n for n in self.files if n.startswith(pre)]

    def file_hash(self, name: str) -> str | None:
        """``git-sha1:``/``sha256:`` hash: from the Hub listing (remote) or the git blob id computed locally."""
        if name in self.hashes:
            return self.hashes[name]
        if self.remote:
            return None
        p = safe_member(self.root, name)
        size = self.files.get(name)
        if not p.is_file() or (isinstance(size, int) and size > 64 * 1024 * 1024):
            return None
        from .static_checks import git_blob_sha1

        self.hashes[name] = "git-sha1:" + git_blob_sha1(p)
        return self.hashes[name]


def list_local(root: Path) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    if root.is_file():
        return {root.name: root.stat().st_size}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        rel = Path(dirpath).relative_to(root)
        if len(rel.parts) > 4:
            dirnames[:] = []
            continue
        for f in sorted(filenames):
            if f.startswith("."):
                continue
            name = str(PurePosixPath(*rel.parts, f)) if rel.parts else f
            try:
                out[name] = os.stat(Path(dirpath) / f).st_size
            except OSError:
                out[name] = None
            if len(out) >= MAX_LIST_FILES:
                return out
    return out


def root_safetensors(files: dict[str, int | None], index: Any) -> list[str]:
    """Top-level safetensors files of the model: shards named by ``model.safetensors.index.json``, or the
    ``*.safetensors`` files at the repository root."""
    if isinstance(index, dict) and isinstance(index.get("weight_map"), dict):
        return sorted({str(v) for v in index["weight_map"].values()})
    return sorted(n for n in files if n.endswith(".safetensors") and "/" not in n)


def local_view(path: str | Path, with_tensors: bool = True) -> ModelView:
    root = Path(path)
    if not root.exists():
        raise DoctorInputError(f"path does not exist: {root}")
    v = ModelView(root=root if root.is_dir() else root.parent, target=str(root), files=list_local(root))
    if with_tensors:
        _local_tensors(v)
        _local_gguf(v)
    return v


def _local_tensors(v: ModelView) -> None:
    try:
        index = v.json("model.safetensors.index.json")
    except DoctorInputError as exc:
        v.tensor_notes.append(str(exc))
        return
    names = root_safetensors(v.files, index)
    if not names:
        return
    table: dict[str, dict[str, Any]] = {}
    for n in names[:MAX_HEADER_FILES]:
        try:
            p = safe_member(v.root, n)
        except DoctorInputError as exc:
            v.tensor_notes.append(str(exc))
            continue
        if not p.is_file():
            v.tensor_notes.append(f"shard listed in the index is missing: {n}")
            continue
        try:
            h = read_safetensors_header(p)
        except (DoctorInputError, OSError) as exc:
            v.tensor_notes.append(str(exc))
            continue
        for t, info in h["tensors"].items():
            table[t] = {"dtype": info["dtype"], "shape": info["shape"], "file": n}
    if len(names) > MAX_HEADER_FILES:
        v.tensor_notes.append(f"read the headers of {MAX_HEADER_FILES} of {len(names)} shards")
    v.tensors = table


def _local_gguf(v: ModelView) -> None:
    from .gguf import file_reader, read_gguf_metadata

    for n in sorted(x for x in v.files if x.lower().endswith(".gguf"))[:MAX_GGUF_FILES]:
        try:
            v.gguf[n] = read_gguf_metadata(file_reader(safe_member(v.root, n)), GGUF_WANT)
        except (DoctorInputError, OSError) as exc:
            v.gguf[n] = {"error": str(exc)}


def remote_view(repo: str, revision: str, dest: Path, headers: bool = True,
                skip: frozenset[str] = frozenset()) -> ModelView:
    """Fetch the listing and the allowlisted JSON metadata of ``repo@revision`` into ``dest``; with ``headers``
    also read safetensors headers and GGUF metadata with range requests (bounded, cached per commit)."""
    from .online import fetch_repo_configs, repo_info, sibling_hashes

    info = repo_info(repo, revision)
    sha = info.get("sha")
    siblings = [s for s in info["siblings"] if isinstance(s.get("rfilename"), str)]
    files = {s["rfilename"]: s.get("size") if isinstance(s.get("size"), int) else None for s in siblings}
    fetched = fetch_repo_configs(repo, revision, dest, info=info, skip=skip)
    v = ModelView(root=dest, target=f"hf://{repo}@{revision}", files=files, hashes=sibling_hashes(info),
                  remote=True, repo=repo, revision=revision, sha=sha, info=info, fetched=fetched)
    if headers:
        _remote_tensors(v)
        _remote_gguf(v)
    return v


def _remote_tensors(v: ModelView) -> None:
    from .online import HubError, fetch_safetensors_header

    try:
        index = v.json("model.safetensors.index.json")
    except DoctorInputError as exc:
        v.tensor_notes.append(str(exc))
        return
    names = [n for n in root_safetensors(v.files, index) if n in v.files]
    if not names:
        return
    table: dict[str, dict[str, Any]] = {}
    requested = 0
    for n in names[:MAX_HEADER_FILES]:
        try:
            h, got = fetch_safetensors_header(str(v.repo), str(v.sha), n, v.files.get(n))
        except (HubError, DoctorInputError, ValueError) as exc:
            v.tensor_notes.append(f"{n}: header not read ({exc})")
            continue
        requested += got
        for t, info in h["tensors"].items():
            table[t] = {"dtype": info["dtype"], "shape": info["shape"], "file": n}
    if len(names) > MAX_HEADER_FILES:
        v.tensor_notes.append(f"read the headers of {MAX_HEADER_FILES} of {len(names)} shards")
    v.fetched["header_bytes"] = v.fetched.get("header_bytes", 0) + requested
    v.tensors = table if table else None


def _remote_gguf(v: ModelView) -> None:
    import json

    from .gguf import read_gguf_metadata
    from .online import HubError, _cache_read, _cache_write, range_reader

    total = 0
    for n in sorted(x for x in v.files if x.lower().endswith(".gguf"))[:MAX_GGUF_FILES]:
        key = f".tmd/gguf/{n}.json"
        cached = _cache_read(str(v.repo), str(v.sha), key, 4 * 1024 * 1024)
        if cached:
            try:
                v.gguf[n] = json.loads(cached)
                continue
            except json.JSONDecodeError:
                pass
        try:
            meta = read_gguf_metadata(range_reader(str(v.repo), str(v.sha), n), GGUF_WANT)
        except (HubError, DoctorInputError, ValueError) as exc:
            v.gguf[n] = {"error": str(exc)}
            continue
        total += meta["bytes_read"]
        v.gguf[n] = meta
        _cache_write(str(v.repo), str(v.sha), key, json.dumps(meta, default=str).encode())
    if total:
        v.fetched["header_bytes"] = v.fetched.get("header_bytes", 0) + total
