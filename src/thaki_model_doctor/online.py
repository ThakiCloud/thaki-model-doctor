"""All network code in the package. Imported lazily, used only when the caller asks for it (``--online``,
``inspect --remote``).

Rules this module enforces:

- Only the public Hugging Face Hub API (or ``HF_ENDPOINT``) is contacted, over the URL forms below.
- Weight files are never downloaded. ``fetch_repo_configs`` downloads small JSON metadata files only, from an
  allowlist, each capped in size, pinned to the resolved commit sha.
- Repository ids, revisions and file names are validated before they are used in a URL or a local path.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

from .io import MAX_JSON_BYTES, DoctorInputError, safe_member

_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_REV = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
MAX_RESPONSE = 16 * 1024 * 1024

# Metadata files fetched by ``inspect --remote``. Any ``*/config.json`` named by modules.json is added on top.
CONFIG_FILES = (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "generation_config.json",
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
    "adapter_config.json",
    "model.safetensors.index.json",
)
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".h5", ".msgpack", ".onnx",
                   ".gguf", ".ot", ".tflite", ".mlmodel", ".npz", ".npy")
PICKLE_WEIGHTS = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")


class HubError(DoctorInputError):
    """The Hub refused or could not answer (not found, gated, private, network failure)."""


def _validate(repo: str, revision: str) -> None:
    if not _REPO.match(repo) or not _REV.match(revision) or ".." in revision:
        raise ValueError(f"invalid repo id or revision: {repo!r} @ {revision!r}")


def _endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def _get(url: str, max_bytes: int, timeout: float) -> bytes:
    from . import __version__

    req = urllib.request.Request(url, headers={"User-Agent": f"thaki-model-doctor/{__version__}"})
    token = os.environ.get("HF_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https endpoint, opt-in
            data = resp.read(max_bytes + 1)
    except urllib.error.HTTPError as exc:
        hint = {401: "gated or private: accept the license on the Hub and set HF_TOKEN",
                403: "access denied: set HF_TOKEN with read access",
                404: "not found (check the repo id, revision and file name)"}.get(exc.code, "")
        raise HubError(f"HTTP {exc.code} for {url}" + (f" ({hint})" if hint else "")) from exc
    except urllib.error.URLError as exc:
        raise HubError(f"network error for {url}: {exc.reason}") from exc
    if len(data) > max_bytes:
        raise HubError(f"response from {url} exceeds the {max_bytes}-byte limit")
    return data


def repo_info(repo: str, revision: str = "main", timeout: float = 20.0) -> dict[str, Any]:
    """Model info at ``revision``: resolved ``sha``, ``siblings`` (name, size, LFS sha256) and ``safetensors``
    parameter counts, from ``/api/models/<repo>/revision/<rev>?blobs=true``."""
    _validate(repo, revision)
    url = (f"{_endpoint()}/api/models/{urllib.parse.quote(repo, safe='/')}/revision/"
           f"{urllib.parse.quote(revision, safe='')}?blobs=true")
    try:
        data = json.loads(_get(url, MAX_RESPONSE, timeout))
    except json.JSONDecodeError as exc:
        raise HubError(f"Hub API returned invalid JSON for {repo}@{revision}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("siblings"), list):
        raise HubError(f"unexpected Hub API answer for {repo}@{revision}")
    return data


def hub_lfs_sha256(repo: str, revision: str, timeout: float = 20.0) -> dict[str, str]:
    """Return ``{path: sha256}`` for LFS files of ``repo`` at ``revision`` from the public Hub API."""
    out = {}
    for s in repo_info(repo, revision, timeout).get("siblings", []):
        lfs = s.get("lfs") or {}
        if s.get("rfilename") and lfs.get("sha256"):
            out[s["rfilename"]] = lfs["sha256"]
    return out


def hub_file_hashes(repo: str, revision: str, timeout: float = 20.0) -> dict[str, str]:
    """``{path: "sha256:<hex>" | "git-sha1:<hex>"}`` for every file of ``repo`` at ``revision``.

    LFS files (weights) carry their sha256; small files kept in git carry the git blob id, which is
    ``sha1(b"blob <size>\\0" + content)`` and can be recomputed locally.
    """
    out = {}
    for s in repo_info(repo, revision, timeout).get("siblings", []):
        name, lfs = s.get("rfilename"), s.get("lfs") or {}
        if not isinstance(name, str):
            continue
        if lfs.get("sha256"):
            out[name] = "sha256:" + str(lfs["sha256"]).lower()
        elif isinstance(s.get("blobId"), str) and re.fullmatch(r"[0-9a-f]{40}", s["blobId"]):
            out[name] = "git-sha1:" + s["blobId"]
    return out


def _is_config_name(name: str, extra: set[str]) -> bool:
    p = PurePosixPath(name)
    if p.suffix.lower() != ".json" or name.lower().endswith(WEIGHT_SUFFIXES):
        return False
    return name in CONFIG_FILES or name in extra


def fetch_repo_configs(repo: str, revision: str, dest: Path, info: dict[str, Any] | None = None,
                       max_file_bytes: int = MAX_JSON_BYTES, timeout: float = 30.0) -> dict[str, Any]:
    """Download the allowlisted JSON metadata files of ``repo`` at the resolved commit into ``dest``.

    Returns ``{"sha", "downloaded": [names], "skipped": {name: reason}, "bytes": n}``. Weight files are never
    requested. Sizes come from the Hub listing and are checked before and after the download.
    """
    info = info or repo_info(repo, revision, timeout)
    sha = info.get("sha")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise HubError("Hub API did not return a commit sha")
    sizes = {s["rfilename"]: s.get("size") for s in info["siblings"] if isinstance(s.get("rfilename"), str)}
    downloaded: list[str] = []
    skipped: dict[str, str] = {}
    total = 0

    def fetch(name: str) -> None:
        nonlocal total
        size = sizes.get(name)
        if isinstance(size, int) and size > max_file_bytes:
            skipped[name] = f"{size} bytes exceeds the {max_file_bytes}-byte limit"
            return
        target = safe_member(dest, name)
        url = (f"{_endpoint()}/{urllib.parse.quote(repo, safe='/')}/resolve/{sha}/"
               f"{urllib.parse.quote(name, safe='/')}")
        data = _get(url, max_file_bytes, timeout)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        downloaded.append(name)
        total += len(data)

    extra: set[str] = set()
    for name in CONFIG_FILES:
        if name in sizes:
            fetch(name)
    modules = dest / "modules.json"
    if modules.is_file():
        try:
            mods = json.loads(modules.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            mods = []
        for m in mods if isinstance(mods, list) else []:
            path = str(m.get("path", "")) if isinstance(m, dict) else ""
            if path:
                extra.add(f"{path.strip('/')}/config.json")
    for name in sorted(extra):
        if name in sizes and _is_config_name(name, extra) and name not in downloaded:
            try:
                fetch(name)
            except DoctorInputError as exc:
                skipped[name] = str(exc)
    return {"sha": sha, "downloaded": downloaded, "skipped": skipped, "bytes": total}
