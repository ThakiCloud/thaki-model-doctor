"""All network code in the package. Imported lazily, used only when the caller asks for it (``doctor <repo>``,
``inspect --remote``, ``check-revision --online``).

Rules this module enforces:

- Only the public Hugging Face Hub API (or ``HF_ENDPOINT``) is contacted, over the URL forms below.
- Weight files are never downloaded. ``fetch_repo_configs`` downloads small JSON metadata files only, from an
  allowlist, each capped in size, pinned to the resolved commit sha. Safetensors and GGUF *headers* can be read with
  HTTP range requests (a few kilobytes to a few megabytes); tensor data is never requested.
- Repository ids, revisions and file names are validated before they are used in a URL or a local path.
- Requests carry ``User-Agent: thaki-model-doctor/<version>`` so this traffic can be told apart from real model use.
- Files already in the Hugging Face cache (``HF_HUB_CACHE``) or in this tool's cache (``TMD_CACHE_DIR``, default
  ``~/.cache/thaki-model-doctor``) for the same commit are read from disk and never requested again.
- ``TMD_OFFLINE=1`` (``--no-network``) or ``HF_HUB_OFFLINE=1`` turns every request into an error; caches still work.
- A token (``HF_TOKEN``) is sent only to the Hub endpoint, never to a redirect target, and never appears in errors.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from .io import MAX_JSON_BYTES, DoctorInputError, safe_member

_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_REV = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
MAX_RESPONSE = 16 * 1024 * 1024
MAX_REMOTE_HEADER = 16 * 1024 * 1024

# Metadata files fetched for a remote repository. ``*/config.json`` named by modules.json, and the configs of
# Diffusers components named by model_index.json, are added on top (see ``extra_config_names``).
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
    "model_index.json",
    "hf_quant_config.json",
    "quantize_config.json",
    "quant_config.json",
    "preprocessor_config.json",
)
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".h5", ".msgpack", ".onnx",
                   ".gguf", ".ot", ".tflite", ".mlmodel", ".npz", ".npy")
PICKLE_WEIGHTS = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


class HubError(DoctorInputError):
    """The Hub refused or could not answer (not found, gated, private, network failure, offline mode)."""


class OfflineError(HubError):
    """A request was needed but the network is disabled (``--no-network`` / ``TMD_OFFLINE`` / ``HF_HUB_OFFLINE``)."""


def is_repo_id(text: str) -> bool:
    return bool(_REPO.match(text))


def is_commit(text: str | None) -> bool:
    return bool(text and _HEX40.match(text))


def _validate(repo: str, revision: str) -> None:
    if not _REPO.match(repo) or not _REV.match(revision) or ".." in revision:
        raise ValueError(f"invalid repo id or revision: {repo!r} @ {revision!r}")


def _endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def offline() -> bool:
    return any(os.environ.get(v, "").strip().lower() in ("1", "true", "yes", "on")
               for v in ("TMD_OFFLINE", "HF_HUB_OFFLINE"))


def hf_token() -> str | None:
    for v in TOKEN_VARS:
        t = os.environ.get(v, "").strip()
        if t:
            return t
    return None


def user_agent() -> str:
    from . import __version__

    ua = f"thaki-model-doctor/{__version__} (+https://github.com/ThakiCloud/thaki-model-doctor)"
    if os.environ.get("GITHUB_ACTIONS") == "true":
        ua += "; ci/github-actions"
    extra = re.sub(r"[^A-Za-z0-9._/=+-]", "", os.environ.get("TMD_USER_AGENT_EXTRA", ""))[:64]
    if extra:
        ua += f"; {extra}"
    return ua


# ------------------------------------------------------------------------------------------------- caches


def cache_dir() -> Path | None:
    """This tool's cache for immutable (commit-pinned) answers. ``TMD_CACHE_DIR=off`` disables it."""
    raw = os.environ.get("TMD_CACHE_DIR")
    if raw is not None and raw.strip().lower() in ("", "0", "off", "none", "false"):
        return None
    if raw:
        return Path(raw).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "thaki-model-doctor"


def hf_hub_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    home = os.environ.get("HF_HOME") or str(Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
                                            / "huggingface")
    return Path(home).expanduser() / "hub"


def _repo_slug(repo: str) -> str:
    return repo.replace("/", "--")


def hf_snapshot_dir(repo: str, sha: str) -> Path:
    return hf_hub_cache() / f"models--{_repo_slug(repo)}" / "snapshots" / sha


def _cached_ref(repo: str, revision: str) -> str | None:
    """Commit a branch or tag pointed to the last time it was resolved (HF cache ``refs/`` or this tool's cache)."""
    if is_commit(revision):
        return revision
    candidates = [hf_hub_cache() / f"models--{_repo_slug(repo)}" / "refs" / revision]
    cd = cache_dir()
    if cd is not None:
        candidates.append(cd / _repo_slug(repo) / "refs" / revision)
    for p in candidates:
        try:
            sha = p.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if is_commit(sha):
            return sha
    return None


def _cache_path(repo: str, sha: str, name: str) -> Path | None:
    cd = cache_dir()
    if cd is None:
        return None
    return safe_member(cd / _repo_slug(repo) / sha, name)


def _cache_read(repo: str, sha: str, name: str, max_bytes: int) -> bytes | None:
    """File content for ``repo@sha`` from the HF cache or this tool's cache, if present."""
    paths = [safe_member(hf_snapshot_dir(repo, sha), name)]
    own = _cache_path(repo, sha, name)
    if own is not None:
        paths.append(own)
    for p in paths:
        try:
            if p.is_file() and p.stat().st_size <= max_bytes:
                return p.read_bytes()
        except OSError:
            continue
    return None


def _cache_write(repo: str, sha: str, name: str, data: bytes) -> None:
    p = _cache_path(repo, sha, name)
    if p is None:
        return
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)
    except OSError:
        pass  # a read-only cache is not an error


# ------------------------------------------------------------------------------------------------- HTTP


def _urlopen(req: urllib.request.Request, timeout: float) -> Any:
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 - fixed https endpoint, opt-in


def _request(url: str, headers: dict[str, str] | None = None) -> urllib.request.Request:
    if offline():
        raise OfflineError(f"network disabled (--no-network / TMD_OFFLINE / HF_HUB_OFFLINE): {url}")
    req = urllib.request.Request(url, headers={"User-Agent": user_agent(), **(headers or {})})
    token = hf_token()
    if token and url.startswith(_endpoint() + "/"):
        # Unredirected: urllib does not copy it to the CDN host a /resolve/ URL redirects to.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


def _http_error(exc: urllib.error.HTTPError, url: str) -> HubError:
    hint = {401: "gated or private: accept the license on the Hub and set HF_TOKEN",
            403: "access denied: set HF_TOKEN with read access",
            404: "not found (check the repo id, revision and file name)",
            416: "range not satisfiable",
            429: "rate limited by the Hub: retry later, reuse the cache"}.get(exc.code, "")
    return HubError(f"HTTP {exc.code} for {url}" + (f" ({hint})" if hint else ""))


def _get(url: str, max_bytes: int, timeout: float) -> bytes:
    req = _request(url)
    try:
        with _urlopen(req, timeout) as resp:
            data = resp.read(max_bytes + 1)
    except urllib.error.HTTPError as exc:
        raise _http_error(exc, url) from exc
    except urllib.error.URLError as exc:
        raise HubError(f"network error for {url}: {exc.reason}") from exc
    if len(data) > max_bytes:
        raise HubError(f"response from {url} exceeds the {max_bytes}-byte limit")
    return data


def _get_range(url: str, start: int, length: int, timeout: float) -> bytes:
    """Bytes ``[start, start+length)`` of ``url``. Refuses servers that ignore ``Range`` (no full-file fallback)."""
    req = _request(url, {"Range": f"bytes={start}-{start + length - 1}"})
    try:
        with _urlopen(req, timeout) as resp:
            if getattr(resp, "status", 206) != 206:
                raise HubError(f"server ignored the Range header for {url}; not downloading the whole file")
            data = resp.read(length + 1)
    except urllib.error.HTTPError as exc:
        raise _http_error(exc, url) from exc
    except urllib.error.URLError as exc:
        raise HubError(f"network error for {url}: {exc.reason}") from exc
    return data[:length]


def _resolve_url(repo: str, sha: str, name: str) -> str:
    return f"{_endpoint()}/{urllib.parse.quote(repo, safe='/')}/resolve/{sha}/{urllib.parse.quote(name, safe='/')}"


# ------------------------------------------------------------------------------------------------- Hub API


def repo_info(repo: str, revision: str = "main", timeout: float = 20.0) -> dict[str, Any]:
    """Model info at ``revision``: resolved ``sha``, ``siblings`` (name, size, LFS sha256) and ``safetensors``
    parameter counts, from ``/api/models/<repo>/revision/<rev>?blobs=true``.

    Answers for a commit are immutable and cached; a branch or tag is resolved again unless the network is off, in
    which case the last resolution in the cache is used.
    """
    _validate(repo, revision)
    sha = _cached_ref(repo, revision) if (is_commit(revision) or offline()) else None
    if sha:
        cached = _cache_read(repo, sha, ".tmd/info.json", MAX_RESPONSE)
        if cached:
            try:
                data = json.loads(cached)
                if isinstance(data, dict) and isinstance(data.get("siblings"), list):
                    data["_from_cache"] = True
                    return data
            except json.JSONDecodeError:
                pass
    url = (f"{_endpoint()}/api/models/{urllib.parse.quote(repo, safe='/')}/revision/"
           f"{urllib.parse.quote(revision, safe='')}?blobs=true")
    try:
        data = json.loads(_get(url, MAX_RESPONSE, timeout))
    except json.JSONDecodeError as exc:
        raise HubError(f"Hub API returned invalid JSON for {repo}@{revision}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("siblings"), list):
        raise HubError(f"unexpected Hub API answer for {repo}@{revision}")
    resolved = data.get("sha")
    if is_commit(resolved):
        keep = {k: data.get(k) for k in ("sha", "siblings", "safetensors", "gated", "private", "library_name",
                                         "pipeline_tag", "tags", "id")}
        _cache_write(repo, resolved, ".tmd/info.json", json.dumps(keep).encode())
        cd = cache_dir()
        if cd is not None and not is_commit(revision):
            try:
                ref = safe_member(cd / _repo_slug(repo) / "refs", revision)
                ref.parent.mkdir(parents=True, exist_ok=True)
                ref.write_text(resolved, encoding="utf-8")
            except (OSError, DoctorInputError):
                pass
    return data


def hub_lfs_sha256(repo: str, revision: str, timeout: float = 20.0) -> dict[str, str]:
    """Return ``{path: sha256}`` for LFS files of ``repo`` at ``revision`` from the public Hub API."""
    out = {}
    for s in repo_info(repo, revision, timeout).get("siblings", []):
        lfs = s.get("lfs") or {}
        if s.get("rfilename") and lfs.get("sha256"):
            out[s["rfilename"]] = lfs["sha256"]
    return out


def sibling_hashes(info: dict[str, Any]) -> dict[str, str]:
    """``{path: "sha256:<hex>" | "git-sha1:<hex>"}`` from a ``repo_info`` answer."""
    out = {}
    for s in info.get("siblings", []):
        name, lfs = s.get("rfilename"), s.get("lfs") or {}
        if not isinstance(name, str):
            continue
        if lfs.get("sha256"):
            out[name] = "sha256:" + str(lfs["sha256"]).lower()
        elif isinstance(s.get("blobId"), str) and re.fullmatch(r"[0-9a-f]{40}", s["blobId"]):
            out[name] = "git-sha1:" + s["blobId"]
    return out


def hub_file_hashes(repo: str, revision: str, timeout: float = 20.0) -> dict[str, str]:
    """``{path: "sha256:<hex>" | "git-sha1:<hex>"}`` for every file of ``repo`` at ``revision``.

    LFS files (weights) carry their sha256; small files kept in git carry the git blob id, which is
    ``sha1(b"blob <size>\\0" + content)`` and can be recomputed locally.
    """
    return sibling_hashes(repo_info(repo, revision, timeout))


def _is_config_name(name: str, extra: set[str]) -> bool:
    p = PurePosixPath(name)
    if p.suffix.lower() != ".json" or name.lower().endswith(WEIGHT_SUFFIXES):
        return False
    return name in CONFIG_FILES or name in extra


def extra_config_names(dest: Path, names: list[str]) -> set[str]:
    """Second-round metadata: module configs named by ``modules.json``, Diffusers component configs named by
    ``model_index.json``, ONNX export configs and safetensors index files in subfolders."""
    extra: set[str] = set()
    try:
        mods = json.loads((dest / "modules.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        mods = []
    for m in mods if isinstance(mods, list) else []:
        path = str(m.get("path", "")) if isinstance(m, dict) else ""
        if path:
            extra.add(f"{path.strip('/')}/config.json")
    try:
        index = json.loads((dest / "model_index.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        index = {}
    if isinstance(index, dict):
        for comp, spec in index.items():
            if comp.startswith("_") or not isinstance(spec, list):
                continue
            for f in ("config.json", "scheduler_config.json", "tokenizer_config.json",
                      "diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"):
                extra.add(f"{comp}/{f}")
    for n in names:
        if n.startswith("onnx/") and n.count("/") == 1 and n.endswith(("config.json", "tokenizer_config.json")):
            extra.add(n)
        if n.endswith(".safetensors.index.json") and n.count("/") == 1:
            extra.add(n)
    return extra


def fetch_repo_configs(repo: str, revision: str, dest: Path, info: dict[str, Any] | None = None,
                       max_file_bytes: int = MAX_JSON_BYTES, timeout: float = 30.0,
                       skip: frozenset[str] = frozenset()) -> dict[str, Any]:
    """Download the allowlisted JSON metadata files of ``repo`` at the resolved commit into ``dest``.

    Returns ``{"sha", "downloaded": [names], "cached": [names], "skipped": {name: reason}, "bytes": n}``. Weight
    files are never requested. Sizes come from the Hub listing and are checked before and after the download.
    ``downloaded`` lists every file now in ``dest`` (fetched or read from a cache); ``cached`` the ones that did not
    need a request.
    """
    info = info or repo_info(repo, revision, timeout)
    sha = info.get("sha")
    if not isinstance(sha, str) or not _HEX40.fullmatch(sha):
        raise HubError("Hub API did not return a commit sha")
    sizes = {s["rfilename"]: s.get("size") for s in info["siblings"] if isinstance(s.get("rfilename"), str)}
    downloaded: list[str] = []
    cached: list[str] = []
    skipped: dict[str, str] = {}
    total = 0

    def fetch(name: str) -> None:
        nonlocal total
        size = sizes.get(name)
        if isinstance(size, int) and size > max_file_bytes:
            skipped[name] = f"{size} bytes exceeds the {max_file_bytes}-byte limit"
            return
        target = safe_member(dest, name)
        data = _cache_read(repo, sha, name, max_file_bytes)
        if data is not None:
            cached.append(name)
        else:
            data = _get(_resolve_url(repo, sha, name), max_file_bytes, timeout)
            _cache_write(repo, sha, name, data)
            total += len(data)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        downloaded.append(name)

    for name in CONFIG_FILES:
        if name in sizes and name not in skip:
            fetch(name)
    extra = extra_config_names(dest, list(sizes))
    for name in sorted(extra):
        if name in sizes and _is_config_name(name, extra) and name not in downloaded:
            try:
                fetch(name)
            except DoctorInputError as exc:
                skipped[name] = str(exc)
    return {"sha": sha, "downloaded": downloaded, "cached": cached, "skipped": skipped, "bytes": total}


def fetch_safetensors_header(repo: str, sha: str, name: str, size: int | None = None,
                             timeout: float = 30.0) -> tuple[dict[str, Any], int]:
    """Parsed header of a remote ``.safetensors`` file via two range requests (8-byte length, then the JSON header).

    Returns ``(header, bytes_requested)``. The header is cached per commit; tensor data is never requested.
    """
    from .io import parse_safetensors_header

    cache_name = f".tmd/headers/{name}.json"
    raw = _cache_read(repo, sha, cache_name, MAX_REMOTE_HEADER + 64)
    fetched = 0
    if raw is None:
        url = _resolve_url(repo, sha, name)
        prefix = _get_range(url, 0, 8, timeout)
        if len(prefix) != 8:
            raise HubError(f"{name}: could not read the 8-byte header length")
        hlen = int.from_bytes(prefix, "little")
        if hlen > MAX_REMOTE_HEADER:
            raise HubError(f"{name}: header length {hlen} exceeds the {MAX_REMOTE_HEADER}-byte remote limit")
        if isinstance(size, int) and hlen > size - 8:
            raise HubError(f"{name}: header length {hlen} is larger than the file")
        raw = _get_range(url, 8, hlen, timeout) if hlen else b""
        fetched = 8 + len(raw)
        if len(raw) != hlen:
            raise HubError(f"{name}: short header read ({len(raw)} of {hlen} bytes)")
        _cache_write(repo, sha, cache_name, raw)
    file_bytes = size if isinstance(size, int) else 8 + len(raw) + 2 ** 62
    return parse_safetensors_header(raw, file_bytes, PurePosixPath(name).name), fetched


def range_reader(repo: str, sha: str, name: str, timeout: float = 30.0) -> Callable[[int, int], bytes]:
    """A ``read(offset, length)`` function over a remote file, backed by range requests."""
    url = _resolve_url(repo, sha, name)

    def read(offset: int, length: int) -> bytes:
        return _get_range(url, offset, length, timeout)

    return read
