"""``doctor``: run the applicable checks on one model, local directory or Hugging Face repository.

This is what the GitHub Action runs. By default it reads metadata only: the file listing, small JSON configs and,
for a Hub repository, safetensors/GGUF headers through range requests. Checks that need weights (ONNX vs PyTorch
outputs, sha256 of every weight file) run only with ``with_weights=True``.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from .io import PICKLE_SUFFIXES, DoctorInputError
from .result import FAIL, PASS, RUNTIME, STATIC, WARN, CheckResult, skipped
from .view import ModelView, local_view, remote_view

CHECKS = ("inspect", "tokenizer", "pooling", "quant", "serving", "diffusers", "onnx", "revision")
ALIASES = {"vllm": "serving", "quantization": "quant", "check-quant": "quant", "tokenizer-contract": "tokenizer",
           "normalize": "pooling", "normalization": "pooling", "sha256": "revision", "diffuser": "diffusers"}
DEFAULT_MAX_DOWNLOAD_MB = 2048


def parse_checks(spec: str | None) -> list[str] | None:
    """``"auto"``/empty -> None (auto-select); ``"all"`` -> every check; otherwise a validated list."""
    if not spec or spec.strip().lower() == "auto":
        return None
    out: list[str] = []
    for raw in spec.replace(" ", ",").split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name == "all":
            return list(CHECKS)
        name = ALIASES.get(name, name)
        if name not in CHECKS:
            raise DoctorInputError(f"unknown check {raw!r}; choose from {', '.join(CHECKS)}, auto, all")
        if name not in out:
            out.append(name)
    return out or None


def auto_checks(v: ModelView, expectations: bool, revision_given: bool) -> list[str]:
    from .diffusers_checks import _LORA_FILE
    from .quant_checks import _qc_sources, _tensor_signature

    names = set(v.files)
    out = ["inspect"]
    if "model_index.json" in names or (any(_LORA_FILE.search(n) for n in names) and "config.json" not in names):
        out.append("diffusers")
    else:
        if names & {"tokenizer.json", "tokenizer_config.json", "vocab.txt", "vocab.json", "spiece.model",
                    "tokenizer.model"}:
            out.append("tokenizer")
        tags = v.info.get("tags") or []
        if "modules.json" in names or expectations or v.info.get("library_name") == "sentence-transformers" \
                or "sentence-transformers" in tags:
            out.append("pooling")
        if _qc_sources(v) or v.gguf or (v.tensors and _tensor_signature(v.tensors)["quantized"]):
            out.append("quant")
        cfg = v.json_or_empty("config.json")
        archs = cfg.get("architectures") or [] if isinstance(cfg, dict) else []
        if "generation_config.json" in names or any(
                str(a).endswith(("ForCausalLM", "ForConditionalGeneration")) for a in archs):
            out.append("serving")
        if any(n.endswith(".onnx") for n in names):
            out.append("onnx")
    if v.remote or revision_given:
        out.append("revision")
    return out


# ------------------------------------------------------------------------------------------------- inspect


def inspect_view(v: ModelView) -> CheckResult:
    """``inspect`` for a Hub repository: listing, Hub parameter counts, pickle and remote-code warnings."""
    from .online import PICKLE_WEIGHTS, WEIGHT_SUFFIXES

    r = CheckResult(check="inspect-remote", kind=STATIC, target=v.target)
    names = list(v.files)
    weights = {n: s for n, s in v.files.items() if n.lower().endswith(WEIGHT_SUFFIXES)}
    st_files = [n for n in weights if n.endswith(".safetensors")]
    pickles = [n for n in weights if n.lower().endswith(PICKLE_WEIGHTS) and not n.startswith("openvino/")
               and not (n.endswith(".bin") and n[:-4] + ".xml" in v.files)]
    st_meta = v.info.get("safetensors") or {}
    r.metrics.update({
        "repo": v.repo, "revision": v.revision, "resolved_sha": v.sha,
        "gated": v.info.get("gated"), "private": v.info.get("private"),
        "files": len(names), "weight_files": {k: weights[k] for k in sorted(weights)},
        "safetensors_bytes": sum(s for n, s in weights.items() if n in st_files and isinstance(s, int)),
        "params": st_meta.get("total"), "dtype_params": st_meta.get("parameters"),
        "downloaded": v.fetched.get("downloaded", []), "downloaded_bytes": v.fetched.get("bytes", 0),
        "served_from_cache": v.fetched.get("cached", []), "header_bytes": v.fetched.get("header_bytes", 0),
        "skipped_downloads": v.fetched.get("skipped", {}),
        "info_from_cache": bool(v.info.get("_from_cache")),
    })
    if v.info.get("gated"):
        r.note(f"gated repository ({v.info.get('gated')}): file downloads need an accepted license and HF_TOKEN")
    if not weights:
        r.worsen(WARN, "no weight files in the repository listing")
    elif not st_files and pickles:
        r.worsen(WARN, f"only pickle-format weights ({pickles[:3]}): loading them can execute code; ask for "
                       "safetensors or load in a sandbox")
    elif pickles:
        r.note(f"pickle weights also present ({len(pickles)}); load the safetensors files (use_safetensors=True)")
    for name, why in v.fetched.get("skipped", {}).items():
        r.worsen(WARN, f"{name} not downloaded: {why}")
    try:
        cfg = v.json("config.json") or {}
    except DoctorInputError as exc:
        r.worsen(FAIL, str(exc))
        cfg = {}
    if not cfg and "config.json" not in v.files and "model_index.json" not in v.files:
        r.worsen(WARN, "no config.json in the repository")
    from .remote_checks import _CONFIG_KEYS

    r.metrics["config"] = {k: cfg.get(k) for k in _CONFIG_KEYS if isinstance(cfg, dict) and k in cfg}
    if isinstance(cfg, dict) and cfg.get("auto_map"):
        r.worsen(WARN, "remote-code model (config.auto_map): loading needs trust_remote_code=True and runs the "
                       "repository's Python code; review it and pin the revision")
    r.summary = (f"{v.repo}@{str(v.sha)[:12]}: {st_meta.get('total') or 'unknown'} params (Hub metadata), "
                 f"{len(weights)} weight file(s), {len(v.fetched.get('downloaded', []))} metadata file(s) read")
    return r


# ------------------------------------------------------------------------------------------------- onnx

_STRUCT_KEYS = ("model_type", "hidden_size", "num_hidden_layers", "num_attention_heads", "vocab_size",
                "max_position_embeddings", "type_vocab_size")


def check_onnx_static(v: ModelView) -> CheckResult:
    """ONNX export shipped next to the PyTorch weights: same config and tokenizer, loadable graph size."""
    r = CheckResult(check="check-onnx", kind=STATIC, target=v.target)
    graphs = sorted(n for n in v.files if n.endswith(".onnx"))
    if not graphs:
        return skipped("check-onnx", STATIC, "no .onnx graph in the repository", v.target)
    has_pt = any(n.endswith(".safetensors") or n.lower().endswith(PICKLE_SUFFIXES) for n in v.files
                 if "/" not in n)
    r.metrics.update({"graphs": graphs, "pytorch_weights": has_pt})
    if not has_pt:
        r.note("no PyTorch weights at the repository root: ONNX-only release, nothing to compare against")
    dirs = sorted({str(PurePosixPath(g).parent) if "/" in g else "" for g in graphs})
    for d in dirs:
        pre = f"{d}/" if d else ""
        for g in (x for x in graphs if x.startswith(pre) and "/" not in x[len(pre):]):
            size = v.files.get(g)
            ext = [n for n in v.files if n.startswith(g) and n != g] + [
                n for n in v.files if n.startswith(pre) and n.endswith((".onnx_data", ".onnx.data"))]
            if isinstance(size, int) and size >= 2 ** 31 and not ext:
                r.worsen(FAIL, f"{g} is {size} bytes, above the 2 GiB protobuf limit, without external data")
        if not d:
            continue
        for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            sub, root = f"{d}/{fname}", fname
            if sub not in v.files or root not in v.files:
                continue
            hs, hr = v.file_hash(sub), v.file_hash(root)
            if hs is None or hr is None or hs == hr:
                continue
            if fname == "config.json":
                a, b = v.json_or_empty(root), v.json_or_empty(sub)
                if isinstance(a, dict) and isinstance(b, dict) and a and b:
                    diff = {k: (a.get(k), b.get(k)) for k in _STRUCT_KEYS if k in a and k in b and a[k] != b[k]}
                    if diff:
                        r.worsen(FAIL, f"{sub} describes a different network than {root}: {diff}")
                    else:
                        r.note(f"{sub} differs from {root} in non-structural fields only")
                else:
                    r.worsen(WARN, f"{sub} differs from {root} (content not compared)")
            elif fname == "tokenizer.json":
                r.worsen(WARN, f"{sub} differs from {root}: the ONNX export tokenizes differently than the PyTorch "
                               "model unless both are equivalent")
            else:
                r.note(f"{sub} differs from {root}")
    variants = [g for g in graphs if any(t in PurePosixPath(g).name for t in ("quant", "int8", "qint", "uint8",
                                                                               "fp16", "O1", "O2", "O3", "O4"))]
    if variants:
        r.metrics["variants"] = variants
    r.summary = f"{len(graphs)} ONNX graph(s) in {len(dirs)} folder(s)"
    return r


def _primary_graph(files: dict[str, Any]) -> str | None:
    for cand in ("onnx/model.onnx", "model.onnx"):
        if cand in files:
            return cand
    graphs = sorted(n for n in files if n.endswith(".onnx"))
    return graphs[0] if graphs else None


def check_onnx_runtime(v: ModelView, trust_remote_code: bool) -> list[CheckResult]:
    from .bench import verify_onnx

    cfg = v.json_or_empty("config.json")
    archs = cfg.get("architectures") or [] if isinstance(cfg, dict) else []
    mode = "reranker" if any(str(a).endswith("ForSequenceClassification") for a in archs) else "embedder"
    graph = _primary_graph(v.files)
    try:
        return verify_onnx(v.root, str(v.root / graph) if graph else None, mode=mode, runs=5, warmup=1,
                           trust_remote_code=trust_remote_code)
    except ImportError as exc:
        return [skipped("verify-onnx", RUNTIME, f"the onnx extra is not installed: {exc}", v.target)]


# ------------------------------------------------------------------------------------------------- revision


def check_revision_remote(v: ModelView) -> CheckResult:
    from .online import is_commit
    from .static_checks import git_blob_sha1

    r = CheckResult(check="check-revision", kind=STATIC, target=v.target)
    pinned = is_commit(v.revision)
    r.metrics.update({"requested_revision": v.revision, "resolved_sha": v.sha, "pinned": pinned})
    if pinned and v.sha != v.revision:
        r.worsen(FAIL, f"requested commit {v.revision} but the Hub resolved {v.sha}")
    if not pinned:
        r.worsen(WARN, f"revision '{v.revision}' is a moving reference (resolved to {v.sha}); pin the commit sha so "
                       "the model cannot change under you")
    verified, bad = 0, []
    for name in v.fetched.get("downloaded", []):
        want = v.hashes.get(name)
        if not want or not want.startswith("git-sha1:"):
            continue
        got = git_blob_sha1(v.root / name)
        verified += 1
        if got != want.split(":", 1)[1]:
            bad.append(name)
    if bad:
        r.worsen(FAIL, f"{len(bad)} metadata file(s) do not match the Hub's git blob id: {bad[:5]}")
    weights = [n for n in v.files if n.lower().endswith((".safetensors", ".bin", ".gguf", ".onnx", ".pt", ".pth"))]
    no_hash = [n for n in weights if not str(v.hashes.get(n, "")).startswith("sha256:")]
    if no_hash:
        r.worsen(WARN, f"{len(no_hash)} weight file(s) have no LFS sha256 in the Hub listing: {no_hash[:3]}")
    r.metrics.update({"metadata_files_verified": verified, "weight_files_with_sha256": len(weights) - len(no_hash)})
    r.summary = (f"{v.revision} -> {str(v.sha)[:12]}; {verified} metadata file(s) match their git blob ids; "
                 f"{len(weights) - len(no_hash)}/{len(weights)} weight file(s) have a sha256 to pin")
    return r


def _download_weights(v: ModelView, max_mb: int, want_onnx: bool) -> tuple[Path | None, CheckResult | None]:
    """Download the safetensors (and ONNX) files of ``v`` into the Hugging Face cache, reusing what is there."""
    patterns = ["*.json", "*.txt", "*.model", "*.safetensors"] + (["*.onnx", "*.onnx_data"] if want_onnx else [])
    import fnmatch

    need = {n: s for n, s in v.files.items() if any(fnmatch.fnmatch(n, p) for p in patterns)}
    total = sum(s for s in need.values() if isinstance(s, int))
    if total > max_mb * 1024 * 1024:
        return None, skipped("with-weights", RUNTIME, f"weights are {total / 2**20:.0f} MiB, above "
                             f"--max-download-mb {max_mb}; nothing downloaded", v.target)
    try:
        import huggingface_hub
    except ImportError:
        return None, skipped("with-weights", RUNTIME, "--with-weights on a Hub repository needs huggingface_hub "
                             "(pip install huggingface_hub)", v.target)
    from . import __version__
    from .online import offline, user_agent

    if offline():
        return None, skipped("with-weights", RUNTIME, "network disabled: weights not downloaded", v.target)
    path = huggingface_hub.snapshot_download(str(v.repo), revision=str(v.sha), allow_patterns=patterns,
                                             library_name="thaki-model-doctor", library_version=__version__,
                                             user_agent=user_agent())
    return Path(path), None


# ------------------------------------------------------------------------------------------------- run


def run_doctor(target: str, revision: str | None = None, checks: list[str] | None = None,
               expected_pooling: str | None = None, expected_normalize: bool | None = None,
               expected_query_prefix: str | None = None, eval_max_length: int | None = None,
               max_model_len: int | None = None, with_weights: bool = False, trust_remote_code: bool = False,
               max_download_mb: int = DEFAULT_MAX_DOWNLOAD_MB, save_dir: str | Path | None = None) -> list[CheckResult]:
    from .online import HubError, is_repo_id

    local = Path(target)
    tmp: Path | None = None
    try:
        if local.exists():
            v = local_view(local)
        elif is_repo_id(target):
            tmp = Path(tempfile.mkdtemp(prefix="tmd-doctor-"))
            try:
                skip = frozenset({"tokenizer.json"}) if checks and not {"tokenizer", "onnx"} & set(checks) \
                    else frozenset()
                v = remote_view(target, revision or "main", tmp, skip=skip)
            except (HubError, ValueError, OSError) as exc:
                r = CheckResult(check="inspect-remote", kind=STATIC, target=f"hf://{target}@{revision or 'main'}")
                r.worsen(FAIL, str(exc))
                r.summary = "repository not readable"
                return [r]
        else:
            raise DoctorInputError(f"{target!r} is neither an existing path nor a Hugging Face repo id (org/name)")
        return _run_on_view(v, local if not v.remote else None, revision, checks, expected_pooling,
                            expected_normalize, expected_query_prefix, eval_max_length, max_model_len, with_weights,
                            trust_remote_code, max_download_mb, save_dir)
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


def _run_on_view(v: ModelView, local: Path | None, revision: str | None, checks: list[str] | None,
                 expected_pooling: str | None, expected_normalize: bool | None, expected_query_prefix: str | None,
                 eval_max_length: int | None, max_model_len: int | None, with_weights: bool,
                 trust_remote_code: bool, max_download_mb: int, save_dir: str | Path | None) -> list[CheckResult]:
    from . import static_checks as st
    from .diffusers_checks import check_diffusers
    from .quant_checks import check_quant_config
    from .remote_checks import _retarget
    from .serving_checks import check_serving

    expectations = bool(expected_pooling or expected_normalize is not None or expected_query_prefix)
    selected = checks or auto_checks(v, expectations, bool(revision))
    weights_dir: Path | None = local
    out: list[CheckResult] = []
    if with_weights and v.remote and ({"onnx", "revision", "inspect"} & set(selected)):
        weights_dir, why = _download_weights(v, max_download_mb, "onnx" in selected)
        if why:
            out.append(why)

    def fix(res: CheckResult) -> CheckResult:
        return _retarget(res, v.root, v.target) if v.remote else res

    for name in selected:
        try:
            if name == "inspect":
                out.append(inspect_view(v) if v.remote else st.inspect_model(local))  # type: ignore[arg-type]
                if v.remote and weights_dir is not None:
                    out.append(st.inspect_model(weights_dir))
            elif name == "tokenizer":
                out.append(fix(st.check_tokenizer(v.root, eval_max_length, listing=list(v.files))))
            elif name == "pooling":
                out.append(fix(st.check_pooling(v.root, expected_pooling, expected_normalize, expected_query_prefix)))
            elif name == "quant":
                out.append(check_quant_config(v))
            elif name == "serving":
                out.append(check_serving(v, max_model_len))
            elif name == "diffusers":
                out.append(check_diffusers(v))
            elif name == "onnx":
                out.append(check_onnx_static(v))
                if with_weights and weights_dir is not None:
                    out.extend(check_onnx_runtime(local_view(weights_dir, with_tensors=False), trust_remote_code))
            elif name == "revision":
                if v.remote:
                    out.append(check_revision_remote(v))
                    if with_weights and weights_dir is not None:
                        out.append(st.check_revision(weights_dir, v.sha, online_repo=v.repo))
                else:
                    out.append(st.check_revision(v.root, revision))
        except (DoctorInputError, OSError, ValueError) as exc:
            r = CheckResult(check=f"check-{name}", kind=STATIC, target=v.target)
            r.worsen(FAIL, str(exc))
            r.summary = "check could not read its input"
            out.append(r)
    if checks:
        for r in out:
            if r.status == PASS and not r.evidence and not r.summary:
                r.summary = "nothing to report"
    if save_dir and v.remote:
        dest = Path(save_dir)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(v.root, dest, dirs_exist_ok=True)
    return out
