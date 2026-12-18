"""Static checks: read config files and safetensors headers only. No tensor bodies, no pickle, no network."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .io import (
    DTYPE_BYTES,
    PICKLE_SUFFIXES,
    DoctorInputError,
    collect_tensors,
    read_json,
    read_json_if_exists,
    read_safetensors_header,
    safe_member,
    weight_files,
)
from .result import FAIL, PASS, STATIC, WARN, CheckResult

# ---------------------------------------------------------------------------------------------------- inspect


def inspect_model(path: str | Path) -> CheckResult:
    """Summarise a model directory (or one .safetensors file) from headers and configs."""
    p = Path(path)
    r = CheckResult(check="inspect", kind=STATIC, target=str(p))
    if not p.exists():
        r.worsen(FAIL, f"path does not exist: {p}")
        r.summary = "missing"
        return r
    try:
        files = weight_files(p)
    except DoctorInputError as exc:
        r.worsen(FAIL, str(exc))
        r.summary = "unreadable index"
        return r
    dtypes: Counter[str] = Counter()
    params = 0
    shards = []
    for wf in files:
        if not wf.is_file():
            r.worsen(FAIL, f"shard listed in the index is missing: {wf.name}")
            continue
        try:
            h = read_safetensors_header(wf)
        except DoctorInputError as exc:
            r.worsen(FAIL, str(exc))
            continue
        n = 0
        for info in h["tensors"].values():
            numel = math.prod(info["shape"])
            dtypes[info["dtype"]] += numel
            n += numel
        params += n
        shards.append({"file": wf.name, "tensors": len(h["tensors"]), "params": n, "bytes": h["file_bytes"],
                       "metadata": h["metadata"]})
    if not files:
        r.worsen(WARN, "no .safetensors weights found")
    if p.is_dir():
        pickles = sorted(f.name for f in p.iterdir() if f.suffix.lower() in PICKLE_SUFFIXES)
        if pickles:
            r.worsen(WARN, f"pickle-format files present and NOT loaded (can execute code on load): {pickles}")
        cfg = read_json_if_exists(p / "config.json") or {}
        r.metrics["config"] = {k: cfg.get(k) for k in (
            "model_type", "architectures", "hidden_size", "num_hidden_layers", "vocab_size",
            "max_position_embeddings", "torch_dtype", "dtype", "rope_theta", "quantization_config") if k in cfg}
        r.metrics["files"] = sorted(f.name for f in p.iterdir() if f.is_file() or f.is_symlink())
    r.metrics.update({"params": params, "dtype_params": dict(dtypes), "shards": shards,
                      "approx_weight_bytes": int(sum(dtypes[d] * DTYPE_BYTES[d] for d in dtypes))})
    r.summary = f"{params:,} params in {len(shards)} shard(s), dtypes {dict(dtypes) or '{}'}"
    return r


# ---------------------------------------------------------------------------------------------------- pooling

_POOL_FLAGS = {
    "pooling_mode_cls_token": "cls",
    "pooling_mode_mean_tokens": "mean",
    "pooling_mode_max_tokens": "max",
    "pooling_mode_lasttoken": "lasttoken",
    "pooling_mode_mean_sqrt_len_tokens": "mean_sqrt_len",
    "pooling_mode_weightedmean_tokens": "weightedmean",
}


def check_pooling(model_dir: str | Path, expected_pooling: str | None = None, expected_normalize: bool | None = None,
                  expected_query_prefix: str | None = None) -> CheckResult:
    """What will ``SentenceTransformer(model_dir)`` actually do, and does it match the model's contract?

    Without ``modules.json`` Sentence-Transformers builds Transformer + **mean** pooling and no Normalize, and adds no
    query prefix. A CLS-trained model loaded that way silently produces different embeddings.
    """
    d = Path(model_dir)
    r = CheckResult(check="check-pooling", kind=STATIC, target=str(d))
    detected: dict[str, Any] = {"pooling": None, "normalize": False, "prompts": {}, "source": None}
    modules = read_json_if_exists(d / "modules.json")
    order: list[str] = []
    if modules is None:
        detected.update(pooling="mean", source="sentence-transformers default (no modules.json)")
        r.worsen(WARN, "modules.json is missing: sentence-transformers falls back to mean pooling, no normalisation")
    elif not isinstance(modules, list):
        r.worsen(FAIL, "modules.json is not a list")
    else:
        detected["source"] = "modules.json"
        transformer_path = None
        for m in modules:
            typ = str(m.get("type", "")) if isinstance(m, dict) else ""
            leaf = typ.rsplit(".", 1)[-1]
            order.append(leaf)
            if leaf == "Transformer" and transformer_path is None:
                transformer_path = str(m.get("path", ""))
            if typ.endswith("Pooling"):
                try:
                    pdir = safe_member(d, str(m.get("path", ""))) if m.get("path") else d
                    pcfg_raw = read_json_if_exists(pdir / "config.json")
                except DoctorInputError as exc:
                    r.worsen(FAIL, str(exc))
                    continue
                if pcfg_raw is None:
                    r.worsen(FAIL, f"Pooling module config {m.get('path')}/config.json is missing: the pooling mode "
                                   "is undefined")
                pcfg = pcfg_raw if isinstance(pcfg_raw, dict) else {}
                modes = [v for k, v in _POOL_FLAGS.items() if pcfg.get(k)]
                if pcfg.get("pooling_mode") and not modes:
                    modes = [str(pcfg["pooling_mode"]).replace("_token", "").replace("_tokens", "")]
                detected["pooling"] = "+".join(modes) if modes else "unknown"
                if pcfg_raw is not None and not modes:
                    r.worsen(FAIL, "the Pooling config enables no pooling mode")
                elif len(modes) > 1:
                    r.worsen(WARN, f"the Pooling config concatenates {len(modes)} modes ({'+'.join(modes)}): the "
                                   f"embedding is {len(modes)}x the hidden size")
                dim = pcfg.get("word_embedding_dimension")
                detected["dimension"] = dim
                try:
                    tdir = safe_member(d, transformer_path) if transformer_path else d
                    hcfg = read_json_if_exists(tdir / "config.json") or {}
                except DoctorInputError:
                    hcfg = {}
                hidden = hcfg.get("hidden_size", hcfg.get("d_model")) if isinstance(hcfg, dict) else None
                if isinstance(dim, int) and isinstance(hidden, int) and dim != hidden and "Dense" not in order[:-1]:
                    r.worsen(FAIL, f"Pooling word_embedding_dimension {dim} != transformer hidden_size {hidden}")
            elif typ.endswith("Normalize"):
                detected["normalize"] = True
        detected["modules"] = order
        if detected["pooling"] is None:
            r.worsen(WARN, "modules.json has no Pooling module")
        if "Normalize" in order and "Pooling" in order and order.index("Normalize") < order.index("Pooling"):
            r.worsen(FAIL, "Normalize comes before Pooling in modules.json: the pooled embedding is not normalised")
        if "Normalize" in order and any(x == "Dense" for x in order[order.index("Normalize") + 1:]):
            r.worsen(WARN, "a Dense module follows Normalize: the final embedding is no longer unit-length")
    st_cfg = read_json_if_exists(d / "config_sentence_transformers.json") or {}
    prompts = st_cfg.get("prompts") or {}
    detected["prompts"] = prompts if isinstance(prompts, dict) else {}
    r.metrics["detected"] = detected
    r.metrics["expected"] = {"pooling": expected_pooling, "normalize": expected_normalize,
                             "query_prefix": expected_query_prefix}

    if expected_pooling and detected["pooling"] and detected["pooling"] != expected_pooling:
        r.worsen(FAIL, f"default load pools with '{detected['pooling']}' "
                       f"but the model contract is '{expected_pooling}'")
    if expected_normalize is not None and detected["normalize"] != expected_normalize:
        r.worsen(FAIL, f"default load normalize={detected['normalize']}, contract normalize={expected_normalize}")
    if expected_query_prefix and expected_query_prefix not in detected["prompts"].values():
        r.worsen(WARN, f"query prefix {expected_query_prefix!r} is not declared in config_sentence_transformers.json"
                       " prompts; every caller must add it by hand")
    r.summary = (f"default load: pooling={detected['pooling']}, normalize={detected['normalize']}, "
                 f"prompts={sorted(detected['prompts'])}")
    return r


# ---------------------------------------------------------------------------------------------------- tokenizer

_UNSET = 10 ** 12  # transformers uses int(1e30) as "no limit"


def check_tokenizer(model_dir: str | Path, eval_max_length: int | None = None,
                    listing: list[str] | None = None) -> CheckResult:
    """Compare every place a maximum sequence length is declared with the length the model was evaluated at.

    Runtimes disagree on which one they read (``tokenizer_config.model_max_length``, the sentence-transformers
    ``max_seq_length``, or a hard-coded value with no argument to change it), so a mismatch means two runtimes
    truncate the same text differently.
    """
    d = Path(model_dir)
    r = CheckResult(check="check-tokenizer", kind=STATIC, target=str(d))
    tok = read_json_if_exists(d / "tokenizer_config.json") or {}
    cfg = read_json_if_exists(d / "config.json") or {}
    stb = read_json_if_exists(d / "sentence_bert_config.json") or {}
    declared = {
        "tokenizer_config.model_max_length": tok.get("model_max_length"),
        "sentence_bert_config.max_seq_length": stb.get("max_seq_length"),
        "config.max_position_embeddings": cfg.get("max_position_embeddings"),
    }
    tj = d / "tokenizer.json"
    if tj.is_file():
        trunc = (read_json(tj) or {}).get("truncation")  # read again by _check_vocab; files are small and capped
        declared["tokenizer.json.truncation.max_length"] = trunc.get("max_length") if isinstance(trunc, dict) else None
    r.metrics["declared"] = declared
    r.metrics["eval_max_length"] = eval_max_length

    mml = declared["tokenizer_config.model_max_length"]
    if mml is None:
        r.worsen(WARN, "tokenizer_config.json has no model_max_length; runtimes will pick their own limit")
    elif isinstance(mml, (int, float)) and mml >= _UNSET:
        r.worsen(WARN, "model_max_length is the 'unset' sentinel; truncation length is undefined")
        mml = None
    mpe = declared["config.max_position_embeddings"]
    if isinstance(mml, int) and isinstance(mpe, int) and mml > mpe:
        r.worsen(FAIL, f"model_max_length {mml} exceeds max_position_embeddings {mpe}")
    elif isinstance(mml, int) and isinstance(mpe, int) and mpe - mml in (1, 2):
        r.note(f"max_position_embeddings {mpe} = model_max_length + {mpe - mml} (padding-offset models, OK)")

    if eval_max_length is not None:
        effective = {k: v for k, v in declared.items()
                     if k != "config.max_position_embeddings" and isinstance(v, int) and v < _UNSET}
        for k, v in effective.items():
            if v != eval_max_length:
                src = "tokenizer.json" if k.startswith("tokenizer.json") else k.split(".")[0] + ".json"
                r.worsen(FAIL, f"{k} = {v} but the model was evaluated at max_length {eval_max_length}; a runtime "
                               f"that reads {src} truncates differently")
        if not effective:
            r.worsen(WARN, f"no file declares a truncation length; nothing pins it to {eval_max_length}")
    _check_vocab(r, d, cfg, listing)
    vals = {v for k, v in declared.items() if k != "config.max_position_embeddings" and isinstance(v, int)
            and v < _UNSET}
    if len(vals) > 1:
        r.worsen(WARN, f"files disagree on the truncation length: {sorted(vals)}")
    r.summary = f"declared lengths {declared}, evaluated at {eval_max_length}"
    return r


_TOKENIZER_FILES = ("tokenizer.json", "vocab.txt", "vocab.json", "spiece.model", "tokenizer.model",
                    "sentencepiece.bpe.model", "tiktoken.model", "qwen.tiktoken")


def _check_vocab(r: CheckResult, d: Path, cfg: dict[str, Any], listing: list[str] | None) -> None:
    """Token ids the tokenizer can emit must index rows of the embedding matrix (``config.vocab_size``)."""
    if listing is not None and not set(listing) & set(_TOKENIZER_FILES):
        r.worsen(WARN, "no tokenizer vocabulary file (tokenizer.json, vocab.txt, spiece.model, ...): the model "
                       "cannot be used as released")
    tj = d / "tokenizer.json"
    vocab_size = cfg.get("vocab_size") if isinstance(cfg, dict) else None
    if not tj.is_file() or not isinstance(vocab_size, int):
        return
    tok = read_json(tj) or {}
    model = tok.get("model") if isinstance(tok, dict) else None
    vocab = model.get("vocab") if isinstance(model, dict) else None
    ids: list[int] = []
    if isinstance(vocab, dict):
        ids = [i for i in vocab.values() if isinstance(i, int)]
    elif isinstance(vocab, list):
        ids = [len(vocab) - 1] if vocab else []
    added = [t.get("id") for t in tok.get("added_tokens") or [] if isinstance(t, dict) and isinstance(t.get("id"), int)]
    max_id = max(ids + added) if ids or added else None
    r.metrics["vocab"] = {"config.vocab_size": vocab_size, "tokenizer_max_id": max_id,
                          "added_tokens": len(added)}
    if max_id is not None and max_id >= vocab_size:
        r.worsen(FAIL, f"tokenizer.json can emit token id {max_id} but config.vocab_size is {vocab_size}: those "
                       "tokens index past the embedding matrix (crash on GPU, garbage on some CPUs)")


# ---------------------------------------------------------------------------------------------------- lora

_LORA_SUFFIX = re.compile(
    r"\.(lora_A|lora_B|lora_embedding_A|lora_embedding_B|lora_magnitude_vector)(\.[A-Za-z0-9_]+)?(\.weight)?$")
_PEFT_PREFIXES = ("base_model.model.", "base_model.")


def _adapter_file(p: Path) -> Path:
    if p.is_file():
        return p
    for name in ("adapter_model.safetensors", "adapter.safetensors"):
        if (p / name).is_file():
            return p / name
    found = sorted(p.glob("*.safetensors"))
    if not found:
        raise DoctorInputError(f"no adapter safetensors file in {p}")
    return found[0]


def check_lora(adapter: str | Path, base: str | Path, min_match: float = 1.0) -> CheckResult:
    """Check that every adapter tensor targets a module that exists in the base model, with compatible shapes.

    Loaders match adapter keys to model parameters by name. Keys that match nothing are dropped (often with only a
    warning), and the model then answers exactly like the base model.
    """
    a, b = Path(adapter), Path(base)
    r = CheckResult(check="check-lora", kind=STATIC, target=f"{a} -> {b}")
    try:
        af = _adapter_file(a)
        akeys = read_safetensors_header(af)["tensors"]
        btab = collect_tensors(b)
    except (DoctorInputError, OSError) as exc:
        r.worsen(FAIL, str(exc))
        r.summary = "unreadable input"
        return r
    acfg = read_json_if_exists((a if a.is_dir() else a.parent) / "adapter_config.json") or {}

    modules: dict[str, dict[str, Any]] = {}
    other = []
    for k, info in akeys.items():
        m = _LORA_SUFFIX.search(k)
        if not m:
            other.append(k)
            continue
        mod = k[: m.start()]
        for pre in _PEFT_PREFIXES:
            if mod.startswith(pre):
                mod = mod[len(pre):]
                break
        modules.setdefault(mod, {})[m.group(1)] = info["shape"]
    matched, unmatched, shape_bad = [], [], []
    for mod, parts in sorted(modules.items()):
        w = btab.get(f"{mod}.weight")
        if w is None:
            unmatched.append(mod)
            continue
        matched.append(mod)
        ws = w["shape"]
        la, lb = parts.get("lora_A"), parts.get("lora_B")
        if (la and lb and len(ws) == 2 and len(la) == 2 and len(lb) == 2
                and (la[1] != ws[1] or lb[0] != ws[0] or la[0] != lb[1])):
            shape_bad.append(f"{mod}: A{la} B{lb} vs base {ws}")
    total = len(modules)
    ratio = len(matched) / total if total else 0.0
    r.metrics.update({"adapter_file": af.name, "lora_modules": total, "matched": len(matched),
                      "match_ratio": round(ratio, 6), "unmatched_sample": unmatched[:10],
                      "non_lora_tensors": other[:10], "shape_mismatch": shape_bad[:10],
                      "adapter_config_target_modules": acfg.get("target_modules")})
    if total == 0:
        r.worsen(FAIL, "no LoRA tensors found in the adapter")
    elif ratio < min_match:
        r.worsen(FAIL, f"only {len(matched)}/{total} adapter modules match a base parameter name "
                       f"(required {min_match:.0%}); unmatched modules are silently ignored at load time")
        hint = _prefix_hint(unmatched, set(btab))
        if hint:
            r.metrics["prefix_hint"] = hint
            r.note(f"likely prefix mismatch: adapter '{hint['adapter_prefix']}' vs base '{hint['base_prefix']}' "
                   f"({hint['would_match']}/{len(unmatched)} unmatched modules match after rewriting)")
    if shape_bad:
        r.worsen(FAIL, f"{len(shape_bad)} module(s) have LoRA shapes incompatible with the base weight")
    tm = acfg.get("target_modules")
    if isinstance(tm, list) and tm:
        leaves = {k.rsplit(".", 2)[-2] for k in btab if k.endswith(".weight") and k.count(".") >= 1}
        missing = [t for t in tm if t not in leaves]
        if missing:
            r.worsen(WARN, f"adapter_config target_modules not found as base module names: {missing}")
    if other:
        r.note(f"{len(other)} non-LoRA tensor(s) in the adapter (e.g. modules_to_save): {other[:5]}")
    r.summary = f"{len(matched)}/{total} adapter modules match the base model"
    return r


def _prefix_hint(unmatched: list[str], base_keys: set[str]) -> dict[str, Any] | None:
    """Find a single prefix rewrite that makes the most unmatched adapter modules resolve."""
    best: dict[str, Any] | None = None
    candidates: Counter[tuple[str, str]] = Counter()
    base_mods = {k[: -len(".weight")] for k in base_keys if k.endswith(".weight")}
    for mod in unmatched[:200]:
        parts = mod.split(".")
        for i in range(len(parts)):
            suffix = ".".join(parts[i:])
            for bm in base_mods:
                if bm.endswith("." + suffix) or bm == suffix:
                    candidates[(".".join(parts[:i]), bm[: len(bm) - len(suffix)].rstrip("."))] += 1
            if candidates:
                break
    for (apre, bpre), _ in candidates.most_common(5):
        def rewrite(m: str, apre: str = apre, bpre: str = bpre) -> str:
            rest = m[len(apre):].lstrip(".") if apre and m.startswith(apre) else m
            return f"{bpre}.{rest}" if bpre else rest
        n = sum(1 for m in unmatched if rewrite(m) in base_mods)
        if n and (best is None or n > best["would_match"]):
            best = {"adapter_prefix": apre, "base_prefix": bpre, "would_match": n}
    return best


# ---------------------------------------------------------------------------------------------------- revision

_HEX40 = re.compile(r"^[0-9a-f]{40}$")


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def git_blob_sha1(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    """The git object id of a file's content: ``sha1(b"blob <size>\\0" + content)``."""
    h = hashlib.sha1(usedforsecurity=False)
    h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _digest(path: Path, want: str) -> tuple[str, str]:
    """Return ``(expected hex, actual hex)``; ``want`` is a bare sha256 or ``sha256:``/``git-sha1:`` prefixed."""
    algo, _, hexval = str(want).lower().rpartition(":")
    if algo == "git-sha1":
        return hexval, git_blob_sha1(path)
    return hexval, sha256_file(path)


def _local_revision(d: Path) -> tuple[str | None, str]:
    rp = d.resolve()
    if rp.parent.name == "snapshots" and _HEX40.match(rp.name):
        return rp.name, "hugging face cache snapshot directory name"
    meta_dir = d / ".cache" / "huggingface" / "download"
    if meta_dir.is_dir():
        commits = set()
        for m in meta_dir.glob("*.metadata"):
            first = m.read_text(encoding="utf-8", errors="replace").splitlines()[:1]
            if first and _HEX40.match(first[0].strip()):
                commits.add(first[0].strip())
        if len(commits) == 1:
            return commits.pop(), "huggingface_hub local_dir download metadata"
        if len(commits) > 1:
            return "MIXED:" + ",".join(sorted(commits)), "huggingface_hub local_dir download metadata"
    return None, "not recorded"


def check_revision(model_dir: str | Path, expected_revision: str | None = None,
                   manifest: str | Path | None = None, online_repo: str | None = None) -> CheckResult:
    """Compare the revision a manifest or registry pins with what is actually on disk.

    ``manifest`` is JSON: ``{"revision": "<sha>", "files": {"<relative path>": "<sha256>", ...}}``. File hashes are
    streamed (constant memory). ``online_repo`` queries the Hugging Face API for the expected revision's LFS
    sha256 values (and git blob ids for small files) and verifies the files that exist locally; it is off unless
    requested.
    """
    d = Path(model_dir)
    r = CheckResult(check="check-revision", kind=STATIC, target=str(d))
    files: dict[str, str] = {}
    if manifest is not None:
        man = read_json(Path(manifest))
        if not isinstance(man, dict):
            r.worsen(FAIL, "manifest is not a JSON object")
            return r
        expected_revision = expected_revision or man.get("revision")
        files = man.get("files") or {}
    if online_repo:
        if not expected_revision:
            r.worsen(FAIL, "--online needs an expected revision")
            return r
        from .online import hub_file_hashes

        remote = hub_file_hashes(online_repo, expected_revision)
        present = {k: v for k, v in remote.items() if k not in files and (d / k).is_file()}
        r.note(f"Hub lists {len(remote)} file(s) at {expected_revision[:12]}; {len(present)} of them exist locally "
               "and are verified (files you did not download are not required)")
        if not present and not files:
            r.worsen(FAIL, f"none of the {len(remote)} files listed on the Hub exist in {d}")
        files = {**present, **files}
    local, how = _local_revision(d)
    r.metrics.update({"expected_revision": expected_revision, "local_revision": local, "local_revision_source": how})
    if expected_revision:
        if local is None:
            r.worsen(WARN, "local revision is not recorded; only file hashes can prove which weights these are")
        elif local.startswith("MIXED:"):
            r.worsen(FAIL, f"files in this directory come from different commits: {local[6:]}")
        elif not (local.startswith(expected_revision) or expected_revision.startswith(local)):
            r.worsen(FAIL, f"local revision {local[:12]} != expected {expected_revision[:12]}")
    checked, bad, missing = 0, [], []
    for rel, want in files.items():
        try:
            fp = safe_member(d, rel)
        except DoctorInputError as exc:
            r.worsen(FAIL, str(exc))
            continue
        if not fp.is_file():
            missing.append(rel)
            continue
        exp, got = _digest(fp, str(want))
        checked += 1
        if got != exp:
            bad.append({"file": rel, "expected": exp[:16], "actual": got[:16]})
    r.metrics.update({"files_checked": checked, "hash_mismatch": bad, "missing": missing})
    if bad:
        r.worsen(FAIL, f"{len(bad)} file(s) differ from the pinned hash")
    if missing:
        r.worsen(FAIL, f"{len(missing)} pinned file(s) missing locally: {missing[:5]}")
    if not expected_revision and not files:
        r.worsen(WARN, "nothing to compare against: pass --expected-revision or --manifest")
    if r.status == PASS:
        r.summary = f"revision {str(expected_revision)[:12]} matches; {checked} file hash(es) verified"
    else:
        r.summary = f"local={str(local)[:12]} expected={str(expected_revision)[:12]}, {len(bad)} hash mismatch(es)"
    return r
