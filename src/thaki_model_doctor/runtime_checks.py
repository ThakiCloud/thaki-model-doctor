"""Runtime checks: compare actual outputs or tensors produced by a model. Inputs are files the user dumped from
their own runtime (vectors, scores, buffers), or a live ``torch.nn.Module`` for the buffer check."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .io import DoctorInputError, collect_tensors, read_json_if_exists
from .numeric import all_finite, cosine, load_score_groups, load_vectors, spearman
from .result import FAIL, PASS, RUNTIME, STATIC, WARN, CheckResult, skipped

# ---------------------------------------------------------------------------------------------------- parity

DEFAULT_MIN_COS = 0.999
DEFAULT_MAX_LOGIT_DIFF = 0.05


def check_onnx_parity(ref: str | Path, cand: str | Path, mode: str = "embedder", min_cos: float = DEFAULT_MIN_COS,
                      max_logit_diff: float = DEFAULT_MAX_LOGIT_DIFF) -> CheckResult:
    """Compare two output files produced from the same inputs (e.g. PyTorch vs ONNX Runtime).

    ``embedder``: row-wise cosine, gate on the minimum. ``reranker``: element-wise absolute logit difference, gate on
    the maximum. Row order must match.
    """
    r = CheckResult(check="check-onnx-parity", kind=RUNTIME, target=f"{ref} vs {cand}")
    try:
        a, b = load_vectors(Path(ref)), load_vectors(Path(cand))
    except ImportError as exc:
        return skipped(r.check, RUNTIME, f"optional dependency missing for this file type: {exc}", r.target)
    except (DoctorInputError, OSError, ValueError) as exc:
        r.worsen(FAIL, str(exc))
        return r
    return compare_outputs(r, a, b, mode, min_cos, max_logit_diff)


def compare_outputs(r: CheckResult, a: list[list[float]], b: list[list[float]], mode: str, min_cos: float,
                    max_logit_diff: float) -> CheckResult:
    """Parity gate on two in-memory matrices (rows = items). Shared by file and live ONNX comparisons."""
    r.metrics.update({"rows": len(a), "mode": mode})
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b, strict=False)):
        r.worsen(FAIL, f"shape mismatch: {len(a)}x{len(a[0]) if a else 0} vs {len(b)}x{len(b[0]) if b else 0}")
        r.summary = "shape mismatch"
        return r
    if not a:
        r.worsen(FAIL, "no rows to compare")
        return r
    if not (all_finite(a) and all_finite(b)):
        r.worsen(FAIL, "non-finite values (NaN/Inf) in the outputs")
        r.summary = "non-finite outputs"
        return r
    if mode == "embedder":
        coss = [cosine(x, y) for x, y in zip(a, b, strict=True)]
        worst_i = min(range(len(coss)), key=coss.__getitem__)
        r.metrics.update({"min_cosine": coss[worst_i], "mean_cosine": sum(coss) / len(coss), "argmin_row": worst_i,
                          "gate_min_cosine": min_cos, "dim": len(a[0])})
        if coss[worst_i] < min_cos:
            r.worsen(FAIL, f"min cosine {coss[worst_i]:.6f} at row {worst_i} < {min_cos}")
        r.summary = f"min cosine {coss[worst_i]:.7f} over {len(coss)} rows (gate >= {min_cos})"
    elif mode == "reranker":
        diffs = [abs(x - y) for ra, rb in zip(a, b, strict=True) for x, y in zip(ra, rb, strict=True)]
        mx = max(diffs)
        r.metrics.update({"max_abs_logit_diff": mx, "mean_abs_logit_diff": sum(diffs) / len(diffs),
                          "gate_max_abs_logit_diff": max_logit_diff})
        if len(diffs) >= 2:
            r.metrics["spearman"] = spearman([v for row in a for v in row], [v for row in b for v in row])
        if mx > max_logit_diff:
            r.worsen(FAIL, f"max |logit diff| {mx:.6g} > {max_logit_diff}")
        r.summary = f"max |logit diff| {mx:.3g} over {len(diffs)} scores (gate <= {max_logit_diff})"
    else:
        raise ValueError("mode must be 'embedder' or 'reranker'")
    return r


# ---------------------------------------------------------------------------------------------------- quant

DEFAULT_MIN_SPEARMAN = 0.98
DEFAULT_FAIL_SPEARMAN = 0.95


def check_quant(ref: str | Path, quant: str | Path, min_spearman: float = DEFAULT_MIN_SPEARMAN,
                fail_below: float = DEFAULT_FAIL_SPEARMAN) -> CheckResult:
    """Rank fidelity of a quantised model: Spearman correlation of its scores against the reference, per group.

    Groups are e.g. one query's candidate list (JSON object ``{group: [scores]}``); a flat file is one group. The
    gate uses the worst group: ``>= min_spearman`` pass, ``>= fail_below`` warn, otherwise fail.
    """
    r = CheckResult(check="check-quant", kind=RUNTIME, target=f"{ref} vs {quant}")
    try:
        ga, gb = load_score_groups(Path(ref)), load_score_groups(Path(quant))
    except ImportError as exc:
        return skipped(r.check, RUNTIME, f"optional dependency missing for this file type: {exc}", r.target)
    except (DoctorInputError, OSError, ValueError) as exc:
        r.worsen(FAIL, str(exc))
        return r
    if set(ga) != set(gb):
        r.worsen(FAIL, f"group ids differ: only-ref={sorted(set(ga) - set(gb))[:5]} "
                       f"only-quant={sorted(set(gb) - set(ga))[:5]}")
        return r
    per: dict[str, float] = {}
    top1 = 0
    for g in ga:
        if len(ga[g]) != len(gb[g]):
            r.worsen(FAIL, f"group {g!r}: {len(ga[g])} vs {len(gb[g])} scores")
            continue
        if len(ga[g]) < 2:
            continue
        rho = spearman(ga[g], gb[g])
        if math.isnan(rho):
            r.worsen(WARN, f"group {g!r}: constant scores, Spearman undefined")
            continue
        per[g] = rho
        top1 += int(max(range(len(ga[g])), key=ga[g].__getitem__) == max(range(len(gb[g])), key=gb[g].__getitem__))
    if not per:
        r.worsen(FAIL, "no comparable groups")
        return r
    worst_g = min(per, key=per.__getitem__)
    mn, mean = per[worst_g], sum(per.values()) / len(per)
    r.metrics.update({"groups": len(per), "min_spearman": mn, "mean_spearman": mean, "worst_group": worst_g,
                      "top1_agreement": top1 / len(per), "gate_pass": min_spearman, "gate_fail": fail_below})
    if mn < fail_below:
        r.worsen(FAIL, f"min Spearman {mn:.4f} (group {worst_g!r}) < {fail_below}")
    elif mn < min_spearman:
        r.worsen(WARN, f"min Spearman {mn:.4f} (group {worst_g!r}) between {fail_below} and {min_spearman}")
    r.summary = f"min Spearman {mn:.4f}, mean {mean:.4f} over {len(per)} group(s)"
    return r


# ---------------------------------------------------------------------------------------------------- buffers


def _check_buffer_arrays(bufs: dict[str, Any], rope: dict[str, dict[str, float]], r: CheckResult) -> None:
    """Core buffer checks on numpy arrays. ``rope`` maps a module prefix to ``{"base", "dim"}`` when known."""
    import numpy as np

    checked = 0
    for name, arr in sorted(bufs.items()):
        x = np.asarray(arr, dtype=np.float64)
        leaf = name.rsplit(".", 1)[-1]
        prefix = name[: -len(leaf)].rstrip(".")
        if leaf == "position_ids":
            checked += 1
            flat = x.reshape(-1)
            if not np.array_equal(flat, np.arange(flat.size)):
                r.worsen(FAIL, f"{name}: not arange({flat.size}) (first values {flat[:4].tolist()})")
            continue
        if not np.all(np.isfinite(x)):
            checked += 1
            r.worsen(FAIL, f"{name}: contains NaN/Inf (uninitialised memory?)")
            continue
        if leaf in ("inv_freq", "original_inv_freq"):
            checked += 1
            flat = x.reshape(-1)
            spec = rope.get(prefix) or rope.get("*")
            if spec:
                dim, base = int(spec["dim"]), float(spec["base"])
                ref = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
                if ref.shape != flat.shape or not np.allclose(flat, ref, rtol=1e-4, atol=1e-7):
                    r.worsen(FAIL, f"{name}: differs from 1/base^(2i/dim) with base={base}, dim={dim}")
                continue
            if flat.size == 0 or np.any(flat <= 0) or np.any(np.diff(flat) > 1e-12):
                r.worsen(FAIL, f"{name}: not positive and non-increasing (first values {flat[:4].tolist()})")
            elif not math.isclose(float(flat[0]), 1.0, rel_tol=1e-3):
                r.worsen(WARN, f"{name}: first frequency {float(flat[0]):.4g} != 1 (rope scaling, or wrong values)")
            continue
        if leaf in ("cos_cached", "sin_cached", "_cos_cached", "_sin_cached"):
            checked += 1
            row0 = x.reshape(-1, x.shape[-1])[0] if x.ndim else x
            want = 1.0 if "cos" in leaf else 0.0
            if np.any(np.abs(x) > 1.0 + 1e-3) or not np.allclose(row0, want, atol=1e-3):
                r.worsen(FAIL, f"{name}: position 0 is not {want} or values exceed [-1, 1]")
            continue
        if np.issubdtype(np.asarray(arr).dtype, np.floating) and x.size and np.max(np.abs(x)) > 1e8:
            checked += 1
            r.worsen(WARN, f"{name}: magnitude {float(np.max(np.abs(x))):.3g} looks like uninitialised memory")
    r.metrics["buffers_checked"] = checked
    r.metrics["buffers_seen"] = sorted(bufs)


def nonpersistent_buffers(model: Any) -> dict[str, Any]:
    """``{name: numpy array}`` for every buffer of ``model`` that is not in its ``state_dict`` (persistent=False)."""
    persistent = set(model.state_dict().keys())
    out = {}
    for name, buf in model.named_buffers():
        if name not in persistent:
            out[name] = buf.detach().float().cpu().numpy()
    return out


def rope_specs_from_module(model: Any) -> dict[str, dict[str, float]]:
    """Read ``base``/``dim`` (or ``rope_theta``) attributes from rotary modules, when they expose them."""
    specs = {}
    for mname, mod in model.named_modules():
        base = getattr(mod, "base", None) or getattr(mod, "rope_theta", None)
        dim = getattr(mod, "dim", None)
        if not (isinstance(base, (int, float)) and isinstance(dim, int)):
            base, dim = _rope_from_config(mod)
        if isinstance(base, (int, float)) and isinstance(dim, int) and dim > 0:
            specs[mname] = {"base": float(base), "dim": dim}
    return specs


def _rope_from_config(mod: Any) -> tuple[float | None, int | None]:
    """transformers rotary modules keep ``config`` and ``rope_type`` instead of ``base``/``dim``. Only the default
    (unscaled) RoPE has the closed form 1/base^(2i/dim); scaled variants return ``(None, None)``."""
    cfg = getattr(mod, "config", None)
    if cfg is None or not hasattr(mod, "inv_freq") or getattr(mod, "rope_type", "default") != "default":
        return None, None
    params = getattr(cfg, "rope_parameters", None) or {}
    base = (params.get("rope_theta") if isinstance(params, dict) else None) or getattr(cfg, "rope_theta", None)
    head = getattr(cfg, "head_dim", None)
    if not isinstance(head, int):
        hidden, heads = getattr(cfg, "hidden_size", None), getattr(cfg, "num_attention_heads", None)
        head = hidden // heads if isinstance(hidden, int) and isinstance(heads, int) and heads else None
    factor = (params.get("partial_rotary_factor") if isinstance(params, dict) else None) or getattr(
        cfg, "partial_rotary_factor", 1.0)
    if not isinstance(head, int) or not isinstance(base, (int, float)):
        return None, None
    return float(base), int(head * float(factor))


def check_buffers_module(model: Any) -> CheckResult:
    """Check non-persistent buffers of a loaded ``torch.nn.Module`` (position ids, rotary tables).

    Meta-device loading only materialises tensors present in the checkpoint. Buffers registered with
    ``persistent=False`` are not, so a loader that does not re-run their initialisation leaves arbitrary memory in
    them and the model runs but produces wrong outputs.
    """
    r = CheckResult(check="check-buffers", kind=RUNTIME, target=type(model).__name__)
    try:
        import numpy  # noqa: F401
    except ImportError:
        return skipped(r.check, RUNTIME, "numpy is required for the buffer check", r.target)
    bufs = nonpersistent_buffers(model)
    _check_buffer_arrays(bufs, rope_specs_from_module(model), r)
    r.summary = f"{r.metrics['buffers_checked']} of {len(bufs)} non-persistent buffer(s) checked"
    return r


def check_buffers_file(npz: str | Path, rope_base: float | None = None, rope_dim: int | None = None) -> CheckResult:
    """Same checks on buffers dumped to ``.npz`` (see :func:`dump_nonpersistent_buffers`)."""
    r = CheckResult(check="check-buffers", kind=RUNTIME, target=str(npz))
    try:
        import numpy as np
    except ImportError:
        return skipped(r.check, RUNTIME, "numpy is required to read .npz buffer dumps", r.target)
    with np.load(Path(npz), allow_pickle=False) as data:
        bufs = {k: data[k] for k in data.files}
    rope = {"*": {"base": rope_base, "dim": rope_dim}} if rope_base and rope_dim else {}
    _check_buffer_arrays(bufs, rope, r)
    r.summary = f"{r.metrics['buffers_checked']} of {len(bufs)} buffer(s) checked"
    return r


def dump_nonpersistent_buffers(model: Any, path: str | Path) -> int:
    """Write the non-persistent buffers of ``model`` to ``path`` (.npz). Returns how many were written."""
    import numpy as np

    bufs = nonpersistent_buffers(model)
    np.savez(Path(path), **bufs)
    return len(bufs)


def static_buffer_hint(model_dir: str | Path) -> CheckResult:
    """Static warning: does this checkpoint rely on buffers it does not store?

    True for rotary models whose ``inv_freq``/``position_ids`` are not in the weights. That is normal, but such models
    are exactly the ones that break when a loader skips re-initialising non-persistent buffers, so a runtime check
    is recommended. This never fails.
    """
    d = Path(model_dir)
    r = CheckResult(check="check-buffers", kind=STATIC, target=str(d))
    cfg = read_json_if_exists(d / "config.json") or {}
    try:
        names = set(collect_tensors(d))
    except (DoctorInputError, OSError) as exc:
        r.worsen(WARN, f"could not read weights: {exc}")
        return r
    rotary = (any(k in cfg for k in ("rope_theta", "rotary_emb_base", "rope_scaling"))
              or cfg.get("position_embedding_type") in ("rope", "rotary"))
    stored = sorted(n for n in names if n.endswith(("inv_freq", "position_ids", "cos_cached", "sin_cached")))
    r.metrics.update({"rotary_config": rotary, "remote_code": bool(cfg.get("auto_map")), "stored_buffers": stored})
    if rotary and not any(n.endswith("inv_freq") for n in stored):
        r.worsen(WARN, "rotary model without inv_freq in the checkpoint: its tables are rebuilt at load time; "
                       "verify with the runtime buffer check (meta-device loaders can skip this)")
    if cfg.get("auto_map"):
        r.note("remote-code model: buffer initialisation depends on the repository's own modeling code")
    r.summary = "static hint only; run the runtime check on a loaded model to verify buffer values"
    if r.status == PASS:
        r.note("no rotary configuration detected")
    return r


# ---------------------------------------------------------------------------------------------------- tokenizer


def tokenizer_encoder(tok: Any) -> Any:
    """Return an object with ``encode``/``encode_batch`` for a ``tokenizers.Tokenizer``.

    ``tokenizers`` < 1.0 encodes with the ``Tokenizer`` itself. From 1.0 the ``Tokenizer`` is a builder and
    ``compile()`` returns the encoder. Both are supported.
    """
    if hasattr(tok, "encode"):
        return tok
    return tok.compile()


def tokenizer_truncation_length(tok: Any) -> int | None:
    """``max_length`` of the truncation stored in a ``tokenizers.Tokenizer`` (dict before 1.0, object from 1.0)."""
    t = getattr(tok, "truncation", None)
    if t is None:
        return None
    v = t.get("max_length") if isinstance(t, dict) else getattr(t, "max_length", None)
    return int(v) if isinstance(v, int) else None


def check_tokenizer_runtime(model_dir: str | Path, eval_max_length: int | None = None,
                            probe_words: int = 8192) -> CheckResult:
    """Encode an over-long text with ``tokenizer.json`` exactly as stored and measure the length it produces.

    Runtimes that use the ``tokenizers`` library directly (ONNX pipelines, Rust/TEI servers) get no length argument
    from transformers: whatever truncation ``tokenizer.json`` carries is what they apply. This checks that length
    against the evaluated length and the model's position table.
    """
    d = Path(model_dir)
    r = CheckResult(check="check-tokenizer-runtime", kind=RUNTIME, target=str(d))
    tj = d / "tokenizer.json" if d.is_dir() else d
    if not tj.is_file():
        return skipped(r.check, RUNTIME, "no tokenizer.json to load", r.target)
    try:
        import tokenizers
        from tokenizers import Tokenizer
    except ImportError:
        return skipped(r.check, RUNTIME, "the 'tokenizers' package is required (pip install tokenizers)", r.target)
    text = " ".join(["hello", "world"] * (probe_words // 2))
    try:  # tokenizers >= 1.0 parses lazily: errors can surface in compile() or encode()
        tok = Tokenizer.from_file(str(tj))
        declared = tokenizer_truncation_length(tok)
        n = len(tokenizer_encoder(tok).encode(text).ids)
    except Exception as exc:  # the Rust core raises its own exception types
        r.worsen(FAIL, f"tokenizer.json does not load with tokenizers {tokenizers.__version__}: {exc}")
        r.summary = "tokenizer.json does not load"
        return r
    cfg = read_json_if_exists(d / "config.json") if d.is_dir() else None
    mpe = (cfg or {}).get("max_position_embeddings")
    r.metrics.update({"tokenizers_version": tokenizers.__version__, "stored_truncation": declared,
                      "encoded_length_of_probe": n, "probe_words": probe_words, "eval_max_length": eval_max_length,
                      "max_position_embeddings": mpe})
    truncates = declared is not None and n <= declared
    if not truncates:
        r.worsen(WARN, f"tokenizer.json applies no truncation: a {probe_words}-word input encodes to {n} tokens; "
                       "runtimes that use the tokenizers library directly must truncate on their own")
    if truncates and eval_max_length is not None and n != eval_max_length:
        r.worsen(FAIL, f"tokenizer.json truncates to {n} tokens but the model was evaluated at {eval_max_length}")
    if truncates and isinstance(mpe, int) and n > mpe:
        r.worsen(FAIL, f"tokenizer.json truncates to {n} tokens, more than max_position_embeddings {mpe}")
    r.summary = (f"tokenizers {tokenizers.__version__}: stored truncation {declared}, "
                 f"probe encodes to {n} tokens (eval {eval_max_length})")
    return r
