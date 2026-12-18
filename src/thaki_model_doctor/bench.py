"""``verify-onnx``: load a local model in PyTorch, run the same batch through ONNX Runtime, compare the outputs, and
measure CPU latency and memory for both.

This is the only part of the package that loads model weights. It refuses to:

- load pickle-format weights (only ``*.safetensors`` with ``use_safetensors=True``),
- run repository code (``auto_map`` models are skipped unless ``--trust-remote-code`` is given explicitly),
- load more parameters than ``max_params`` (counted from the safetensors headers before anything is loaded).

Needs the ``onnx`` extra: ``pip install "thaki-model-doctor[onnx]"`` (torch, transformers, onnx, onnxruntime).
"""

from __future__ import annotations

import inspect
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .io import DoctorInputError, collect_tensors, read_json_if_exists
from .result import FAIL, PASS, RUNTIME, WARN, CheckResult, skipped
from .runtime_checks import DEFAULT_MAX_LOGIT_DIFF, DEFAULT_MIN_COS, compare_outputs
from .static_checks import check_pooling

DEFAULT_MAX_PARAMS = 1_000_000_000

DEFAULT_TEXTS = [
    "What is the capital of France?",
    "Paris is the capital and most populous city of France.",
    "A short query",
    "Model releases fail quietly when the tokenizer truncates at a different length than the one evaluated.",
    "Le modèle doit produire les mêmes vecteurs dans les deux environnements d'exécution.",
    "모델은 두 런타임에서 같은 벡터를 내야 한다.",
    " ".join(["long input"] * 200),
    "",
]
DEFAULT_PAIRS = [
    ("what is the capital of france", "Paris is the capital and most populous city of France."),
    ("what is the capital of france", "Berlin is the capital of Germany."),
    ("how do I pin a model revision", "Pass revision=<commit sha> to from_pretrained to load an exact snapshot."),
    ("how do I pin a model revision", "Bananas are rich in potassium."),
    ("onnx parity", " ".join(["unrelated filler text"] * 120)),
    ("", "empty query"),
]


def _rss_peak_mb() -> float:
    """Peak resident set size of this process so far, in MiB (ru_maxrss is bytes on macOS, KiB on Linux)."""
    import resource  # POSIX only

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024, 1)


def _latency(fn: Any, runs: int, warmup: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    p95 = times[min(len(times) - 1, max(0, round(0.95 * len(times)) - 1))]
    return {"p50_ms": round(statistics.median(times), 3), "p95_ms": round(p95, 3),
            "mean_ms": round(statistics.fmean(times), 3), "min_ms": round(times[0], 3), "runs": runs}


def _pool(hidden: Any, mask: Any, how: str) -> Any:
    """Pool a (batch, seq, dim) numpy array with the attention mask, the way sentence-transformers does."""
    import numpy as np

    h = np.asarray(hidden, dtype=np.float64)
    m = np.asarray(mask, dtype=np.float64)[..., None]
    if how == "cls":
        return h[:, 0]
    if how == "max":
        return np.where(m > 0, h, -1e9).max(axis=1)
    if how == "lasttoken":
        last = np.asarray(mask).sum(axis=1).astype(int) - 1
        return h[np.arange(h.shape[0]), np.clip(last, 0, None)]
    summed = (h * m).sum(axis=1)
    counts = np.clip(m.sum(axis=1), 1e-9, None)
    if how == "mean_sqrt_len":
        return summed / np.sqrt(counts)
    return summed / counts


def _read_inputs(path: str | Path | None, mode: str) -> list[Any]:
    if path is None:
        return list(DEFAULT_PAIRS if mode == "reranker" else DEFAULT_TEXTS)
    lines = [ln.rstrip("\n") for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if ln.strip()]
    if not lines:
        raise DoctorInputError(f"{path}: no input lines")
    if mode == "reranker":
        pairs = []
        for i, ln in enumerate(lines, 1):
            if "\t" not in ln:
                raise DoctorInputError(f"{path}:{i}: reranker inputs are 'query<TAB>document' lines")
            q, doc = ln.split("\t", 1)
            pairs.append((q, doc))
        return pairs
    return lines


def _export(model: Any, names: list[str], feeds: dict[str, Any], out: Path, opset: int) -> str:
    """Export with the TorchScript exporter when available, else the dynamo exporter. Returns which one ran."""
    import torch

    class Wrapper(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, *args: Any) -> Any:
            o = self.m(**dict(zip(names, args, strict=True)))
            return o.logits if hasattr(o, "logits") else o.last_hidden_state

    args = tuple(feeds[n] for n in names)
    axes = {n: {0: "batch", 1: "seq"} for n in names}
    axes["output"] = {0: "batch"}
    kw: dict[str, Any] = {"input_names": names, "output_names": ["output"], "dynamic_axes": axes,
                          "opset_version": opset, "do_constant_folding": True}
    has_dynamo = "dynamo" in inspect.signature(torch.onnx.export).parameters
    errors = []
    for dynamo in ((False, True) if has_dynamo else (None,)):
        try:
            extra = {} if dynamo is None else {"dynamo": dynamo}
            torch.onnx.export(Wrapper(model).eval(), args, str(out), **kw, **extra)
            return "dynamo" if dynamo else "torchscript"
        except Exception as exc:  # exporter failures are model specific; try the other exporter
            errors.append(f"{'dynamo' if dynamo else 'torchscript'}: {type(exc).__name__}: {str(exc)[:300]}")
    raise RuntimeError("ONNX export failed: " + " | ".join(errors))


def verify_onnx(model_dir: str | Path, onnx_path: str | Path | None = None, mode: str = "embedder",
                inputs_file: str | Path | None = None, max_length: int = 128, runs: int = 20, warmup: int = 3,
                threads: int | None = None, max_params: int = DEFAULT_MAX_PARAMS, pooling: str = "auto",
                min_cos: float = DEFAULT_MIN_COS, max_logit_diff: float = DEFAULT_MAX_LOGIT_DIFF,
                save_onnx: str | Path | None = None, max_p95_ms: float | None = None,
                max_rss_mb: float | None = None, opset: int = 17,
                trust_remote_code: bool = False) -> list[CheckResult]:
    """Return ``[verify-onnx parity, benchmark]`` for a local Hugging Face model directory.

    ``trust_remote_code=True`` lets a model with ``config.auto_map`` load its own Python code. That code runs with
    your permissions; the result carries a warning and a message is printed to stderr.
    """
    d = Path(model_dir)
    target = str(d)
    parity = CheckResult(check="verify-onnx", kind=RUNTIME, target=target)
    bench = CheckResult(check="benchmark", kind=RUNTIME, target=target)
    if mode not in ("embedder", "reranker"):
        raise DoctorInputError("mode must be 'embedder' or 'reranker'")
    if not d.is_dir():
        raise DoctorInputError(f"not a model directory: {d}")

    # ---- guards that run before anything is imported or loaded
    cfg = read_json_if_exists(d / "config.json") or {}
    remote_code = bool(cfg.get("auto_map"))
    if remote_code and not trust_remote_code:
        reason = ("remote-code model (config.auto_map): not loaded; pass --trust-remote-code to run the repository's "
                  "code (after reviewing it)")
        return [skipped("verify-onnx", RUNTIME, reason, target)]
    if remote_code:
        from .security import warn_trust_remote_code

        warn_trust_remote_code()
        parity.worsen(WARN, "repository code was executed (--trust-remote-code)")
    try:
        tensors = collect_tensors(d)
    except DoctorInputError as exc:
        parity.worsen(FAIL, str(exc))
        return [parity]
    if not tensors:
        parity.worsen(FAIL, "no .safetensors weights: verify-onnx refuses to load pickle-format checkpoints")
        parity.summary = "no safetensors weights"
        return [parity]
    import math

    params = sum(math.prod(t["shape"]) for t in tensors.values())
    if params > max_params:
        parity.worsen(FAIL, f"refusing to load {params:,} parameters (> --max-params {max_params:,})")
        parity.summary = "model larger than --max-params"
        return [parity]

    try:
        import numpy as np
        import onnxruntime as ort
        import torch
        import transformers
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        return [skipped("verify-onnx", RUNTIME,
                        f"missing dependency ({exc.name}): pip install 'thaki-model-doctor[onnx]'", target)]

    items = _read_inputs(inputs_file, mode)
    if threads:
        torch.set_num_threads(threads)
    rss = {"start": _rss_peak_mb()}
    tok = AutoTokenizer.from_pretrained(str(d), trust_remote_code=remote_code)
    loader = AutoModelForSequenceClassification if mode == "reranker" else AutoModel
    model = loader.from_pretrained(str(d), use_safetensors=True, trust_remote_code=remote_code).eval()
    def tokenize(limit: int) -> Any:
        if mode == "reranker":
            return tok([q for q, _ in items], [p for _, p in items], padding=True, truncation=True,
                       max_length=limit, return_tensors="pt")
        return tok(items, padding=True, truncation=True, max_length=limit, return_tensors="pt")

    enc = tokenize(max_length)
    # A second batch with a different sequence length catches graphs that baked the traced shape in as a constant.
    enc2 = tokenize(max(8, max_length // 2))
    fwd = set(inspect.signature(model.forward).parameters)
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in enc and n in fwd]
    feeds = {n: enc[n] for n in names}

    how = pooling
    if mode == "embedder" and how == "auto":
        det = check_pooling(d).metrics["detected"]["pooling"]
        how = det if det in ("cls", "mean", "max", "lasttoken", "mean_sqrt_len") else "mean"

    def torch_out(batch: Any = None) -> Any:
        with torch.inference_mode():
            o = model(**({n: batch[n] for n in names} if batch is not None else feeds))
        return (o.logits if mode == "reranker" else o.last_hidden_state).float().numpy()

    ref_raw, ref_raw2 = torch_out(), torch_out(enc2)
    lat_torch = _latency(torch_out, runs, warmup)
    rss["after_torch"] = _rss_peak_mb()

    tmpdir = None
    if onnx_path:
        graph = Path(onnx_path)
        exporter = "provided"
    else:
        if save_onnx:
            graph = Path(save_onnx)
            graph.parent.mkdir(parents=True, exist_ok=True)
        else:
            tmpdir = tempfile.TemporaryDirectory(prefix="tmd-onnx-")
            graph = Path(tmpdir.name) / "model.onnx"
        try:
            exporter = _export(model, names, feeds, graph, opset)
        except RuntimeError as exc:
            parity.worsen(FAIL, str(exc))
            parity.summary = "ONNX export failed"
            return [parity]
    try:
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        sess = ort.InferenceSession(str(graph), sess_options=so, providers=["CPUExecutionProvider"])
        onnx_inputs = [i.name for i in sess.get_inputs()]
        missing = [n for n in onnx_inputs if n not in enc]
        if missing:
            raise DoctorInputError(f"ONNX graph expects inputs the tokenizer does not produce: {missing}")
        ort_feeds = {n: enc[n].numpy().astype(np.int64) for n in onnx_inputs}

        def onnx_out() -> Any:
            return sess.run(None, ort_feeds)[0]

        cand_raw = onnx_out()
        cand_raw2 = sess.run(None, {n: enc2[n].numpy().astype(np.int64) for n in onnx_inputs})[0]
        lat_onnx = _latency(onnx_out, runs, warmup)
        rss["after_onnx"] = _rss_peak_mb()
        graph_bytes = graph.stat().st_size + sum(
            f.stat().st_size for f in graph.parent.glob(graph.name + "*.data") if f.is_file())
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()

    def rows(ref: Any, cand: Any, batch: Any) -> tuple[list[list[float]], list[list[float]]]:
        if mode == "embedder":
            ids = batch["input_ids"]
            m = batch["attention_mask"].numpy() if "attention_mask" in batch else np.ones(tuple(ids.shape))
            c = np.asarray(cand, dtype=np.float64)
            return _pool(ref, m, how).tolist(), (c if c.ndim == 2 else _pool(c, m, how)).tolist()
        return (np.asarray(ref, dtype=np.float64).reshape(len(items), -1).tolist(),
                np.asarray(cand, dtype=np.float64).reshape(len(items), -1).tolist())

    a1, b1 = rows(ref_raw, cand_raw, enc)
    a2, b2 = rows(ref_raw2, cand_raw2, enc2)
    compare_outputs(parity, a1 + a2, b1 + b2, mode, min_cos, max_logit_diff)
    seq = int(enc["input_ids"].shape[1])
    parity.metrics["seq_lens_compared"] = [seq, int(enc2["input_ids"].shape[1])]
    parity.metrics.update({"exporter": exporter, "pooling": how if mode == "embedder" else None,
                           "batch": len(items), "seq_len": seq, "max_length": max_length, "params": params})
    parity.note(f"same {len(items)} input(s) through PyTorch and ONNX Runtime at two sequence lengths "
                f"{parity.metrics['seq_lens_compared']} (exporter: {exporter})")

    bench.metrics.update({
        "torch": lat_torch, "onnxruntime": lat_onnx,
        "onnx_speedup_p50": round(lat_torch["p50_ms"] / lat_onnx["p50_ms"], 3) if lat_onnx["p50_ms"] else None,
        "batch": len(items), "seq_len": seq, "threads": threads or "default",
        "rss_peak_mb": rss, "onnx_graph_bytes": graph_bytes, "params": params,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "onnxruntime": ort.__version__, "transformers": transformers.__version__},
        "machine": {"system": platform.system(), "machine": platform.machine(),
                    "cpu_count": os.cpu_count()},
    })
    if max_p95_ms is not None and lat_onnx["p95_ms"] > max_p95_ms:
        bench.worsen(FAIL, f"ONNX Runtime p95 {lat_onnx['p95_ms']} ms > --max-p95-ms {max_p95_ms}")
    if max_rss_mb is not None and rss["after_onnx"] > max_rss_mb:
        bench.worsen(FAIL, f"peak RSS {rss['after_onnx']} MiB > --max-rss-mb {max_rss_mb}")
    bench.note("peak RSS is cumulative for the process: after_onnx includes the PyTorch model loaded before it")
    bench.summary = (f"batch {len(items)}x{seq}: torch p50 {lat_torch['p50_ms']} ms, onnxruntime p50 "
                     f"{lat_onnx['p50_ms']} ms, peak RSS {rss['after_onnx']} MiB")
    if bench.status == PASS:
        bench.note("no latency or memory gate set" if max_p95_ms is None and max_rss_mb is None else "gates met")
    return [parity, bench]
