"""``inspect --remote``: audit a Hugging Face repository before downloading it.

Only the Hub API listing and small JSON metadata files are fetched (see :mod:`thaki_model_doctor.online`). The weights
are never downloaded: parameter counts come from the Hub's own safetensors metadata.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from .io import DoctorInputError, read_json_if_exists
from .result import FAIL, STATIC, WARN, CheckResult
from .static_checks import check_pooling, check_tokenizer

_CONFIG_KEYS = ("model_type", "architectures", "hidden_size", "num_hidden_layers", "vocab_size",
                "max_position_embeddings", "torch_dtype", "dtype", "rope_theta", "quantization_config")


def inspect_remote(repo: str, revision: str = "main", expected_pooling: str | None = None,
                   expected_normalize: bool | None = None, expected_query_prefix: str | None = None,
                   eval_max_length: int | None = None, save_dir: str | Path | None = None) -> list[CheckResult]:
    """Return ``[inspect-remote, check-pooling?, check-tokenizer]`` for ``repo`` at ``revision``.

    ``check-pooling`` is included when the repository is a sentence-transformers model (it has ``modules.json``) or
    when an expectation is given. ``save_dir`` keeps the downloaded metadata files (for an offline audit trail).
    """
    from .online import PICKLE_WEIGHTS, WEIGHT_SUFFIXES, fetch_repo_configs, repo_info

    target = f"hf://{repo}@{revision}"
    r = CheckResult(check="inspect-remote", kind=STATIC, target=target)
    try:
        info = repo_info(repo, revision)
    except (DoctorInputError, ValueError) as exc:
        r.worsen(FAIL, str(exc))
        r.summary = "repository not readable"
        return [r]
    sha = info.get("sha")
    siblings = [s for s in info["siblings"] if isinstance(s.get("rfilename"), str)]
    names = [s["rfilename"] for s in siblings]
    weights = {s["rfilename"]: s.get("size") for s in siblings if s["rfilename"].lower().endswith(WEIGHT_SUFFIXES)}
    st_files = [n for n in weights if n.endswith(".safetensors")]
    # OpenVINO keeps raw tensors in .bin files next to an .xml graph: not pickle.
    pickles = [n for n in weights if n.lower().endswith(PICKLE_WEIGHTS) and not n.startswith("openvino/")
               and not (n.endswith(".bin") and n[:-4] + ".xml" in names)]
    st_meta = info.get("safetensors") or {}
    r.metrics.update({
        "repo": repo, "revision": revision, "resolved_sha": sha,
        "gated": info.get("gated"), "private": info.get("private"),
        "files": len(names), "weight_files": {k: weights[k] for k in sorted(weights)},
        "safetensors_bytes": sum(v for k, v in weights.items() if k in st_files and isinstance(v, int)),
        "params": st_meta.get("total"), "dtype_params": st_meta.get("parameters"),
    })
    if info.get("gated"):
        r.note(f"gated repository ({info.get('gated')}): file downloads need an accepted license and HF_TOKEN")
    if not weights:
        r.worsen(WARN, "no weight files in the repository listing")
    elif not st_files and pickles:
        r.worsen(WARN, f"only pickle-format weights ({pickles[:3]}): loading them can execute code; ask for "
                       "safetensors or load in a sandbox")
    elif pickles:
        r.note(f"pickle weights also present ({len(pickles)}); load the safetensors files (use_safetensors=True)")

    tmp = Path(tempfile.mkdtemp(prefix="tmd-remote-"))
    try:
        try:
            fetched = fetch_repo_configs(repo, revision, tmp, info=info)
        except (DoctorInputError, ValueError, OSError) as exc:
            r.worsen(FAIL, str(exc))
            r.summary = "metadata files not readable"
            return [r]
        r.metrics.update({"downloaded": fetched["downloaded"], "downloaded_bytes": fetched["bytes"],
                          "skipped_downloads": fetched["skipped"]})
        for name, why in fetched["skipped"].items():
            r.worsen(WARN, f"{name} not downloaded: {why}")
        try:
            cfg = read_json_if_exists(tmp / "config.json") or {}
        except DoctorInputError as exc:
            r.worsen(FAIL, str(exc))
            cfg = {}
        if not cfg and "config.json" not in names:
            r.worsen(WARN, "no config.json in the repository")
        r.metrics["config"] = {k: cfg.get(k) for k in _CONFIG_KEYS if k in cfg}
        if cfg.get("auto_map"):
            r.worsen(WARN, "remote-code model (config.auto_map): loading needs trust_remote_code=True and runs the "
                           "repository's Python code; review it and pin the revision")
        r.summary = (f"{repo}@{str(sha)[:12]}: {st_meta.get('total') or 'unknown'} params (Hub metadata), "
                     f"{len(weights)} weight file(s), {len(fetched['downloaded'])} metadata file(s) fetched")

        out = [r]
        is_st = (tmp / "modules.json").is_file()
        if is_st or expected_pooling or expected_normalize is not None or expected_query_prefix:
            out.append(_retarget(check_pooling(tmp, expected_pooling, expected_normalize, expected_query_prefix),
                                 tmp, target))
        out.append(_retarget(check_tokenizer(tmp, eval_max_length), tmp, target))
        if save_dir:
            dest = Path(save_dir)
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copytree(tmp, dest, dirs_exist_ok=True)
            r.note(f"metadata files saved to {dest}")
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _retarget(res: CheckResult, tmp: Path, target: str) -> CheckResult:
    """Replace the temporary directory in a result with the ``hf://repo@rev`` target."""
    res.target = target
    t = str(tmp)
    res.evidence = [e.replace(t, target) for e in res.evidence]
    res.summary = res.summary.replace(t, target)
    det: Any = res.metrics.get("detected")
    if isinstance(det, dict) and isinstance(det.get("source"), str):
        det["source"] = det["source"].replace(t, target)
    return res
