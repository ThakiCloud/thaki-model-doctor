"""``check-diffusers`` (static): does a Diffusers pipeline repository contain every component it declares?

``DiffusionPipeline.from_pretrained`` reads ``model_index.json`` and loads each component from its subfolder. A
component whose subfolder, config, scheduler config or weights is missing fails only at load time (or, for optional
components, is silently ``None``). LoRA repositories (``pytorch_lora_weights.safetensors`` and similar) are checked
for LoRA tensor names. File listing, JSON configs and safetensors headers only.
"""

from __future__ import annotations

import re
from typing import Any

from .io import PICKLE_SUFFIXES
from .result import FAIL, STATIC, WARN, CheckResult
from .view import ModelView

_TOKENIZER_FILES = ("tokenizer.json", "vocab.json", "vocab.txt", "spiece.model", "tokenizer.model",
                    "sentencepiece.bpe.model", "merges.txt")
_LORA_FILE = re.compile(r"(^|/)[^/]*lora[^/]*\.(safetensors|bin)$", re.IGNORECASE)
_LORA_KEY = re.compile(r"(lora_A|lora_B|lora_down|lora_up|lora\.down|lora\.up|lora_linear_layer)")


def _weights(files: list[str]) -> tuple[list[str], list[str]]:
    st = [f for f in files if f.endswith(".safetensors")]
    pk = [f for f in files if f.lower().endswith(PICKLE_SUFFIXES)]
    return st, pk


def check_diffusers(v: ModelView) -> CheckResult:
    r = CheckResult(check="check-diffusers", kind=STATIC, target=v.target)
    try:
        index = v.json("model_index.json")
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        r.worsen(FAIL, f"model_index.json not readable: {exc}")
        r.summary = "unreadable model_index.json"
        return r
    lora_files = [f for f in v.files if _LORA_FILE.search(f)]
    if index is None:
        if lora_files:
            return _check_lora_repo(r, v, lora_files)
        r.worsen(FAIL, "no model_index.json: not a Diffusers pipeline repository (and no LoRA weights)")
        r.summary = "not a Diffusers repository"
        return r
    if not isinstance(index, dict):
        r.worsen(FAIL, "model_index.json is not an object")
        return r
    cls = index.get("_class_name")
    if not cls:
        r.worsen(FAIL, "model_index.json has no _class_name; DiffusionPipeline cannot pick a pipeline class")
    if not index.get("_diffusers_version"):
        r.worsen(WARN, "model_index.json has no _diffusers_version")
    comps: dict[str, Any] = {}
    for name, spec in index.items():
        if name.startswith("_"):
            continue
        if not isinstance(spec, list) or len(spec) != 2:
            r.worsen(WARN, f"component {name!r}: expected [library, class], got {spec!r}")
            continue
        lib, klass = spec
        files = v.under(name)
        info: dict[str, Any] = {"library": lib, "class": klass, "files": len(files)}
        comps[name] = info
        if lib is None and klass is None:
            info["optional"] = True
            continue
        if not files:
            r.worsen(FAIL, f"component {name!r} ({lib}.{klass}) is declared but the '{name}/' folder is missing")
            continue
        kl = str(klass).lower()
        if "scheduler" in name or "scheduler" in kl:
            if f"{name}/scheduler_config.json" not in v.files:
                r.worsen(FAIL, f"{name}/scheduler_config.json is missing")
            continue
        if "tokenizer" in name or "tokenizer" in kl:
            if not any(f"{name}/{t}" in v.files for t in _TOKENIZER_FILES):
                r.worsen(FAIL, f"{name}/ has no tokenizer vocabulary ({', '.join(_TOKENIZER_FILES[:4])}, ...)")
            continue
        if "feature_extractor" in name or "processor" in kl or "imageprocessor" in kl:
            if not any(f.endswith(("preprocessor_config.json", "processor_config.json")) for f in files):
                r.worsen(FAIL, f"{name}/preprocessor_config.json is missing")
            continue
        if f"{name}/config.json" not in v.files:
            r.worsen(FAIL, f"{name}/config.json is missing")
        st, pk = _weights(files)
        info["safetensors"], info["pickle"] = len(st), len(pk)
        variants = sorted({m.group(1) for f in st + pk if (m := re.search(r"\.([a-z0-9]+)\.(safetensors|bin)$", f))
                           and m.group(1) not in ("model",)})
        if variants:
            info["variants"] = variants
        if not st and not pk:
            r.worsen(FAIL, f"component {name!r} has no weights in '{name}/'")
        elif not st:
            r.worsen(WARN, f"component {name!r} ships only pickle weights ({pk[:2]}): loading can execute code")
        for idx in (f for f in files if f.endswith(".safetensors.index.json")):
            data = v.json_or_empty(idx)
            wmap = data.get("weight_map") if isinstance(data, dict) else None
            if isinstance(wmap, dict):
                missing = sorted({f"{name}/{s}" for s in wmap.values()} - set(v.files))
                if missing:
                    r.worsen(FAIL, f"{idx} names {len(missing)} missing shard(s): {missing[:3]}")
            elif v.remote and idx not in v.fetched.get("downloaded", []):
                r.note(f"{idx} not fetched; shard completeness not checked")
    r.metrics.update({"pipeline": cls, "diffusers_version": index.get("_diffusers_version"), "components": comps})
    if lora_files:
        r.note(f"LoRA weight files also present: {lora_files[:3]}")
    r.summary = f"{cls}: {len(comps)} component(s) declared"
    return r


def _check_lora_repo(r: CheckResult, v: ModelView, lora_files: list[str]) -> CheckResult:
    st = [f for f in lora_files if f.endswith(".safetensors")]
    r.metrics["lora_files"] = lora_files
    if not st:
        r.worsen(WARN, f"LoRA weights only in pickle format ({lora_files[:2]}): loading can execute code")
    keys = []
    if v.tensors:
        keys = [k for k, t in v.tensors.items() if t.get("file") in st]
    elif not v.remote:
        from .io import read_safetensors_header, safe_member

        for f in st[:4]:
            try:
                keys += list(read_safetensors_header(safe_member(v.root, f))["tensors"])
            except Exception as exc:  # noqa: BLE001
                r.worsen(FAIL, f"{f}: {exc}")
    if keys:
        lora = [k for k in keys if _LORA_KEY.search(k)]
        prefixes = sorted({k.split(".", 1)[0] for k in lora})
        r.metrics.update({"lora_tensors": len(lora), "tensors": len(keys), "prefixes": prefixes})
        if not lora:
            r.worsen(FAIL, f"{st[0]} has no LoRA tensors (lora_A/lora_B/lora_down/lora_up)")
        elif not set(prefixes) & {"unet", "transformer", "text_encoder", "text_encoder_2", "lora_unet", "lora_te",
                                  "lora_te1", "lora_te2", "diffusion_model", "base_model"}:
            r.worsen(WARN, f"LoRA keys start with {prefixes[:3]}: Diffusers expects unet./transformer./"
                           "text_encoder. (or kohya lora_unet_/lora_te_) prefixes and may drop them")
    else:
        r.note("LoRA tensor names not read (headers unavailable)")
    r.summary = f"LoRA repository: {len(lora_files)} weight file(s)"
    return r
