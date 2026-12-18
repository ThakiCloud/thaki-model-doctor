"""``check-quant`` (static): is the quantization metadata complete and consistent with the tensors?

Reads ``config.json`` ``quantization_config`` and the legacy side files (``quantize_config.json`` for AutoGPTQ,
``quant_config.json`` for AutoAWQ, ``hf_quant_config.json`` for NVIDIA ModelOpt), the safetensors headers (dtypes and
shapes only) and GGUF metadata. It catches the defects that make a quantized checkpoint load as garbage or not at
all: missing ``bits``/``group_size``/dtype, a config that disagrees with the packed tensor shapes, a config that
claims a quantization the weights do not have, or quantized weights without any config.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .result import FAIL, STATIC, WARN, CheckResult
from .view import ModelView

_DENSE = {"F16", "BF16", "F32", "F64"}
_PACKED_SUFFIXES = (".qweight", ".qzeros", ".g_idx", ".weight_packed", ".absmax", ".quant_map", ".nested_absmax",
                    ".quant_state.bitsandbytes__nf4", ".quant_state.bitsandbytes__fp4", ".weight_scale_inv",
                    ".weight_scale", ".weight_scale_2", ".weight_global_scale", ".input_scale")
_PRE_QUANTIZED = {"gptq", "awq", "compressed-tensors", "fp8", "modelopt", "aqlm", "eetq", "fbgemm_fp8", "hqq",
                  "quark", "mxfp4", "vptq", "higgs", "spqr", "bitnet"}


def _qc_sources(v: ModelView) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    cfg = v.json_or_empty("config.json")
    for holder in (cfg, cfg.get("text_config") if isinstance(cfg, dict) else None):
        qc = holder.get("quantization_config") if isinstance(holder, dict) else None
        if isinstance(qc, dict) and qc:
            out.append(("config.json quantization_config", qc))
            break
    for name, method in (("quantize_config.json", "gptq"), ("quant_config.json", "awq")):
        side = v.json_or_empty(name)
        if isinstance(side, dict) and side:
            out.append((name, {"quant_method": side.get("quant_method", method), **side}))
    hq = v.json_or_empty("hf_quant_config.json")
    if isinstance(hq, dict) and isinstance(hq.get("quantization"), dict):
        out.append(("hf_quant_config.json", {"quant_method": "modelopt", **hq["quantization"]}))
    return out


def _bits(qc: dict[str, Any]) -> Any:
    return qc.get("bits", qc.get("w_bit"))


def _group(qc: dict[str, Any]) -> Any:
    return qc.get("group_size", qc.get("q_group_size"))


def _method(qc: dict[str, Any]) -> str:
    m = str(qc.get("quant_method") or "").lower()
    if not m and ("load_in_4bit" in qc or "load_in_8bit" in qc):
        m = "bitsandbytes"
    return m


def _tensor_signature(tensors: dict[str, dict[str, Any]]) -> dict[str, Any]:
    dtypes: Counter[str] = Counter()
    packed = Counter()
    for name, info in tensors.items():
        dtypes[info["dtype"]] += math.prod(info["shape"])
        for suf in _PACKED_SUFFIXES:
            if name.endswith(suf):
                packed[suf] += 1
                break
    total = sum(dtypes.values()) or 1
    dense = sum(n for d, n in dtypes.items() if d in _DENSE) / total
    f8 = sum(n for d, n in dtypes.items() if d.startswith("F8") or d == "F4") / total
    return {"dtype_params": dict(dtypes), "packed_tensors": dict(packed), "dense_fraction": round(dense, 6),
            "float8_fraction": round(f8, 6), "quantized": bool(packed) or f8 > 0}


def _first(tensors: dict[str, dict[str, Any]], suffix: str, *needs: str) -> tuple[str, dict[str, dict]] | None:
    for name in sorted(tensors):
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            parts = {s: tensors.get(base + s) for s in (suffix, *needs)}
            if all(parts.values()):
                return base, parts  # type: ignore[return-value]
    return None


def _check_gptq_awq(r: CheckResult, src: str, qc: dict[str, Any], method: str,
                    tensors: dict[str, dict[str, Any]] | None) -> None:
    bits, group = _bits(qc), _group(qc)
    if bits is None:
        r.worsen(FAIL, f"{src}: {method} config has no 'bits'; loaders cannot unpack the weights")
    elif bits not in (2, 3, 4, 8):
        r.worsen(FAIL, f"{src}: bits={bits!r} is not a supported {method} width (2, 3, 4, 8)")
    if group is None:
        r.worsen(WARN, f"{src}: {method} config has no 'group_size'; loaders fall back to their own default")
    elif not isinstance(group, int) or (group != -1 and group <= 0):
        r.worsen(FAIL, f"{src}: group_size={group!r} must be -1 or a positive integer")
    if not tensors:
        return
    hit = _first(tensors, ".qweight", ".scales")
    if hit is None:
        r.worsen(FAIL, f"{src}: {method} config but no '<module>.qweight' + '.scales' tensors in the weights")
        return
    base, t = hit
    qw, sc = t[".qweight"]["shape"], t[".scales"]["shape"]
    qz = tensors.get(base + ".qzeros", {}).get("shape")
    if len(qw) != 2 or len(sc) != 2:
        return
    implied: dict[str, Any] = {"module": base}
    if method == "gptq":  # qweight [in*bits/32, out], scales [groups, out], qzeros [groups, out*bits/32]
        if qz and len(qz) == 2 and sc[1]:
            implied["bits"] = qz[1] * 32 / sc[1]
        b = implied.get("bits") or bits
        if isinstance(b, (int, float)) and b and sc[0]:
            in_f = qw[0] * 32 / b
            implied["group_size"] = -1 if sc[0] == 1 else in_f / sc[0]
    else:  # AWQ GEMM: qweight [in, out*bits/32], scales [groups, out], qzeros [groups, out*bits/32]
        if sc[1]:
            implied["bits"] = qw[1] * 32 / sc[1]
        if sc[0]:
            implied["group_size"] = -1 if sc[0] == 1 else qw[0] / sc[0]
    r.metrics.setdefault("implied_by_tensors", {})[src] = implied
    ib, ig = implied.get("bits"), implied.get("group_size")
    if isinstance(bits, int) and isinstance(ib, float) and ib.is_integer() and int(ib) != bits:
        r.worsen(FAIL, f"{src}: bits={bits} but the packed shapes of {base} imply {int(ib)}-bit weights")
    if (isinstance(group, int) and isinstance(ig, (int, float)) and ig not in (-1,) and group != -1
            and float(ig).is_integer() and int(ig) != group):
        r.worsen(FAIL, f"{src}: group_size={group} but {base}.scales has {sc[0]} rows, which implies group_size "
                       f"{int(ig)}")
    if t[".qweight"]["dtype"] != "I32":
        r.worsen(WARN, f"{base}.qweight is {t['.qweight']['dtype']}, packed int32 expected for {method}")
    if t[".scales"]["dtype"] not in ("F16", "BF16", "F32"):
        r.worsen(WARN, f"{base}.scales is {t['.scales']['dtype']}, a float dtype expected")


def _check_compressed_tensors(r: CheckResult, src: str, qc: dict[str, Any],
                              tensors: dict[str, dict[str, Any]] | None) -> None:
    fmt = str(qc.get("format") or "")
    groups = qc.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        r.worsen(FAIL, f"{src}: compressed-tensors config has no config_groups")
        return
    for gname, g in groups.items():
        w = g.get("weights") if isinstance(g, dict) else None
        if not isinstance(w, dict):
            r.worsen(FAIL, f"{src}: config_groups.{gname} has no 'weights' scheme")
            continue
        nb, typ, strat, gs = w.get("num_bits"), w.get("type"), w.get("strategy"), w.get("group_size")
        if nb is None:
            r.worsen(FAIL, f"{src}: config_groups.{gname}.weights has no num_bits")
        if typ is None:
            r.worsen(WARN, f"{src}: config_groups.{gname}.weights has no type (int/float)")
        if strat in ("group", "tensor_group") and not gs:
            r.worsen(FAIL, f"{src}: config_groups.{gname}: strategy '{strat}' without group_size")
        if "nvfp4" in fmt and (nb != 4 or typ != "float" or (gs not in (None, 16))):
            r.worsen(FAIL, f"{src}: format '{fmt}' but config_groups.{gname} declares num_bits={nb}, type={typ}, "
                           f"group_size={gs} (NVFP4 is 4-bit float, group 16)")
        if not tensors or fmt == "dense":
            continue
        hit = _first(tensors, ".weight_packed", ".weight_scale")
        if hit is None:
            if fmt.endswith("pack-quantized"):
                r.worsen(FAIL, f"{src}: format '{fmt}' but no '<module>.weight_packed' + '.weight_scale' tensors")
            continue
        base, t = hit
        wp, ws = t[".weight_packed"], t[".weight_scale"]
        if "nvfp4" in fmt and ws["dtype"] != "F8_E4M3":
            r.worsen(FAIL, f"{base}.weight_scale is {ws['dtype']}; NVFP4 block scales are F8_E4M3")
        if len(wp["shape"]) == 2 and len(ws["shape"]) == 2 and ws["shape"][1] and isinstance(nb, int) and nb:
            per = 8 // nb if wp["dtype"] == "U8" else 32 // nb if wp["dtype"] == "I32" else None
            if per and gs:
                implied = wp["shape"][1] * per / ws["shape"][1]
                r.metrics.setdefault("implied_by_tensors", {})[src] = {"module": base, "group_size": implied}
                if implied.is_integer() and int(implied) != gs:
                    r.worsen(FAIL, f"{src}: group_size={gs} but {base} packs {wp['shape'][1] * per} inputs into "
                                   f"{ws['shape'][1]} scale columns (group_size {int(implied)})")
        break


def _check_modelopt(r: CheckResult, src: str, qc: dict[str, Any], tensors: dict[str, dict[str, Any]] | None,
                    declared_group: Any = None) -> None:
    algo = str(qc.get("quant_algo") or "").upper()
    if not algo:
        r.worsen(FAIL, f"{src}: ModelOpt config has no quant_algo")
        return
    gs = qc.get("group_size", declared_group)
    if algo == "NVFP4" and gs not in (None, 16):
        r.worsen(FAIL, f"{src}: NVFP4 with group_size={gs}; NVFP4 uses 16-element blocks")
    if algo == "NVFP4" and gs is None:
        r.worsen(WARN, f"{src}: NVFP4 without group_size; runtimes assume 16")
    if not tensors:
        return
    if algo == "NVFP4":
        hit = _first(tensors, ".weight", ".weight_scale")
        hit = hit if hit and hit[1][".weight"]["dtype"] == "U8" else None
        if hit is None:
            r.worsen(FAIL, f"{src}: NVFP4 but no packed U8 '<module>.weight' with '.weight_scale'")
            return
        base, t = hit
        if t[".weight_scale"]["dtype"] != "F8_E4M3":
            r.worsen(FAIL, f"{base}.weight_scale is {t['.weight_scale']['dtype']}; NVFP4 block scales are F8_E4M3")
        w, s = t[".weight"]["shape"], t[".weight_scale"]["shape"]
        if len(w) == 2 and len(s) == 2 and s[1]:
            implied = w[1] * 2 / s[1]
            r.metrics.setdefault("implied_by_tensors", {})[src] = {"module": base, "group_size": implied}
            if implied.is_integer() and int(implied) != (gs or 16):
                r.worsen(FAIL, f"{src}: group_size {gs or 16} but {base} has {w[1] * 2} inputs over {s[1]} scales "
                               f"(group_size {int(implied)})")
    elif algo.startswith("FP8") and not any(i["dtype"].startswith("F8") for i in tensors.values()):
        r.worsen(FAIL, f"{src}: quant_algo {algo} but no F8 tensors in the weights")


def _check_fp8(r: CheckResult, src: str, qc: dict[str, Any], tensors: dict[str, dict[str, Any]] | None) -> None:
    block = qc.get("weight_block_size")
    if not tensors:
        return
    if not any(i["dtype"].startswith("F8") for i in tensors.values()):
        r.worsen(FAIL, f"{src}: quant_method fp8 but no F8 tensors in the weights")
        return
    if isinstance(block, list) and len(block) == 2:
        hit = _first(tensors, ".weight", ".weight_scale_inv")
        if hit is None:
            r.worsen(FAIL, f"{src}: weight_block_size {block} but no '<module>.weight_scale_inv' tensors")
            return
        base, t = hit
        w, s = t[".weight"]["shape"], t[".weight_scale_inv"]["shape"]
        want = [math.ceil(w[0] / block[0]), math.ceil(w[1] / block[1])] if len(w) == 2 else None
        if want and s != want:
            r.worsen(FAIL, f"{src}: {base}.weight_scale_inv is {s}, weight {w} with block {block} needs {want}")


def _check_bnb(r: CheckResult, src: str, qc: dict[str, Any]) -> None:
    l4, l8 = bool(qc.get("load_in_4bit")), bool(qc.get("load_in_8bit"))
    if l4 and l8:
        r.worsen(FAIL, f"{src}: load_in_4bit and load_in_8bit are both true")
    if not l4 and not l8:
        r.worsen(WARN, f"{src}: bitsandbytes config with neither load_in_4bit nor load_in_8bit")
    if l4:
        qt = qc.get("bnb_4bit_quant_type")
        if qt not in (None, "nf4", "fp4"):
            r.worsen(FAIL, f"{src}: bnb_4bit_quant_type={qt!r} (nf4 or fp4)")
        if not qc.get("bnb_4bit_compute_dtype"):
            r.worsen(WARN, f"{src}: 4-bit config without bnb_4bit_compute_dtype; matmuls run in float32")


def _check_gguf(r: CheckResult, v: ModelView, cfg: dict[str, Any]) -> None:
    from .gguf import FILE_TYPES, name_tag

    archs = set()
    summary = {}
    for name, meta in sorted(v.gguf.items()):
        if "error" in meta:
            r.worsen(FAIL, f"{name}: GGUF metadata not readable ({meta['error']})")
            continue
        kv = meta.get("kv", {})
        arch = kv.get("general.architecture")
        archs.add(arch)
        ft = kv.get("general.file_type")
        ftn = FILE_TYPES.get(ft) if isinstance(ft, int) else None
        tag = name_tag(name)
        ctx = kv.get(f"{arch}.context_length") if arch else None
        summary[name] = {"architecture": arch, "file_type": ftn or ft, "name_tag": tag, "context_length": ctx,
                         "gguf_version": meta.get("version")}
        if arch is None:
            r.worsen(WARN, f"{name}: no general.architecture; llama.cpp cannot pick a model graph")
        if ft is None:
            r.worsen(WARN, f"{name}: no general.file_type; the quantization type is not recorded")
        elif ftn is None:
            r.note(f"{name}: general.file_type={ft} is not a known llama.cpp type")
        if tag and ftn and tag != ftn:
            r.worsen(FAIL, f"{name}: file name says {tag} but general.file_type is {ftn}")
        mpe = cfg.get("max_position_embeddings") if isinstance(cfg, dict) else None
        if isinstance(ctx, int) and isinstance(mpe, int) and ctx != mpe:
            r.worsen(WARN, f"{name}: context_length {ctx} != config.json max_position_embeddings {mpe}")
    if len(archs - {None}) > 1:
        r.worsen(WARN, f"GGUF files declare different architectures: {sorted(a for a in archs if a)}")
    r.metrics["gguf"] = summary


def check_quant_config(v: ModelView) -> CheckResult:
    r = CheckResult(check="check-quant-config", kind=STATIC, target=v.target)
    cfg = v.json_or_empty("config.json")
    sources = _qc_sources(v)
    tensors = v.tensors
    sig = _tensor_signature(tensors) if tensors else None
    r.metrics.update({"sources": {s: q for s, q in sources}, "tensors": sig,
                      "tensor_header_notes": v.tensor_notes[:5]})
    if v.gguf:
        _check_gguf(r, v, cfg if isinstance(cfg, dict) else {})
    if not sources:
        if sig and sig["quantized"]:
            r.worsen(FAIL, f"quantized tensors ({sorted(sig['packed_tensors']) or 'float8 dtypes'}) but no "
                           "quantization_config: loaders will treat the checkpoint as dense")
        r.summary = ("GGUF: " + ", ".join(f"{k}={m.get('file_type')}" for k, m in r.metrics.get("gguf", {}).items())
                     if v.gguf else "no quantization metadata; weights are "
                     + ("dense" if sig and not sig["quantized"] else "not inspected"))
        return r
    methods = {}
    for src, qc in sources:
        m = _method(qc)
        methods[src] = m
        if not m:
            r.worsen(FAIL, f"{src}: no quant_method")
            continue
        if m in ("gptq", "awq"):
            _check_gptq_awq(r, src, qc, m, tensors)
        elif m == "compressed-tensors":
            _check_compressed_tensors(r, src, qc, tensors)
        elif m == "modelopt":
            _check_modelopt(r, src, qc, tensors, next((_group(q) for _, q in sources if _group(q)), None))
        elif m in ("fp8", "fbgemm_fp8"):
            _check_fp8(r, src, qc, tensors)
        elif m == "bitsandbytes":
            _check_bnb(r, src, qc)
        else:
            r.note(f"{src}: quant_method '{m}' has no specific checks; only generic consistency is checked")
    # Two sources describing the same checkpoint must agree.
    seen: dict[str, tuple[str, Any]] = {}
    for src, qc in sources:
        for key, val in (("bits", _bits(qc)), ("group_size", _group(qc)),
                         ("quant_algo", str(qc.get("quant_algo")).upper() if qc.get("quant_algo") else None)):
            if val is None:
                continue
            if key in seen and seen[key][1] != val:
                r.worsen(FAIL, f"{key} disagrees: {seen[key][0]} says {seen[key][1]!r}, {src} says {val!r}")
            seen.setdefault(key, (src, val))
    pre = [m for m in methods.values() if m in _PRE_QUANTIZED]
    fmt = next((str(q.get("format")) for _, q in sources if q.get("format")), "")
    if pre and sig and not sig["quantized"] and sig["dense_fraction"] > 0.99 and fmt != "dense":
        r.worsen(FAIL, f"quantization_config says {pre[0]} but every weight tensor is dense "
                       f"({sorted(sig['dtype_params'])}): the checkpoint was never quantized or the config is stale")
    if isinstance(cfg, dict) and not (cfg.get("torch_dtype") or cfg.get("dtype")
                                      or (cfg.get("text_config") or {}).get("torch_dtype")):
        r.worsen(WARN, "config.json has no torch_dtype/dtype: the compute dtype of the non-quantized layers is "
                       "left to each runtime")
    if tensors is None:
        r.note("weight headers were not read: config consistency checked, tensor consistency not checked")
    r.summary = f"quantization {sorted(set(methods.values()))} from {[s for s, _ in sources]}" + (
        f", dense fraction {sig['dense_fraction']}" if sig else "")
    return r
