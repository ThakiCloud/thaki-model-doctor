"""Bounded GGUF metadata reader: the key/value header only, never tensor data.

Works on any ``read(offset, length) -> bytes`` function, so a local file and a remote file read with HTTP range
requests share the same parser. Reading stops once the wanted keys are found, at the end of the key/value section,
or at ``max_bytes`` (large arrays such as the tokenizer vocabulary are skipped, not stored).
"""

from __future__ import annotations

import re
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .io import DoctorInputError

MAX_GGUF_META = 8 * 1024 * 1024
_CHUNK = 64 * 1024

# llama.cpp ``llama_ftype`` (general.file_type).
FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
    12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
    19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
    26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
    37: "TQ2_0",
}
_NAME_TAG = re.compile(r"(?<![A-Za-z0-9])(I?Q[1-8]_[0-9A-Z]+(?:_[SMLX]{1,2})?|BF16|F16|FP16|F32)(?![A-Za-z0-9])",
                       re.IGNORECASE)

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class _Buf:
    def __init__(self, read: Callable[[int, int], bytes], max_bytes: int) -> None:
        self.read, self.max = read, max_bytes
        self.data = b""
        self.pos = 0

    def take(self, n: int) -> bytes:
        end = self.pos + n
        if end > self.max:
            raise EOFError("metadata limit reached")
        while len(self.data) < end:
            want = max(_CHUNK, end - len(self.data))
            want = min(want, self.max - len(self.data))
            got = self.read(len(self.data), want)
            if not got:
                raise DoctorInputError("GGUF file ends inside its metadata")
            self.data += got
        out = self.data[self.pos:end]
        self.pos = end
        return out

    def unpack(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.unpack("<Q")
        if n > 1 << 24:
            raise DoctorInputError(f"GGUF string length {n} is not plausible")
        return self.take(n).decode("utf-8", errors="replace")


def _value(b: _Buf, typ: int, keep: bool) -> Any:
    if typ in _SCALAR:
        return b.unpack(_SCALAR[typ])
    if typ == 8:
        return b.string()
    if typ == 9:
        sub, count = b.unpack("<I"), b.unpack("<Q")
        if count > 1 << 28:
            raise DoctorInputError(f"GGUF array length {count} is not plausible")
        if sub in _SCALAR and not keep:
            b.take(struct.calcsize(_SCALAR[sub]) * count)
            return {"array_len": count}
        items = [_value(b, sub, keep) for _ in range(count)]
        return items if keep and count <= 64 else {"array_len": count}
    raise DoctorInputError(f"unknown GGUF value type {typ}")


def read_gguf_metadata(read: Callable[[int, int], bytes], want: set[str] | None = None,
                       max_bytes: int = MAX_GGUF_META) -> dict[str, Any]:
    """Return ``{"version", "tensor_count", "kv_count", "kv": {key: value}, "complete": bool, "bytes_read"}``.

    ``want``: stop as soon as these keys (``{arch}`` is replaced by ``general.architecture``) have been seen.
    """
    b = _Buf(read, max_bytes)
    if b.take(4) != b"GGUF":
        raise DoctorInputError("not a GGUF file (bad magic)")
    version = b.unpack("<I")
    if version == 1:
        tensors, kvs = b.unpack("<I"), b.unpack("<I")
    elif version in (2, 3):
        tensors, kvs = b.unpack("<Q"), b.unpack("<Q")
    else:
        raise DoctorInputError(f"unsupported GGUF version {version}")
    kv: dict[str, Any] = {}
    complete = True
    try:
        for _ in range(kvs):
            key = b.string()
            typ = b.unpack("<I")
            kv[key] = _value(b, typ, keep=not key.startswith("tokenizer."))
            if want:
                arch = kv.get("general.architecture")
                need = {w.replace("{arch}", str(arch)) for w in want} if arch else set(want)
                if need <= set(kv):
                    complete = False
                    break
    except EOFError:
        complete = False
    return {"version": version, "tensor_count": tensors, "kv_count": kvs, "kv": kv, "complete": complete,
            "bytes_read": len(b.data)}


def file_reader(path: Path) -> Callable[[int, int], bytes]:
    def read(offset: int, length: int) -> bytes:
        with path.open("rb") as fh:
            fh.seek(offset)
            return fh.read(length)

    return read


def name_tag(filename: str) -> str | None:
    """Quantization tag in a GGUF file name (``model-Q4_K_M.gguf`` -> ``Q4_K_M``)."""
    m = _NAME_TAG.findall(Path(filename).stem)
    if not m:
        return None
    tag = m[-1].upper()
    return "F16" if tag == "FP16" else tag
