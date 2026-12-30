"""GGUF metadata reader (pure Python, no dependencies).

KAIRO must be able to state facts about a weights file — architecture, parameter
count, context window, quantisation, licence — *from the file itself*, not from its
filename or from the operator's description. This module parses the GGUF container
(https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) up to the tensor
directory, which is all that is needed for reporting, and never loads tensor data.

Deliberately strict: an unreadable or truncated file raises `GGUFError` with the
offset where parsing stopped, so the UI can say "corrupt weights" instead of
guessing.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# gguf value types
_T_U8, _T_I8, _T_U16, _T_I16, _T_U32, _T_I32, _T_F32 = 0, 1, 2, 3, 4, 5, 6
_T_BOOL, _T_STRING, _T_ARRAY, _T_U64, _T_I64, _T_F64 = 7, 8, 9, 10, 11, 12

_SCALARS = {
    _T_U8: ("<B", 1), _T_I8: ("<b", 1),
    _T_U16: ("<H", 2), _T_I16: ("<h", 2),
    _T_U32: ("<I", 4), _T_I32: ("<i", 4),
    _T_F32: ("<f", 4),
    _T_U64: ("<Q", 8), _T_I64: ("<q", 8),
    _T_F64: ("<d", 8),
}

# ggml tensor types -> (name, block elements, block bytes)
_TENSOR_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
}


class GGUFError(RuntimeError):
    """Raised when a file is not a readable GGUF container."""


@dataclass
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    type_id: int
    offset: int

    @property
    def type_name(self) -> str:
        return _TENSOR_TYPES.get(self.type_id, (f"type{self.type_id}", 1, 0))[0]

    @property
    def elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= int(d)
        return n


@dataclass
class GGUFInfo:
    path: str
    version: int
    architecture: str = "unknown"
    name: str = ""
    context_length: int = 0
    parameter_count: int = 0
    tensor_count: int = 0
    quant: str = ""
    license: str = ""
    license_name: str = ""
    license_link: str = ""
    file_bytes: int = 0
    declared_params: int = 0
    kv: dict = field(default_factory=dict)
    tensors: list = field(default_factory=list)

    @property
    def size_gb(self) -> float:
        return round(self.file_bytes / (1024 ** 3), 2)

    @property
    def params_human(self) -> str:
        return _human_params(self.parameter_count)

    def public(self) -> dict:
        return {
            "path": self.path, "version": self.version,
            "architecture": self.architecture, "name": self.name,
            "context_length": self.context_length,
            "parameter_count": self.parameter_count,
            "parameter_count_declared": self.declared_params,
            "tensor_count": self.tensor_count, "quant": self.quant,
            "license": self.license or self.license_name or "not declared in file",
            "license_link": self.license_link,
            "file_bytes": self.file_bytes, "size_gb": self.size_gb,
            "params_human": self.params_human,
        }


def _human_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n > 0:
        return f"{n / 1000:.1f}K"
    return "unknown"


class _Reader:
    def __init__(self, fh, size: int):
        self.fh = fh
        self.size = size
        self.pos = 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.size:
            raise GGUFError(f"truncated file at offset {self.pos} (wanted {n} bytes)")
        b = self.fh.read(n)
        if len(b) != n:
            raise GGUFError(f"short read at offset {self.pos}")
        self.pos += n
        return b

    def unpack(self, fmt: str) -> int | float:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(size))[0]

    def u32(self) -> int:
        return int(self.unpack("<I"))

    def u64(self) -> int:
        return int(self.unpack("<Q"))

    def string(self) -> str:
        n = self.u64()
        if n > 64 * 1024 * 1024:
            raise GGUFError(f"implausible string length {n} at offset {self.pos}")
        return self.take(n).decode("utf-8", "replace")

    def value(self, vtype: int, depth: int = 0):
        if depth > 6:
            raise GGUFError("metadata nesting too deep")
        if vtype in _SCALARS:
            fmt, _ = _SCALARS[vtype]
            return self.unpack(fmt)
        if vtype == _T_BOOL:
            return bool(self.take(1)[0])
        if vtype == _T_STRING:
            return self.string()
        if vtype == _T_ARRAY:
            inner = self.u32()
            count = self.u64()
            if count > 5_000_000:
                raise GGUFError(f"implausible array length {count}")
            # Arrays of tensors of the same scalar type are the common case; keep
            # them materialised but bounded, and cap length to stay memory-safe.
            return [self.value(inner, depth + 1) for _ in range(int(count))]
        raise GGUFError(f"unknown metadata value type {vtype} at offset {self.pos}")


def read_gguf_metadata(path: str | Path, max_tensors: int = 20000) -> GGUFInfo:
    """Parse the GGUF header, metadata and tensor directory."""
    p = Path(path)
    try:
        size = p.stat().st_size
    except OSError as e:
        raise GGUFError(f"cannot stat {p}: {e}") from e
    if size < 24:
        raise GGUFError(f"{p.name} is only {size} bytes — not a GGUF file")

    with p.open("rb") as fh:
        r = _Reader(fh, size)
        magic = r.take(4)
        if magic != GGUF_MAGIC:
            raise GGUFError(f"{p.name} is not a GGUF file (magic {magic!r})")
        version = r.u32()
        if version not in SUPPORTED_VERSIONS:
            raise GGUFError(f"unsupported GGUF version {version} "
                            f"(KAIRO reads {SUPPORTED_VERSIONS})")
        tensor_count = r.u64()
        kv_count = r.u64()
        if kv_count > 100_000:
            raise GGUFError(f"implausible metadata count {kv_count}")

        info = GGUFInfo(path=str(p), version=version, tensor_count=int(tensor_count),
                        file_bytes=size)
        for _ in range(int(kv_count)):
            key = r.string()
            vtype = r.u32()
            info.kv[key] = r.value(vtype)

        upper = min(int(tensor_count), max_tensors)
        for _ in range(upper):
            name = r.string()
            n_dims = r.u32()
            if n_dims > 8:
                raise GGUFError(f"tensor {name!r} has {n_dims} dimensions")
            dims = tuple(int(r.u64()) for _ in range(n_dims))
            type_id = r.u32()
            offset = r.u64()
            info.tensors.append(TensorInfo(name, dims, type_id, int(offset)))

    arch = str(info.kv.get("general.architecture", "") or "unknown")
    info.architecture = arch
    info.name = str(info.kv.get("general.name", "") or "")
    info.context_length = int(info.kv.get(f"{arch}.context_length", 0) or 0)
    info.declared_params = int(info.kv.get("general.parameter_count", 0) or 0)

    # Parameter count from the tensor directory: the file's own evidence.
    info.parameter_count = sum(t.elements for t in info.tensors)

    info.license = str(info.kv.get("general.license", "") or "")
    info.license_name = str(info.kv.get("general.license.name", "") or "")
    info.license_link = str(info.kv.get("general.license.link", "") or "")

    # Quantisation: the dominant tensor type by element count is the honest label.
    if info.tensors:
        by_type: dict[int, int] = {}
        for t in info.tensors:
            by_type[t.type_id] = by_type.get(t.type_id, 0) + t.elements
        dominant = max(by_type, key=lambda k: by_type[k])
        info.quant = _TENSOR_TYPES.get(dominant, (f"type{dominant}", 1, 0))[0]
    return info


def estimate_resident_bytes(info: GGUFInfo, context: int = 0) -> dict:
    """Estimate RAM needed to serve this file, with the arithmetic shown.

    Weights stay quantised in memory; the additions are the KV cache and the
    runtime's own overhead. The KV term uses a conservative 0.5 MiB per 1 K of
    context, which is in the right range for GQA models in the 1-3 B class and is
    deliberately pessimistic for smaller ones.
    """
    ctx = context or info.context_length or 4096
    weights = info.file_bytes
    kv = (ctx / 1024.0) * 0.5 * 1024 * 1024
    overhead = 300 * 1024 * 1024
    total = int(weights * 1.05 + kv + overhead)
    return {
        "weights_bytes": weights,
        "kv_cache_bytes": int(kv),
        "overhead_bytes": overhead,
        "estimate_bytes": total,
        "estimate_gb": round(total / (1024 ** 3), 2),
        "context": ctx,
        "formula": "weights × 1.05 + (ctx/1024 × 0.5 MiB) + 300 MiB",
    }
