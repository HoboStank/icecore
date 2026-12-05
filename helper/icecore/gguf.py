"""GGUF reader: the header, the metadata and the tensor table. It never loads the weights.

Standard library only. Matches the `gguf` Python package (GGUFReader) on names, shapes, types, byte counts, offsets
and metadata values; tools/compare_gguf_all.py checks that on every GGUF it can find.

    gf = read_gguf(path)                      # everything in the header
    gf = read_gguf(path, load_big_arrays=False)  # cheap: long arrays (tokens, merges) keep only their length
    gf.arch, gf.kv["general.name"], gf.tensors[0].shape, gf.by_name["token_embd.weight"].n_bytes

Shapes are in ggml order (ne0 first, the length of one row), the same as GGUFReader's `.shape`.
"""
import os
import struct

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
MAX_DIMS = 4
BIG_ARRAY = 1024          # with load_big_arrays=False, arrays longer than this keep only their length
MAX_ITEMS = 1 << 30       # same limits as the gguf package
MAX_STRING = 1 << 30
QK_K = 256

# type id -> (name, values per block, bytes per block); names and sizes as in gguf.GGMLQuantizationType /
# gguf.GGML_QUANT_SIZES, so n_bytes = n_elements * bytes_per_block // block_size comes out the same.
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 2 + 16),
    3: ("Q4_1", 32, 2 + 2 + 16),
    6: ("Q5_0", 32, 2 + 4 + 16),
    7: ("Q5_1", 32, 2 + 2 + 4 + 16),
    8: ("Q8_0", 32, 2 + 32),
    9: ("Q8_1", 32, 4 + 4 + 32),
    10: ("Q2_K", 256, 2 + 2 + QK_K // 16 + QK_K // 4),
    11: ("Q3_K", 256, 2 + QK_K // 4 + QK_K // 8 + 12),
    12: ("Q4_K", 256, 2 + 2 + QK_K // 2 + 12),
    13: ("Q5_K", 256, 2 + 2 + QK_K // 2 + QK_K // 8 + 12),
    14: ("Q6_K", 256, 2 + QK_K // 2 + QK_K // 4 + QK_K // 16),
    15: ("Q8_K", 256, 4 + QK_K + QK_K // 8),
    16: ("IQ2_XXS", 256, 2 + QK_K // 4),
    17: ("IQ2_XS", 256, 2 + QK_K // 4 + QK_K // 32),
    18: ("IQ3_XXS", 256, 2 + QK_K // 4 + QK_K // 8),
    19: ("IQ1_S", 256, 2 + QK_K // 8 + QK_K // 16),
    20: ("IQ4_NL", 32, 2 + 16),
    21: ("IQ3_S", 256, 2 + QK_K // 4 + QK_K // 8 + QK_K // 32 + 4),
    22: ("IQ2_S", 256, 2 + QK_K // 4 + QK_K // 16),
    23: ("IQ4_XS", 256, 2 + 2 + QK_K // 2 + QK_K // 64),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, QK_K // 8 + QK_K // 16 + QK_K // 32),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 2 + 4 * 13),
    35: ("TQ2_0", 256, 2 + 64),
    39: ("MXFP4", 32, 1 + 16),
    40: ("NVFP4", 64, 4 + 32),
    41: ("Q1_0", 128, 2 + 16),
    42: ("Q2_0", 64, 2 + 16),
}
TYPE_BY_NAME = {v[0]: k for k, v in GGML_TYPES.items()}

# metadata value types: id -> (name, struct code or None, size)
VALUE_TYPES = {
    0: ("uint8", "B", 1), 1: ("int8", "b", 1), 2: ("uint16", "H", 2), 3: ("int16", "h", 2),
    4: ("uint32", "I", 4), 5: ("int32", "i", 4), 6: ("float32", "f", 4), 7: ("bool", "?", 1),
    8: ("string", None, 0), 9: ("array", None, 0), 10: ("uint64", "Q", 8), 11: ("int64", "q", 8),
    12: ("float64", "d", 8),
}


class GGUFError(ValueError):
    pass


def type_info(type_id):
    """(name, block size, bytes per block) for a ggml type id; unknown ids give ("UNKNOWN_<id>", None, None)."""
    return GGML_TYPES.get(type_id, (f"UNKNOWN_{type_id}", None, None))


def is_gguf(path):
    """True if the file starts with the GGUF magic bytes (Ollama blobs have no .gguf ending, so look inside)."""
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == GGUF_MAGIC
    except OSError:
        return False


class TensorInfo:
    __slots__ = ("name", "shape", "type_name", "type_id", "offset", "rel_offset", "n_elements", "n_bytes",
                 "block_size", "type_size")

    def __init__(self, name, shape, type_id, rel_offset, data_offset):
        self.name = name
        self.shape = shape
        self.type_id = type_id
        self.type_name, self.block_size, self.type_size = type_info(type_id)
        self.rel_offset = rel_offset            # offset inside the data section, as stored in the file
        self.offset = data_offset + rel_offset  # absolute file offset of the data
        n = 1
        for d in shape:
            n *= d
        self.n_elements = n
        self.n_bytes = n * self.type_size // self.block_size if self.block_size else None

    @property
    def row_size(self):
        return self.shape[0] if self.shape else 1

    @property
    def n_rows(self):
        return self.n_elements // self.row_size if self.row_size else 0

    def to_dict(self):
        return {"name": self.name, "shape": list(self.shape), "type": self.type_name, "type_id": self.type_id,
                "offset": self.offset, "n_elements": self.n_elements, "n_bytes": self.n_bytes}

    def __repr__(self):
        return f"TensorInfo({self.name!r}, {self.shape}, {self.type_name}, offset={self.offset})"


class SkippedArray:
    """Stands in for a long array that was not decoded (load_big_arrays=False). len() gives its real length."""
    __slots__ = ("item_type", "length")

    def __init__(self, item_type, length):
        self.item_type = item_type
        self.length = length

    def __len__(self):
        return self.length

    def __repr__(self):
        return f"<{self.length} x {self.item_type}, not loaded>"

    def to_dict(self):
        return {"not_loaded": True, "item_type": self.item_type, "length": self.length}


class GGUFFile:
    def __init__(self, path):
        self.path = path
        self.version = None
        self.byte_order = "<"
        self.alignment = DEFAULT_ALIGNMENT
        self.data_offset = None
        self.file_size = None
        self.header_size = None       # bytes before the padding to the data section
        self.tensor_count = 0
        self.kv_count = 0
        self.kv = {}
        self.kv_types = {}
        self.array_lengths = {}       # every array key -> its length (also for arrays that were skipped)
        self.tensors = []
        self.by_name = {}

    @property
    def arch(self):
        a = self.kv.get("general.architecture")
        return a if isinstance(a, str) else ""

    def get(self, key, default=None):
        return self.kv.get(key, default)

    def arch_kv(self, suffix, default=None):
        """Metadata key under this file's architecture, e.g. arch_kv("block_count") -> kv["llama.block_count"]."""
        return self.kv.get(f"{self.arch}.{suffix}", default)

    @property
    def data_end(self):
        """End of the last tensor's data (absolute offset); more than file_size means the file is cut short."""
        ends = [t.offset + t.n_bytes for t in self.tensors if t.n_bytes is not None]
        return max(ends) if ends else self.data_offset

    @property
    def complete(self):
        return self.data_end is not None and self.file_size is not None and self.data_end <= self.file_size

    def summary(self):
        return {"path": self.path, "version": self.version, "alignment": self.alignment,
                "data_offset": self.data_offset, "file_size": self.file_size, "arch": self.arch,
                "name": self.kv.get("general.name"), "tensor_count": self.tensor_count, "kv_count": self.kv_count,
                "complete": self.complete}

    def __repr__(self):
        return f"GGUFFile({self.path!r}, v{self.version}, arch={self.arch!r}, {len(self.tensors)} tensors)"


class _Reader:
    """Reads the header in chunks, so a 36 GB file costs only its few MB of header."""
    CHUNK = 1 << 20

    def __init__(self, fh, order):
        self.fh = fh
        self.buf = b""
        self.base = 0     # file offset of buf[0]
        self.pos = 0      # file offset of the next read
        self.order = order

    def _need(self, n):
        end = self.pos + n
        have = self.base + len(self.buf)
        if end <= have:
            return
        if self.pos >= have:   # after a skip past the buffer: start a fresh buffer at pos
            self.fh.seek(self.pos)
            self.buf = self.fh.read(max(self.CHUNK, n))
        else:                  # keep the unread tail, read enough for n bytes (at least a chunk)
            keep = self.buf[self.pos - self.base:]
            self.fh.seek(have)
            self.buf = keep + self.fh.read(max(self.CHUNK, end - have))
        self.base = self.pos
        if self.base + len(self.buf) < end:
            raise GGUFError(f"file ends inside the header (needed {n} bytes at offset {self.pos})")

    def raw(self, n):
        self._need(n)
        i = self.pos - self.base
        self.pos += n
        return self.buf[i:i + n]

    def unpack(self, code, count=1):
        size = struct.calcsize(code) * count
        self._need(size)
        i = self.pos - self.base
        self.pos += size
        return struct.unpack_from(f"{self.order}{count}{code}", self.buf, i)

    def one(self, code):
        return self.unpack(code)[0]

    def skip(self, n):
        self.pos += n

    def string(self):
        n = self.one("Q")
        if n > MAX_STRING:
            raise GGUFError(f"string length {n} too long at offset {self.pos - 8}")
        b = self.raw(n)
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError:
            return b.decode("utf-8", "replace")

    def skip_strings(self, count):
        for _ in range(count):
            n = self.one("Q")
            if n > MAX_STRING:
                raise GGUFError(f"string length {n} too long at offset {self.pos - 8}")
            self._need(n)
            self.pos += n


def _read_value(r, vtype, load_big):
    """Return (value, type string) for one metadata value."""
    if vtype not in VALUE_TYPES:
        raise GGUFError(f"unknown metadata value type {vtype} at offset {r.pos}")
    name, code, size = VALUE_TYPES[vtype]
    if code is not None:
        return r.one(code), name
    if vtype == 8:
        return r.string(), "string"
    # array
    itype = r.one("I")
    n = r.one("Q")
    if n > MAX_ITEMS:
        raise GGUFError(f"array length {n} too long")
    if itype not in VALUE_TYPES:
        raise GGUFError(f"unknown array item type {itype}")
    iname, icode, isize = VALUE_TYPES[itype]
    if not load_big and n > BIG_ARRAY and itype != 9:
        if icode is not None:
            r.skip(n * isize)
        else:
            r.skip_strings(n)
        return SkippedArray(iname, n), f"array[{iname}]"
    if icode is not None:
        vals = list(r.unpack(icode, n)) if n else []
        return vals, f"array[{iname}]"
    if itype == 8:
        return [r.string() for _ in range(n)], "array[string]"
    # nested arrays
    vals = []
    sub = f"array[{iname}]"
    for _ in range(n):
        v, t = _read_value(r, 9, load_big)
        vals.append(v)
        sub = t
    return vals, f"array[{sub}]"


def read_gguf(path, load_big_arrays=True):
    """Read a GGUF file's header and tensor table. Raises GGUFError if it is not a GGUF file we can read."""
    path = os.fspath(path)
    gf = GGUFFile(path)
    gf.file_size = os.path.getsize(path)
    with open(path, "rb") as fh:
        head = fh.read(8)
        if len(head) < 8 or head[:4] != GGUF_MAGIC:
            raise GGUFError("not a GGUF file (no GGUF magic bytes)")
        version = struct.unpack("<I", head[4:])[0]
        order = "<"
        if version & 0xFFFF == 0:   # written for the other byte order
            order = ">"
            version = struct.unpack(">I", head[4:])[0]
        if version not in (2, 3):
            raise GGUFError(f"GGUF version {version} is not supported (only 2 and 3)")
        gf.version = version
        gf.byte_order = order
        r = _Reader(fh, order)
        r.pos = 8
        gf.tensor_count, gf.kv_count = r.unpack("Q", 2)
        if gf.tensor_count > MAX_ITEMS or gf.kv_count > MAX_ITEMS:
            raise GGUFError("tensor or metadata count too large")
        for _ in range(gf.kv_count):
            key = r.string()
            vtype = r.one("I")
            if key in gf.kv:
                raise GGUFError(f"duplicate metadata key {key}")
            val, tname = _read_value(r, vtype, load_big_arrays)
            gf.kv[key] = val
            gf.kv_types[key] = tname
            if vtype == 9:
                gf.array_lengths[key] = len(val)
        raw = []
        for _ in range(gf.tensor_count):
            name = r.string()
            n_dims = r.one("I")
            if n_dims > MAX_DIMS:
                raise GGUFError(f"tensor {name} has {n_dims} dimensions (most is {MAX_DIMS})")
            dims = list(r.unpack("Q", n_dims)) if n_dims else []
            type_id = r.one("I")
            rel = r.one("Q")
            raw.append((name, dims, type_id, rel))
        gf.header_size = r.pos
    if "general.alignment" in gf.kv:
        if gf.kv_types["general.alignment"] != "uint32":
            raise GGUFError("general.alignment must be a uint32")
        a = gf.kv["general.alignment"]
        if a == 0 or a & (a - 1):
            raise GGUFError(f"general.alignment {a} is not a power of two")
        gf.alignment = a
    pad = gf.header_size % gf.alignment
    gf.data_offset = gf.header_size + (gf.alignment - pad if pad else 0)
    for name, dims, type_id, rel in raw:
        if name in gf.by_name:
            raise GGUFError(f"duplicate tensor {name}")
        t = TensorInfo(name, dims, type_id, rel, gf.data_offset)
        gf.tensors.append(t)
        gf.by_name[name] = t
    return gf


def read_tensor_bytes(gf, t, start, length):
    """Raw bytes of a tensor's data: `length` bytes starting `start` bytes into the tensor."""
    if t.n_bytes is not None and start + length > t.n_bytes:
        raise GGUFError(f"read past the end of {t.name}")
    with open(gf.path, "rb") as fh:
        fh.seek(t.offset + start)
        b = fh.read(length)
    if len(b) != length:
        raise GGUFError(f"file ends inside tensor {t.name} (is the file complete?)")
    return b


def value_to_json(v):
    """Metadata value as plain JSON (skipped arrays become {"not_loaded": true, "length": n, ...})."""
    if isinstance(v, SkippedArray):
        return v.to_dict()
    if isinstance(v, list):
        return [value_to_json(x) for x in v]
    if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
        return str(v)
    return v
