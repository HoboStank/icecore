"""Test fixtures for M5-2 (Your project: compare and LoRA), made from a small model already on disk:

  1. a byte-for-byte copy of MODEL with exactly 3 tables changed (one byte flipped inside each table's data);
  2. a LoRA adapter GGUF for MODEL that targets exactly 3 tables (lora_b all zeros, so applying it changes nothing).

    uv run --group dev python tools/make_diff_fixtures.py MODEL.gguf OUT_DIR

Prints the names of the changed tables and the adapter's targets: the answers the page must give.
"""
import json
import os
import shutil
import sys

import numpy as np
import gguf
from gguf import GGUFReader

CHANGE = ["blk.5.attn_q.weight", "blk.10.ffn_down.weight", "output_norm.weight"]
TARGETS = ["blk.0.attn_q.weight", "blk.0.attn_v.weight", "blk.3.ffn_up.weight"]
RANK = 4


def main(model, out):
    os.makedirs(out, exist_ok=True)
    base = os.path.basename(model)[:-5]
    r = GGUFReader(model)
    arch = r.fields["general.architecture"]
    arch = bytes(arch.parts[arch.data[0]]).decode()

    copy = os.path.join(out, base + "-3-changed.gguf")
    shutil.copyfile(model, copy)          # a new file (not a link): changing it can't touch the original
    with open(copy, "r+b") as fh:
        for name in CHANGE:
            t = next(x for x in r.tensors if x.name == name)
            pos = t.data_offset + t.n_bytes // 2
            fh.seek(pos)
            b = fh.read(1)
            fh.seek(pos)
            fh.write(bytes([b[0] ^ 0x01]))
    assert os.stat(copy).st_nlink == 1

    lora = os.path.join(out, base + "-lora-3-targets.gguf")
    w = gguf.GGUFWriter(lora, arch)
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(RANK))
    rng_free = lambda shape, k: (np.arange(np.prod(shape), dtype=np.float32).reshape(shape) % 7 - 3) * 0.001 * k  # fixed values, no RNG
    for i, name in enumerate(TARGETS):
        t = next(x for x in r.tensors if x.name == name)
        n_in, n_out = int(t.shape[0]), int(t.shape[1])       # ggml order: ne0 = inputs, ne1 = outputs
        stem = name[:-len(".weight")]
        w.add_tensor(stem + ".weight.lora_a", rng_free((RANK, n_in), i + 1))      # numpy shape (rank, n_in) -> ne [n_in, rank]
        w.add_tensor(stem + ".weight.lora_b", np.zeros((n_out, RANK), dtype=np.float32))  # ne [rank, n_out]
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(json.dumps({"copy": copy, "changed": CHANGE, "lora": lora, "targets": TARGETS, "rank": RANK}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
