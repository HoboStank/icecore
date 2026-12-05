"""M3-2 fixture: a tiny GGUF of an architecture no program knows ("madeuparch"), with some tables named the usual way
and some named in ways icecore has never seen. The generic view must open it and show every table.

    uv run --group dev python tools/make_unknown_fixture.py OUT.gguf
"""
import sys

import numpy as np
import gguf

w = gguf.GGUFWriter(sys.argv[1], "madeuparch")
w.add_string("general.name", "Made-up test model")
w.add_uint32("madeuparch.block_count", 3)
w.add_uint32("madeuparch.embedding_length", 16)
w.add_uint32("madeuparch.context_length", 128)
w.add_uint32("madeuparch.wobble_factor", 7)
w.add_token_list([f"t{i}" for i in range(32)])
v = lambda *s: (np.arange(int(np.prod(s)), dtype=np.float32).reshape(s) % 5 - 2) / 10   # fixed values, no RNG
w.add_tensor("token_embd.weight", v(32, 16))
for il in range(3):
    w.add_tensor(f"blk.{il}.attn_norm.weight", v(16))
    w.add_tensor(f"blk.{il}.attn_q.weight", v(16, 16))
    w.add_tensor(f"blk.{il}.wobble_mixer.weight", v(8, 16))        # a part nobody knows
    w.add_tensor(f"blk.{il}.ffn_up.weight", v(32, 16))
    w.add_tensor(f"blk.{il}.ffn_down.weight", v(16, 32))
w.add_tensor("swirl_bank.weight", v(4, 16))                       # a global table nobody knows
w.add_tensor("output_norm.weight", v(16))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(sys.argv[1])
