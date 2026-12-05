# icecore V1: how the parts fit (developer notes)

The REAL rule: every number on a page is one of three kinds, and says which:
`read` (from the model file), `measured` (on this machine), `worked` (worked out from read or measured numbers, with
the sum shown). If a number can't be one of these on a machine, the page says "not available on this machine".
No random-number generator in page code, never a guess.

## Layout
```
icecore-windows.bat, icecore-linux.sh   start scripts (first run sets up one folder, later runs just start)
pins.json                               pinned downloads: uv, llama.cpp build, icecore-probe; url + sha256 each
pyproject.toml                          the helper package (runtime: Python standard library only)
helper/icecore/                         the helper (Python, serves on 127.0.0.1 only)
  __main__.py   start: python -m icecore [--port N] [--home DIR] [--no-browser]
  server.py     HTTP server + JSON API (/api/...) + serves web/dist/index.html
  gguf.py       GGUF reader (header, metadata, tensor table; never loads weights)
  dequant.py    decode real rows / blocks of a tensor (byte-exact against the gguf package)
  classify.py   model / vision helper / MTP draft / imatrix / LoRA adapter, from the header
  finder.py     finds GGUF files: Ollama store, LM Studio, Hugging Face cache, Downloads, user-added paths
  machine.py    OS, CPU, RAM, disk; cards from `llama-server --list-devices`; NVML (NVIDIA only) for busy/temp
  fit.py        what fits, from llama.cpp's own `llama-fit-params`
  runner.py     starts/stops llama-server (chat, Live) on 127.0.0.1
  probe.py      runs icecore-probe (trace, weights, diff, tokenize)
  netlog.py     the helper's own connection log (every outgoing connection, with reason)
probe/                                  icecore-probe (C++, llama.cpp library at the pinned build)
web/src/                                the pages (template, css, js); tools/build.py makes web/dist/index.html
tools/check_forbidden.py                fails the build on private words (M0-2)
tools/check_real.py                     fails the build on RNGs, "PRETEND", or a number without its kind (M7-1)
tests/                                  pytest
```

## Python interfaces (helper/icecore)
```python
# gguf.py
def is_gguf(path) -> bool                      # magic bytes b"GGUF" (Ollama blobs have no .gguf ending)
def read_gguf(path, load_big_arrays=True) -> GGUFFile
class TensorInfo:  name: str; shape: list[int]  # ggml order (ne0 first), same as gguf.GGUFReader .shape
                   type_name: str; type_id: int; offset: int  # absolute file offset of the data
                   n_elements: int; n_bytes: int
class GGUFFile:    path; version; alignment; data_offset; file_size
                   kv: dict[str, value]; kv_types: dict[str, str]; tensors: list[TensorInfo]; by_name: dict
                   arch -> str (general.architecture)
# dequant.py
def read_rows(gf, tensor_name, rows: list[int]) -> list[list[float]]   # row = ne0 values
def read_block(gf, tensor_name, block_index) -> dict    # raw bytes (hex), decoded fields, the values
# classify.py
def classify(gf) -> dict  # {"kind": "model"|"vision-helper"|"mtp-draft"|"imatrix"|"lora"|"unknown", "why": str, ...}
# finder.py
def find_models(extra_paths=()) -> dict  # {"models": [...], "helpers": [...], "unmatched_helpers": [...]}
# machine.py
def read_machine(llama_dir=None) -> dict  # every value: {"value": v, "kind": "measured", "how": "..."} or
                                          # {"value": None, "kind": "not-available", "why": "..."}
```

## Pinned llama.cpp
Build `b13019` (ggml-org/llama.cpp release). Assets and sha256 come from GitHub's release listing; see pins.json.
Windows: `llama-b13019-bin-win-cuda-13.5-x64.zip` + `cudart-llama-bin-win-cuda-13.5-x64.zip` (NVIDIA),
`llama-b13019-bin-win-vulkan-x64.zip`, `llama-b13019-bin-win-cpu-x64.zip`.
Linux: `llama-b13019-bin-ubuntu-cuda-13.5-x64.tar.gz` (+ cudart), `-ubuntu-vulkan-x64`, `-ubuntu-x64`.

## Install folder
Windows `%LOCALAPPDATA%\icecore`, Linux `~/.local/share/icecore`; override with env `ICECORE_HOME` (tests).
```
<home>/uv/          uv binary
<home>/app/         the helper + pages (from the release, or a local checkout with ICECORE_SOURCE)
<home>/llama/       llama.cpp build (one backend)
<home>/probe/       icecore-probe
<home>/logs/        start log, helper log, connection log
<home>/data/        user notes, project logs, settings
```
