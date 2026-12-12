# Third-party notices

icecore's own code is under the MIT licence in [LICENSE](LICENSE). This file covers other people's work.

## Inside icecore-probe

`icecore-probe` is compiled against llama.cpp's public header files (`ggml.h`, `ggml-backend.h`, `gguf.h` and
`llama.h`, from llama.cpp release b13019). At run time it uses the libraries of the official llama.cpp release, which
the start script downloads from llama.cpp's own release page. llama.cpp's licence:

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Downloaded by the start scripts, not shipped with icecore

The start scripts download these from their publishers' own release pages, each pinned by version and sha256 in
[pins.json](pins.json). Each comes with, and is covered by, its own licence:

- llama.cpp (MIT): https://github.com/ggml-org/llama.cpp
- uv (MIT or Apache-2.0): https://github.com/astral-sh/uv. uv then installs Python and the Python packages listed in
  `uv.lock`, each under its own licence.

## Downloaded when you click for them, not shipped with icecore

- The tapes (floor 9): runs from the Harness Leaderboard's public bucket on Hugging Face
  (https://huggingface.co/spaces/harness-hub/harness-leaderboard), under the Apache License 2.0 in that bucket's
  `LICENSE`. icecore ships only the list of runs and each file's size and sha256; the files themselves are downloaded
  from Hugging Face when you click Download on the page, and shown as they are.
