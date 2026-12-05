<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <img alt="icecore: see inside any AI model while it runs, and fit it to your GPU" src="assets/banner-light.svg">
</picture>

**Coming soon.** Nothing to download yet. This page is here so you know whats coming, and so you can put your hand up to help test later.

## What icecore is

My long term lab for running AI models on your own GPU, and understanding them while you do it.

- see everything inside a model, live, while it runs
- tune it to fit the card you actually have
- learn how it all works by doing it, on interactive visual pages instead of a textbook

The name comes from ice cores. Scientists drill one out of a glacier and can see every layer of its history. Here its every layer of the model, out in the open.

## Where its heading

No dates and no promises, but this is where I want to take it:

- more models, and switching between them easily
- as many GPUs as possible, not just mine
- a chat box where you talk to the model you are tuning, and it does the tuning work on itself
- one day, fully automatic: point it at a model and a card and it finds the best setup by itself

## First up: Qwen4-35B-A3B on one RTX 5090

Qwen4-35B-A3B is a mixture of experts model. Each layer has 256 experts but each token only uses 8 of them, so most of the model sits idle at any one moment.

So I wrote a patch for llama.cpp where the GPU runs its own expert cache. The experts it uses most stay on the card, the rest wait in RAM, and the GPU fetches what it needs by itself without stopping to ask the CPU. That way half or even a quarter of the experts can live in RAM, which frees up a lot of GPU memory.

My PC: RTX 5090 (32 GB), 64 GB DDR5, Ryzen 9800X3D.

Half the experts in RAM:
- writes at about 170 tokens/s (all experts on the GPU: 188-194)
- 9 GiB of VRAM freed
- 31% faster than llama.cpp's own expert cache with the same memory
- same answers token for token as all-on-GPU, when both read one token at a time

The full context window on one card:
- the model can read up to 1,048,576 tokens, which normally doesnt fit on a 5090
- with a quarter of the experts on the GPU and an 8-bit context, it fits
- the test: a made-up town diary of 1,045,078 tokens with 5 hidden codes in it. It found all 5

The catches, because there always are some:
- reading that 1M token prompt took 11.5 minutes (about 1,500 tokens/s, vs 6,500 with everything on the card)
- the 8-bit context makes writing after a long prompt about a third slower

## Coming first

- the engine patch for llama.cpp
- the harness I test it with (every plan and pass mark written down before the run, fails included)
- the visual pages, including a live view where you can watch the cache work while the model runs

## Want to help test?

Not yet, but soon. Right now everything runs on my one PC, and at some point I will need people with other cards.

If you want in, open an issue titled "Tester: your GPU" (for example "Tester: RTX 3090 24 GB"). No commitment, I will reach out when theres something to try.

## Why

This is a learning project. I am not a master dev, I build with Claude and I want to understand how these models actually run on a home PC by pushing one card as far as it goes.

If you spot something I got wrong, open an issue, I would love to hear it

## Licence

MIT, same as llama.cpp.
