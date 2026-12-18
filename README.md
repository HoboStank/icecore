<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <img alt="icecore: see inside any AI model while it runs, and fit it to your GPU" src="assets/banner-light.svg">
</picture>

# icecore

**Most people think AI needs a data centre and is a black box. icecore runs it on your PC and opens it up.**

See inside an AI model file on your own PC: every layer, every table, down to one neuron's weights. Follow one word
through the model, see how its numbers are packed, chat with it and watch the card work, and compare your fine-tune with
the model you started from.

**Real numbers only.** Every number on screen is either *read* from your model file, *measured* on your PC, or *worked
out* from those (hover it to see the sum). If your PC can't give a number, icecore says "not available on this machine"
instead of guessing.

It works with GGUF files: the format used by llama.cpp, Ollama and LM Studio. Llama, Qwen 2 / 2.5 / 3 (and the Qwen 3
mixture of experts), Gemma 3, Phi and Qwen4 come with plain-English explanations. Any other GGUF opens too: every table
is shown, and the parts icecore can't explain yet say so.

[![Watch the icecore tutorial (6 min)](docs/screens/video-thumb.jpg)](https://github.com/HoboStank/icecore/releases/download/v1.0.0/icecore-v1-tutorial.mp4)

*The 6 minute tutorial: setting it up from scratch and every page (mp4, 40 MB: click to download it). The voice is
a clone of mine, made locally on my PC. It still needs a touch-up, so bear with me; the captions are correct.*

> Status: version 1.4.0, with the building: a home screen and a room for every one of its twelve floors, the tapes (two
> real coding agents, replayed call by call), and fixes from testers on their own PCs. Windows and Linux. Mac comes later.
> Only a few PCs have tried icecore so far, so see "Tested so far" below, and please tell us how it goes on yours.

## Start it

1. From the **Releases** page, download the start script for your system: `icecore-windows.bat` or `icecore-linux.sh`.
2. **Windows:** double-click `icecore-windows.bat`.
   **Linux:** open a terminal in the folder and run `bash icecore-linux.sh`.
3. Your browser opens icecore on the **Building**, its home screen, with the first model it found. On the **Start**
   page, pick another one, or add a file.

The first run sets everything up in one folder and needs the internet once. It downloads three things, and checks each
against its published fingerprint (`sha256`) before using it:

- `uv`, which brings its own copy of Python,
- the icecore helper,
- the official llama.cpp build for your graphics card: NVIDIA (CUDA), other cards through Vulkan, or the CPU if there is
  no card. The CUDA build is first tested with a small calculation on your card. If that fails (some older NVIDIA cards
  need a newer driver for it), icecore says so and uses the Vulkan build. To choose yourself, set `ICECORE_BACKEND` to
  `cuda`, `vulkan` or `cpu` before you start the script.

The first run also puts an icecore shortcut on your desktop (and, on Linux, in your apps menu), so later you can start it
from there. Later runs just start it, offline. No admin rights are needed, and nothing else is installed.
Set `ICECORE_NO_SHORTCUT=1` before the first run if you don't want the shortcut.

**Windows:** llama.cpp needs Microsoft's Visual C++ runtime. Most PCs already have it (games and many apps install
it). If yours doesn't, the start script stops before downloading anything and gives you Microsoft's link. Install it
(that installer, from Microsoft, asks for admin rights), then run the script again.

## "Do you want to run this?"

Windows may warn that `icecore-windows.bat` comes from an unknown publisher. That's because it isn't signed: signing costs
money every year, and icecore is free. The script is short plain text and all of icecore's code is in this repository,
so you can read it (or ask someone you trust to) and decide for yourself.

## Nothing leaves your PC

- The helper only listens on `127.0.0.1`, so no other computer can reach it, and it refuses web pages from other sites.
- After the first-run downloads it only goes online when you click a download button in it. Today there is one: the
  tapes on floor 9 (0.6 MB of public files from Hugging Face, each pinned by its sha256). It sends nothing anywhere:
  no account, no telemetry.
- It writes every connection it makes (and every name it looks up) to `logs/connections.log` in its folder, and the
  Start page shows the count.

## Remove it

Everything lives in one folder: `%LOCALAPPDATA%\icecore` on Windows, `~/.local/share/icecore` on Linux. Close icecore's
window, delete that folder and the icecore shortcut on your desktop (on Linux also
`~/.local/share/applications/icecore.desktop`): that's all. Your model files are never moved or changed.

## Tested so far

icecore is new and has been tested properly on two PCs:

- Windows 11 with an NVIDIA RTX 5090: llama.cpp's CUDA, Vulkan and CPU builds, and the CUDA and CPU builds in Ubuntu
  24.04 under WSL. Models from 7 families opened, loaded and answered: Llama, Qwen 2 / 2.5, Qwen 3, the Qwen 3 mixture
  of experts, Gemma 3, Phi and Qwen4.
- A tester's Linux PC (Ubuntu 26.04) with three Quadro RTX 4000 cards (8 GB each), one card at a time: the Vulkan build
  worked, last tested with 1.3.0, and so did the CPU build with 1.0.0. The CUDA build can't compute on those cards with
  their driver (595, issue #4). That is why icecore tests the CUDA build on your card before using it, and moves to Vulkan
  by itself if it fails. It did the same on two more older cards, an RTX 2070 laptop (issue #30) and a GTX 960M (issue #42),
  and Vulkan worked on both.

On a third PC, an Ubuntu server with an RTX 3060, icecore 1.0.1 didn't find the card and used the CPU build. We don't know
why yet (issue #6).

Since 1.1, a model that is bigger than your card's memory is split between the card and normal memory, the way llama.cpp's
fit calculator plans it, for Live and for Follow one word. That was tested on one of those 8 GB cards with
Qwen3 30B A3B. With 1.3.0 and an 18.6 GB file: 14.3 tokens a second with Live off and 13.0 with Live on (issue #3). With
1.1 and a 14.7 GB file: about 10 with Live off, and 8 to 9 with Live on. The 18.6 GB file also worked on the RTX 5090 told
to use only about 7 GB.

If a big model never finishes loading, or your PC runs short of memory while it loads, try loading it without memory
mapping. Normally llama.cpp maps the model file and the system reads its pieces in as they are needed. With
`ICECORE_NO_MMAP=1` it reads the whole file into memory once instead. That helped a tester load a 35B model on a 24 GB
card on Windows (issue #23), together with a bigger page file. Set it before you start icecore:

- Windows (Command Prompt): `set ICECORE_NO_MMAP=1`, then `icecore-windows.bat`
- Windows (PowerShell): `$env:ICECORE_NO_MMAP=1`, then `.\icecore-windows.bat`
- Linux: `ICECORE_NO_MMAP=1 bash icecore-linux.sh`

It applies to everything that loads a model: Live, Follow one word, chat and the floors that run one.

It trades load time for memory. On an RTX 3090 24 GB with 48 GB of RAM, Qwen4-35B-A3B UD-Q4_K_M with 16 layers on the
card took 59.4 s to load with the switch and 26.0 s without, and the lowest free RAM while loading was 22.8 GiB with it
and 14.4 GiB without (issue #23). Both loaded and answered.

Known limit: with several cards, the fit calculator can spread a model over them. icecore can't follow such a plan yet. It
then tells you how to use one card.

Not tested yet, and where you can help:

- AMD and Intel cards (icecore uses llama.cpp's Vulkan build for them),
- other NVIDIA cards and drivers, above all the older ones,
- a fresh Windows without Microsoft's C++ runtime (icecore checks for it and says what to get, but no fresh PC has
  tried it yet).

**To test it on your card:** go to **Issues > New issue > Tester: my card**. The form has the steps (about 15
minutes) and is mostly tick boxes. One card, one issue: if your card already has one, add a comment there instead.
Something broken? Use the **Something is broken** form and add the start log. More ways to help:
[CONTRIBUTING.md](CONTRIBUTING.md).

## What's inside

| Page | What it shows |
|---|---|
| Building | the home screen: local AI drawn as twelve floors, from your machine to the inspector on the roof, with one prompt carried up through them; click a floor for its own room, with your model's real numbers |
| Start | your machine (measured) and the models on it, and whether each fits, from llama.cpp's own fit calculator |
| Explore | the whole model, then a layer, a part, an expert, and one neuron's real weights; with Live on, the parts the model really uses light up as it writes |
| Follow one word | your words traced through the model on your PC: each layer's output, the experts the router picked, the next-word scores |
| How it's stored | one real block of your file, decoded byte by byte, with the rounding step of every number |
| Your project | your file compared with its starting model, table by table; a LoRA adapter's targets |
| Quiz | questions built from your model's own file |
| The dice tray | how the next word is picked: your model's real chances, each of llama.cpp's samplers one at a time, and the die itself (floor 7, or from Live's next-word box) |
| The tapes | two real coding agents, Pi and Mistral Vibe, around the same open model on the same task, replayed call by call from the Harness Leaderboard's public runs: every call's prompt size, the tools it called, what it wrote and what came back, and the tests' verdict at the end; ⏭ jumps there, and `#/tapes?at=end` opens the room there. ❄ marks where a harness cut its history to a summary, and shows what it kept (floor 9; the runs download when you click) |
| Start here | what icecore is, how to start it, how to remove it, and why nothing leaves your PC |

### Live

Live is a switch at the top of Explore. Switch it on, ask the model something, and watch: first the words of your
question, as the model reads them, then each word it writes climbs the model, and every layer lights up the experts
its router really picked for that word. Pause on any word
and open a layer, its experts or one expert to see what that word did there. Every answer is kept on your PC, so
you can replay it word by word later, even with Live off: the ↻ button next to the switch plays it again with the
picks of the run that wrote it, and nothing is loaded.

Live makes the model write more slowly. To show you each router's choice, the engine pauses at every router, for
every word, so icecore can read what it picked. The answer is word for word the same either way. The bar at the
bottom shows both speeds, measured on your PC when you switch Live on. On an RTX 5090, Qwen3 30B A3B (48 routers)
wrote about 345 tokens a second with Live off and about 190 with Live on; a small model without experts slowed
down by only 2 to 4%. A model that is partly in normal memory writes more slowly, with Live on or off. Switching Live off
unloads the model.

## Help make it better

Beginner or expert, you can help, and most of it needs no code: test it on your card, report a bug, suggest an idea
or ask a question. Each has its own form under **Issues** > **New issue**. To write code, see
[CONTRIBUTING.md](CONTRIBUTING.md). Everyone who helps is listed in [CONTRIBUTORS.md](CONTRIBUTORS.md).

**Talk about it:** questions, ideas and your setups are welcome in the icecore Facebook group,
[icecore: local AI lab](https://www.facebook.com/groups/icecorelab). Bugs and test reports go in **Issues**, so they don't get lost in a feed.

## Support icecore

icecore is free. If it's useful to you, you can support the work on it with a one-time tip or a small monthly amount. It's
a thank-you, not a purchase. Testing icecore on your card helps just as much as money.

<a href="https://github.com/sponsors/HoboStank"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/support/github-sponsors-dark.svg"><img alt="Sponsor on GitHub" src="assets/support/github-sponsors-light.svg"></picture></a>
<a href="https://ko-fi.com/icecore"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/support/ko-fi-dark.svg"><img alt="Tip on Ko-fi" src="assets/support/ko-fi-light.svg"></picture></a>

## For developers

- `helper/`: the local helper (Python, standard library only), serving the pages and a JSON API on 127.0.0.1.
- `web/src/`: the pages; `python tools/build.py` builds `web/dist/index.html` and runs the checks: a private-word check, and
  an audit in a headless browser that fails the build on any number without its kind or any made-up value.
- `probe/`: `icecore-probe`, a small C++ program on llama.cpp's official libraries that traces a prompt layer by layer.
- `tools/check_*.py`: the checks behind each pass mark (block maps, weights, quiz, fit and load, screens, offline).
- `tools/make_font.py` and `tools/make_icons.py`: icecore's own font (Icecore Facet: straight strokes, cut facets, no
  curves) and its icon, both drawn in code so you can change and rebuild them. The built files are committed.
- Tests: `uv run --group dev pytest -q`. More in `docs/ARCHITECTURE.md`.

Licence: MIT. Other people's work that icecore uses or downloads: [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
