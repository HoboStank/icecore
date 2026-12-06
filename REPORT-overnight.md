# icecore V1: overnight report (6 Dec)

The overnight build covered M0 to M7-3 of the V1 plan and stopped before M7-4, as planned. Each mark below is PASS,
FAIL or BLOCKED, with the proof that decided it. Proof files with PC paths are kept in the private lab, under
`runs/icecore/<mark>/`, and not in this repository. Speeds are reported for information only and are never used as a
mark.

**Totals, of the 28 marks from M0-1 to M7-3:** 25 PASS (M1-4 on Windows only; its Linux half waits on CI). 1 FAIL:
M3-4, fixed after its two tries, and the full rerun now passes. 2 BLOCKED by GitHub Actions: M0-4 and M2-3.

## Marks

| Mark | Result | Proof |
|---|---|---|
| M0-1 private repo, fresh history, MIT | PASS | `gh`: visibility PRIVATE; the first commit has no older history; LICENSE |
| M0-2 private-word check on every build | PASS | `tools/check_forbidden.py`: a clean repo gives 0 hits and exit 0; a planted word gives 1 hit and exit 1; the tests check every word. Last run: 78 files, 0 hits |
| M0-3 built-in example from the stock Qwen4 header | PASS | `data/demo/`: name "Qwen4 35B A3B", apache-2.0, 882 tables, 36,007,915,136 bytes, read from the header only |
| M0-4 CI green on Windows and Linux | **BLOCKED** | Every Actions run ends in `startup_failure` with 0 jobs, though both workflow files parse. Another private repo has done the same since 22 Nov. Most likely private-repo Actions minutes or billing. **Needs Hobo** |
| M1-1 GGUF reader = `gguf` package | PASS | 226 of 226 GGUF files on the PC (222 unique; hardlinked sets counted once) |
| M1-2 helper files classified | PASS | 3 of 3 helpers (image helper, MTP draft, imatrix), 2 of 2 models |
| M1-3 machine read | PASS | card 32,607 MiB, the same as nvidia-smi; RAM 66,157,727,744 bytes, the same as Windows |
| M1-4 icecore-probe builds; `tokenize` = `llama-tokenize` | PASS on Windows | 30 of 30 sentences on Windows x64. The Linux x64 build waits on CI (M0-4) |
| M2-1 first run into an empty folder | PASS | the real `icecore-windows.bat` downloaded uv, the helper and the CUDA build, logged "sha256 OK" for each before using it, and the helper answered |
| M2-2 sha256 checks; a wrong one is refused | PASS | the pins equal GitHub's published digests. The script, made to expect a wrong sha256 for uv, printed REFUSED, deleted the file and unpacked nothing |
| M2-3 Linux headless set-up in CI | **BLOCKED** | waits on M0-4 |
| M2-4 "fits" from llama.cpp's fit calculator; loads with it | PASS 7 of 7 | each model loaded with `llama-fit-params`' own settings and answered (Qwen4: `-c 338432 -ngl -1`, loaded in 97.3 s) |
| M3-1 block map per family | PASS 7 of 7 | layers, dense or experts, and attention kinds, all per llama.cpp's own rules (Qwen4: 30 linear + 10 attention). Phi-3's window and numeric window periods were found and fixed |
| M3-2 unknown architecture opens | PASS | a made-up architecture opens in the generic view: 18 of 18 tables shown, 0 page errors |
| M3-3 neuron weights = `gguf` package | PASS | Q4_K, Q5_0, Q6_K, Q8_0: max difference 0 |
| M3-4 every page fits one screen at 3 sizes | **FAIL** (recorded); fixed after | tries 1 and 2: the neuron page was 8 px too tall at 1366x768 (804 view checks, 3 problems). It was fixed afterwards with denser weight strips. The full rerun after the fix: see "M3-4 rerun" below |
| M4-1 router picks = the lab's expert log | PASS | 30,720 of 30,720 on the same engine build. On the official build, 22,685 of 30,720 were in the same position, because different CUDA kernels break near-ties differently. Explained in the proof |
| M4-2 top next word = llama-server's logprobs | PASS | 10 of 10 prompts on Qwen4 and on Llama, and Gemma too |
| M4-3 the Follow page plays a real trace | PASS | Qwen4 trace on screen; audit: 205 views, 0 numbers without a kind |
| M5-1 storage page = `gguf` package | PASS | Q4_K, Q5_0, Q6_K, Q8_0: max difference 0 |
| M5-2 compare files and a LoRA | PASS | a file against itself: 0 of 291 changed; a 3-table copy: exactly those 3; a LoRA: exactly its 3 targets |
| M5-3 quiz from the file | PASS | 7 families, 77 questions, every answer equal to the file |
| M6-1 writing speed = llama-server's timings | PASS | 10 of 10 replies, to the page's rounding |
| M6-2 memory = the device read | PASS | largest gap 0.10% (2% allowed) |
| M6-3 CPU path says "not available on this machine" | PASS | simulated with a test switch that hides NVIDIA's driver |
| M7-1 the build refuses made-up numbers | PASS | a planted random-number generator, the made-up marker and a bare number each fail the build; the clean build passes. The audit with real models online found 590 problems, all fixed |
| M7-2 offline after the first run | PASS, with one swap | Windows' connection table for the start script's whole process tree over 180 s: 339 samples, 9 processes, 351 rows, 0 to other computers. The helper's own log: 3 connections, all to its llama-server. Turning on the firewall log needs admin, so it was not used |
| M7-3 README and "Start here" | PASS | `README.md` and the Help page |

Extra (not a mark), security:
- llama-server now gets a random key for each start. Its CORS is open, so without a key any web page could use it.
- The helper refuses other host names (DNS rebinding) and posts from other sites.
- A second helper takes the next free port (on Windows, the port is bound exclusively).

### M3-4 rerun

After the fix, `tools/check_screens.py` ran again in full at the three sizes: on the built-in example, and through
the helper on Qwen4 35B A3B, Qwen2.5 0.5B, Gemma 3 1B and the made-up test model. Result: **804 view checks, 0
problems**. No page or pane scrolls, and there are 0 numbers without a kind. Some views shrink themselves to fit; the
smallest zoom is 0.7 at 1366x768. The run took from 11:51:17 to 11:53:28. The mark stays FAIL as recorded, because
the plan allows two tries; the fix holds.

## Screenshots

Every page at 1920x1080, through the helper with the stock Qwen4 35B A3B Q4_K_M file open. They come from the M3-4
rerun. The lab's M3-4 proof folder has every page at all 3 sizes for all 5 runs. Only file names show, never full
paths.

The Follow, Live and Your project shots show each page before you act on it: a headless shot can't press "Trace
it", "Load" or "Compare". Those pages with real results on screen were checked in M4-3 (a Qwen4 trace, 205 views),
M6-1 and M6-2 (a 10-turn chat with live metrics) and M5-2 (the three comparisons).

| | |
|---|---|
| **Start**: this machine (measured) and the models found ![](docs/screens/start.png) | **Start here** (help) ![](docs/screens/help.png) |
| **Explore, whole model**: 40 layers, 10 look-back + 30 fast-memory, experts in every layer ![](docs/screens/model.png) | **Token embedding table** ![](docs/screens/model_embed.png) |
| **Layer 0** ![](docs/screens/layer_0.png) | **Layer 0's 256 experts** ![](docs/screens/layer_0_part_experts.png) |
| **Neuron 0 of expert 3**: its real weights, decoded from Q4_K ![](docs/screens/layer_0_expert_3_neuron_0.png) | **How it's stored**: one real Q4_K block, byte by byte ![](docs/screens/storage.png) |
| **Follow one word** (before a trace) ![](docs/screens/follow.png) | **Your project** ![](docs/screens/project.png) |
| **Live** (before loading) ![](docs/screens/live.png) | **Quiz**: questions built from the file ![](docs/screens/quiz.png) |

## What's left, and the next steps

1. **CI (M0-4, then M1-4 Linux and M2-3).** Hobo's decision (6 Dec): the cause is GitHub billing for private repos,
   and CI will run on the public repo, where Actions is free. So these three marks run when the code reaches the public
   repo (M8), before the release is announced. Once Actions starts jobs there, push any commit (or use
   "Re-run all jobs"). `test.yml` runs the tests on Windows and Linux. `probe.yml` builds icecore-probe for Linux x64,
   runs `tokenize` against `llama-tokenize`, and does the headless Linux first run of `bash icecore-linux.sh` on the
   CPU path.
2. **M3-4:** done after the fix (see the rerun above). On a real 1366x768 laptop screen, check that zoom 0.7 still
   reads well. This is part of M7-4/M7-5.
3. **Release (M8). Rehearsed on 6 Dec; it works on Windows.** `python tools/make_release.py OUT` builds
   `icecore-app.tar.gz` and `icecore-probe-windows-x64.zip`, and two builds give the same bytes. A clean first run
   took 29 s. It used only those files, served from a local stand-in for the release, plus the pinned uv and
   llama.cpp downloads, with no code folder. Every file passed its sha256 check, and icecore then worked end to end:
   pages, real weights, fit, a trace with the installed probe, a load, a chat and the metrics. The exact steps, once
   Hobo says yes:
   0. Set the version to `1.0.0` in `pyproject.toml` and `helper/icecore/__init__.py` (it is `1.0.0.dev0` until then,
      and `make_release.py` refuses to build a real release from a dev version).
   1. Push to the public repo. CI runs the Windows and Linux tests and builds `icecore-probe-linux-x64.tar.gz`.
   2. Run `python tools/build.py`, then `python tools/make_release.py dist`, then make the GitHub release from
      those files and the Linux probe archive.
   3. Put each file's release URL and GitHub's digest into `pins.json` (`icecore`, `icecore-probe`), then run
      `python scripts/sync_pins.py`. Check that the digests equal `dist/SHA256SUMS`.
   4. Attach the two start scripts to the release. Run one clean first run from the real release on Windows, and
      let CI do the same on Linux.
   5. Then announce.
   Risk to watch: llama.cpp's own build and the probe both need Microsoft's C++ runtime, which neither ships. A PC
   without it would fail when loading; M7-5's testers should include one fresh Windows install.
4. **Not decoded yet:** the IQ1, IQ2 and IQ3 quant types and TQ1_0. Their tables still show, but the neuron and
   storage pages say they can't decode them. Done today: F32, F16, BF16, Q4_0 to Q8_0, Q2_K to Q6_K, MXFP4, IQ4_NL,
   IQ4_XS, TQ2_0.
5. **Speeds:** M2-4's Qwen4 figure (2.2 tokens/s) is not representative, because another test ran on the card at
   the same time. A clean speed would come from the Live page on a quiet card.

## Waiting on Hobo

- **GitHub Actions:** decided. CI runs on the public repo (free there), so M0-4, M2-3 and the Linux half of M1-4 run
  at M8, before the release is announced.
- **M7-4, the beginner test:** two to five newcomers, asked only with your yes, each get from the download to
  "Follow one word" on their own model in under 10 minutes, with no help.
- **M7-5, testers:** another NVIDIA card, an AMD card (the Vulkan path) and a real Linux machine run M2-1, M4-2 and
  M6-1.
- **M8, the release:** your yes on the exact README text and on the release before anything goes to the public
  icecore repo. Any Facebook or X post also needs your yes on the exact text.
