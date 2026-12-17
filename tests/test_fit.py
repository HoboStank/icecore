"""What icecore says when llama.cpp's fit calculator gives no answer (#46): "close other programs" only when nothing fits,
and the real reason when it could not start, crashed or could not read the file.

The outputs below are what llama-fit-params b13019 (CPU builds for Windows and Ubuntu) printed, with the paths made short."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "helper"))
from icecore import api, fit, live, probe, winrt  # noqa: E402

CARD = "0.00.100.000 I llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 3060) (0000:01:00.0) - 11900 MiB free"
LINUX = (fit.EXE + ": error while loading shared libraries: libgomp.so.1: cannot open shared object file: No such file or directory")
NOTHING_FITS = """\
0.00.900.646 I common_params_fit_impl: projected to use 766 MiB of host memory vs. 63092 MiB of total host memory
0.00.900.663 I common_params_fit_impl: cannot meet free memory target of 9000000 MiB, need to reduce device memory by 8937673 MiB
0.00.900.666 I common_params_fit_impl: context size set by user to 2048 -> no change
0.00.901.428 W common_fit_params: failed to fit params to free device memory: was unable to fit model into system memory by reducing context, abort
0.00.901.437 I common_fit_params: fitting params to free memory took 0.77 seconds
0.00.901.440 E llama_fit_params: failed to fit CLI arguments to free memory, exiting..."""
CUT_SHORT = NOTHING_FITS.split("0.00.901.428")[0] + "0.00.901.428"
BROKEN_FILE = """\
0.00.065.182 E gguf_init_from_reader: invalid magic characters: 'not ', expected 'GGUF'
0.00.065.321 E llama_model_load: error loading model: llama_model_loader: failed to load model from bad.gguf
0.00.065.332 E llama_model_load_from_file_impl: failed to load model
0.00.065.405 E common_fit_params: encountered an error while trying to fit params to free device memory: failed to load model
0.00.065.417 I common_fit_params: fitting params to free memory took 0.01 seconds
0.00.065.420 E llama_fit_params: failed to fit CLI arguments to free memory, exiting..."""


@pytest.fixture
def calculator(tmp_path, monkeypatch):
    """calculator((exit code, what it printed), ...): what each run of it does, the last one again and again. -> the runs"""
    (tmp_path / fit.EXE).write_text("")
    monkeypatch.setattr(winrt, "missing", lambda *dirs, **k: [])
    monkeypatch.setattr(probe, "find_probe", lambda home=None: "icecore-probe")
    monkeypatch.setattr(probe, "find_llama_dir", lambda home=None, exe=None: str(tmp_path))

    def install(*answers):
        runs = []

        def run(cmd, **k):
            code, said = answers[min(len(runs), len(answers) - 1)]
            runs.append(cmd)
            if isinstance(code, OSError):
                raise code
            return subprocess.CompletedProcess(cmd, code, "", said)
        monkeypatch.setattr(fit.subprocess, "run", run)
        return runs
    install.dir = str(tmp_path)
    return install


def said_by_live(calculator):
    with pytest.raises(live.LiveError) as e:
        live.plan("home", calculator.dir, "m.gguf", 8192)
    return str(e.value)


@pytest.mark.parametrize("code, printed, want", [
    (127, LINUX, "could not start: error while loading shared libraries: libgomp.so.1: cannot open shared object file"),      # Linux
    (0xC0000135, "", "could not start: Windows did not find a DLL it needs (exit code 0xC0000135)"),                          # Windows
    (-1073741515, "", "could not start: Windows did not find a DLL it needs (exit code 0xC0000135)"),        # the same code, signed
    (0xC000012F, "", "could not start: a DLL it needs is damaged or of the wrong kind (exit code 0xC000012F)"),
    (PermissionError(13, "Permission denied"), "", "could not start: Permission denied"),
    (-11, CARD, "crashed (exit code -11). Its last line: " + CARD),
    (0xC0000005, "", "crashed (exit code 0xC0000005)"),
    (1, BROKEN_FILE, "(exit code 1): gguf_init_from_reader: invalid magic characters: 'not ', expected 'GGUF'"),
    (1, "error: invalid argument: --new", "(exit code 1): error: invalid argument: --new"),
])
def test_a_calculator_that_gave_no_answer_says_why(calculator, code, printed, want):
    calculator((code, printed))
    said = said_by_live(calculator)
    assert want in said and said.startswith("llama.cpp's fit calculator ")
    assert "no settings that fit" not in said and "Close other programs" not in said
    assert want in fit.fit(calculator.dir, "m.gguf")["why"]             # and so does the Fit job on its own


def test_a_missing_visual_c_runtime_says_where_to_get_it(calculator, monkeypatch):
    monkeypatch.setattr(winrt, "missing", lambda *dirs, **k: ["msvcp140.dll"])
    calculator((0xC0000135, ""))
    assert winrt.URL in said_by_live(calculator)


def test_only_a_real_no_fit_says_to_close_other_programs(calculator):
    runs = calculator((1, NOTHING_FITS))
    assert fit.fit(calculator.dir, "m.gguf")["why"] is None and len(runs) == 1
    said = said_by_live(calculator)
    assert "found no settings that fit" in said and "Close other programs" in said


def test_a_log_that_was_cut_short_is_asked_again(calculator):
    """llama.cpp leaves without waiting for its log: the line that tells "nothing fits" from an error can be missing."""
    runs = calculator((1, CUT_SHORT), (1, NOTHING_FITS))
    assert "Close other programs" in said_by_live(calculator) and len(runs) == 2
    runs = calculator((1, CUT_SHORT))
    said = said_by_live(calculator)
    assert "before it could say why (exit code 1). Try again." in said and "Close other programs" not in said and len(runs) == 3


def test_follow_one_word_never_guesses_after_a_crash(calculator):
    calculator((127, LINUX))                        # it never ran: the trace goes on, and the probe names the library itself
    assert api.trace_settings("home", "m.gguf", "x") == {}
    calculator((-11, CARD))                         # it had found a card: no plan, so not the whole model on that card
    with pytest.raises(live.LiveError) as e:
        api.trace_settings("home", "m.gguf", "x", live_on=True)
    assert "crashed" in str(e.value) and "switch it off" not in str(e.value)
