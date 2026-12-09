"""Every building code link into the probe lands on the code its label names.

The probe grows with each floor, so a line number in web/src/floors.js can drift onto other code without any test
failing (it happened to two links). Each label here is held to a piece of text its cited lines must contain."""
import os
import re

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FLOORS = os.path.join(ROOT, "web", "src", "floors.js")

# label (start of it) -> text the cited lines must hold
MUST = {
    "The memory roads, timed": "static road_t road_read(",
    "The probe applies the model's own template": "llama_chat_apply_template",
    "The same for Live": "llama_chat_apply_template",
    "icecore-probe tokenize": "static std::string cmd_tokenize(",
    "The trace: cmd_trace": "static std::string cmd_trace(",
    "Attention: one word's look-back": "static void attn_request(",
    "Live keeps the notepad between questions": "llama_memory_seq_rm",
    "Reported as reused_tokens": "reused_tokens",
    "Real next-word chances": "static std::string next_top_json(",
    "A full sampler chain in the probe": "llama_sampler_init_dist(seed)",
    "The dice tray: each sampler": "the dice tray",
    "The write loop, one word per decode": "llama_decode(ctx, batch)",
    "Reading and writing, timed apart": "static void speed_run(",
    "Watching never changes the answer": "identical",
    "The adapter loaded and turned up, in llama.cpp": "llama_adapter_lora_init(model",
    "What Live reports after each step": "state_bytes",
}


def _links():
    src = open(FLOORS, encoding="utf-8").read()
    for m in re.finditer(r'\[\s*(`[^`]*`|"[^"]*")\s*,\s*"(probe/icecore-probe\.cpp)#L(\d+)(?:-L(\d+))?"\]', src):
        yield m.group(1)[1:-1], m.group(2), int(m.group(3)), int(m.group(4) or m.group(3))


def test_every_probe_link_is_checked():
    labels = [lab for lab, *_ in _links()]
    assert labels, "no probe links found in floors.js"
    for lab in labels:
        assert any(lab.startswith(k) for k in MUST), f"new probe link {lab!r}: add what its lines must hold to MUST"


def test_probe_links_land_on_their_code():
    for lab, path, a, b in _links():
        lines = open(os.path.join(ROOT, path), encoding="utf-8").read().split("\n")
        assert 1 <= a <= b <= len(lines), (lab, a, b)
        must = next(v for k, v in MUST.items() if lab.startswith(k))
        assert must in "\n".join(lines[a - 1:b]), f"{lab!r} ({path}#L{a}-L{b}) no longer holds {must!r}: update floors.js"
