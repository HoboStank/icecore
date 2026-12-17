// icecore-probe: real numbers from a GGUF model through llama.cpp's own library (pinned build, see README.md).
//
//   icecore-probe tokenize -m MODEL (-p TEXT | --file FILE) [--no-bos] [--no-parse-special] [--no-escape]
//   icecore-probe trace    -m MODEL -p PROMPT [-ngl N] [--top K] [--chat] [-c N] [-b N] [-ub N] [-fa on|off|auto]
//                          [--split server|none] [--all-outputs] [--n-cpu-moe N] [-ot PLAN] [--no-callback]
//   icecore-probe live     -m MODEL [-ngl N] [-c N] [--n-cpu-moe N] [-ot PLAN] [--observe router[,out]]
//                          [--no-callback] (requests on stdin)
//   icecore-probe eval     -m MODEL --file JOB.json [-ngl N] [-c N] [--n-cpu-moe N] [-ot PLAN]   (floor 11: perplexity
//                          on a fixed text, a question set answered greedily, the known answers scored)
//   icecore-probe devices  (every device llama.cpp finds, with its PCI bus id)
//   icecore-probe roads    [--type q4_K] [--mib 512] [--threads N] [--backend CUDA]   (no model: how fast each device
//                          reads its memory, and each card's link, timed with one table times one column)
//   icecore-probe weights  -m MODEL -t TENSOR --rows i,j,...
//   icecore-probe check    [--backend CUDA] [--seconds N] [--why FILE]   (no model: can this build compute on the card?)
//   common options: --out FILE (JSON goes there instead of stdout), --llama-dir DIR (where the ggml backends are),
//                   --threads N, -v (llama.cpp log on stderr)
//
// Every answer is one JSON object. On an error the JSON is {"ok": false, "error": "<plain message>"} and the exit
// code is not 0, also when llama.cpp itself gives up (see "when llama.cpp gives up" below). Nothing here invents a number: ids, picks, norms and logits are read from llama.cpp's own tensors.

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <list>
#include <map>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#include <fcntl.h>
#include <io.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

#ifndef ICECORE_LLAMA_BUILD
#define ICECORE_LLAMA_BUILD "unknown"
#endif
#define ICECORE_PROBE_VERSION "1.4.0"

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#pragma warning(disable: 4996)
#endif

// ------------------------------------------------------------------ errors and JSON writing

struct probe_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

static std::string fmt(const char * f, ...) {
    va_list ap;
    va_start(ap, f);
    char buf[1024];
    vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

// JSON string with valid UTF-8 kept as is; invalid bytes become U+FFFD (the caller can add the hex separately)
// length of the valid UTF-8 sequence starting at s[i], or 0 if the bytes there are not valid UTF-8
static int utf8_seq(const std::string & s, size_t i) {
    const unsigned char c = (unsigned char) s[i];
    const int n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xe ? 3 : (c >> 3) == 0x1e ? 4 : 0;
    if (n == 0 || i + n > s.size()) return 0;
    for (int k = 1; k < n; ++k) {
        if ((((unsigned char) s[i + k]) >> 6) != 0x2) return 0;
    }
    return n;
}

static bool utf8_valid(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        const int n = utf8_seq(s, i);
        if (n == 0) return false;
        i += n;
    }
    return true;
}

static std::string json_str(const std::string & s) {
    std::string o = "\"";
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char) s[i];
        const int len = utf8_seq(s, i);
        if (len == 0) { o += "\\ufffd"; i += 1; continue; }
        const int n = len - 1;
        if (n > 0) { o.append(s, i, n + 1); i += n + 1; continue; }
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20 || c == 0x7f) { o += fmt("\\u%04x", c); } else { o += (char) c; }
        }
        i += 1;
    }
    return o + "\"";
}

static std::string hex(const std::string & s) {
    std::string o;
    for (unsigned char c : s) o += fmt("%02x", c);
    return o;
}

// float32 values: %.9g round-trips any float exactly; non-finite values are not JSON numbers
static std::string jnum(double v, int digits = 9) {
    if (std::isnan(v)) return "null";
    if (std::isinf(v)) return v > 0 ? "1e999" : "-1e999";
    return fmt("%.*g", digits, v);
}

// ------------------------------------------------------------------ arguments

struct args_t {
    std::string cmd, model, prompt, file, out, tensor, rows, llama_dir, fa = "auto", split = "server", observe = "router,out";
    std::string backend, why, ot, type, load_mode = "auto";   // load_mode: as llama.cpp's own --load-mode (#23)
    int mib = 512;
    int ngl = 99, top = 10, n_ctx = 2048, n_batch = 512, n_ubatch = 512, threads = 0, n_cpu_moe = 0, seconds = 120;
    bool chat = false, no_bos = false, no_parse_special = false, no_escape = false, verbose = false;
    bool all_outputs = false, plain = false, no_check = false, observe_set = false;
};

static std::vector<std::string> utf8_argv(int argc, char ** argv) {
    std::vector<std::string> out;
#ifdef _WIN32
    (void) argc; (void) argv;
    int n = 0;
    LPWSTR * w = CommandLineToArgvW(GetCommandLineW(), &n);
    for (int i = 0; i < n; ++i) {
        int len = WideCharToMultiByte(CP_UTF8, 0, w[i], -1, nullptr, 0, nullptr, nullptr);
        std::string s(len > 0 ? len - 1 : 0, '\0');
        if (len > 1) WideCharToMultiByte(CP_UTF8, 0, w[i], -1, &s[0], len, nullptr, nullptr);
        out.push_back(s);
    }
    LocalFree(w);
#else
    for (int i = 0; i < argc; ++i) out.push_back(argv[i]);
#endif
    return out;
}

static int to_int(const std::string & opt, const std::string & v) {
    char * end = nullptr;
    long x = strtol(v.c_str(), &end, 10);
    if (v.empty() || *end) throw probe_error("option " + opt + " needs a whole number, got '" + v + "'");
    return (int) x;
}

static args_t parse_args(const std::vector<std::string> & a) {
    args_t r;
    if (a.size() < 2) throw probe_error("no command given; use tokenize, trace, live, weights, check, devices or roads (see probe/README.md)");
    r.cmd = a[1];
    for (size_t i = 2; i < a.size(); ++i) {
        const std::string & o = a[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= a.size()) throw probe_error("option " + o + " needs a value");
            return a[++i];
        };
        if (o == "-m" || o == "--model") r.model = val();
        else if (o == "-p" || o == "--prompt") r.prompt = val();
        else if (o == "--file" || o == "-f") r.file = val();
        else if (o == "--out" || o == "-o") r.out = val();
        else if (o == "-t" || o == "--tensor") r.tensor = val();
        else if (o == "--rows") r.rows = val();
        else if (o == "--llama-dir") r.llama_dir = val();
        else if (o == "-ngl" || o == "--n-gpu-layers") r.ngl = to_int(o, val());
        else if (o == "--top") r.top = to_int(o, val());
        else if (o == "-c" || o == "--ctx-size") r.n_ctx = to_int(o, val());
        else if (o == "-b" || o == "--batch-size") r.n_batch = to_int(o, val());
        else if (o == "-ub" || o == "--ubatch-size") r.n_ubatch = to_int(o, val());
        else if (o == "--threads") r.threads = to_int(o, val());
        else if (o == "--n-cpu-moe") r.n_cpu_moe = to_int(o, val());
        else if (o == "-ot" || o == "--override-tensor") { const std::string v = val(); r.ot += (r.ot.empty() ? "" : ",") + v; }
        else if (o == "-fa" || o == "--flash-attn") r.fa = val();
        else if (o == "--backend") r.backend = val();
        else if (o == "--seconds") r.seconds = to_int(o, val());
        else if (o == "--type") r.type = val();
        else if (o == "--mib") r.mib = to_int(o, val());
        else if (o == "--why") r.why = val();
        else if (o == "--chat") r.chat = true;
        else if (o == "--no-bos") r.no_bos = true;
        else if (o == "--no-parse-special") r.no_parse_special = true;
        else if (o == "--no-escape") r.no_escape = true;
        else if (o == "--all-outputs") r.all_outputs = true;
        else if (o == "--split") r.split = val();
        else if (o == "--observe") { r.observe = val(); r.observe_set = true; }
        else if (o == "--no-callback") r.plain = true;
        else if (o == "--no-check") r.no_check = true; else if (o == "--load-mode" || o == "-lm") r.load_mode = val();
        else if (o == "-v" || o == "--verbose") r.verbose = true;
        else throw probe_error("unknown option '" + o + "'");
    }
    if (r.fa != "on" && r.fa != "off" && r.fa != "auto") throw probe_error("-fa takes on, off or auto");
    if (r.top < 1) throw probe_error("--top must be at least 1");
    if (r.seconds < 1) throw probe_error("--seconds must be at least 1");
    if (!std::regex_match(r.load_mode, std::regex("auto|none|mmap|mlock|mmap\\+mlock|dio"))) { throw probe_error("--load-mode takes auto, none, mmap, mlock, mmap+mlock or dio, as llama.cpp's own option does (got '" + r.load_mode + "')"); } return r;   // llama.cpp's reader would stop the program
}

// the same escapes llama-tokenize applies to -p and -f by default (common/common.cpp string_process_escapes)
static void process_escapes(std::string & input) {
    size_t n = input.length(), o = 0;
    for (size_t i = 0; i < n; ++i) {
        if (input[i] == '\\' && i + 1 < n) {
            switch (input[++i]) {
                case 'n':  input[o++] = '\n'; break;
                case 'r':  input[o++] = '\r'; break;
                case 't':  input[o++] = '\t'; break;
                case '\'': input[o++] = '\''; break;
                case '"':  input[o++] = '"'; break;
                case '\\': input[o++] = '\\'; break;
                case 'x':
                    if (i + 2 < n) {
                        const char x[3] = { input[i + 1], input[i + 2], 0 };
                        char * e = nullptr;
                        const long v = strtol(x, &e, 16);
                        if (e == x + 2) { i += 2; input[o++] = char(v); break; }
                    }
                    // fall through
                default: input[o++] = '\\'; input[o++] = input[i]; break;
            }
        } else {
            input[o++] = input[i];
        }
    }
    input.resize(o);
}

// ------------------------------------------------------------------ output

static void write_out(const std::string & path, const std::string & s) {
    if (path.empty()) {
        fwrite(s.data(), 1, s.size(), stdout);
        fflush(stdout);
        return;
    }
#ifdef _WIN32
    int wl = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring w(wl, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &w[0], wl);
    FILE * f = _wfopen(w.c_str(), L"wb");
#else
    FILE * f = fopen(path.c_str(), "wb");
#endif
    if (!f || fwrite(s.data(), 1, s.size(), f) != s.size()) {
        if (f) fclose(f);
        throw probe_error("cannot write " + path);
    }
    fclose(f);
}

// ------------------------------------------------------------------ llama.cpp setup

static bool g_verbose = false;
static std::string g_last_error_log;

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) g_last_error_log += text;
    if (g_verbose || level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

// ------------------------------------------------------------------ when llama.cpp gives up
//
// On an error it can't recover from (a CUDA error, for example) ggml calls abort(): the program dies, on Linux after
// filling the output with a debugger's dump. ggml lets a program hear about it first, so the probe uses that moment to
// answer as it always does, in JSON with a plain reason, and then stops.

struct crash_t {
    const char * kind;   // "card": this build can't run on this card; "memory": the card is full; "no-card" (check); "other"
    std::string why;     // a few plain words
    std::string raw;     // llama.cpp's own words
};

static crash_t explain_crash(const std::string & log, const std::string & fallback) {
    auto has = [&](const char * t) { return log.find(t) != std::string::npos; };
    crash_t c;
    // the last "<backend> error: <text>" line is the error itself (ggml_cuda_error and its like log it just before)
    const size_t at = log.rfind(" error: ");
    if (at != std::string::npos) {
        const size_t b = log.rfind('\n', at), e = log.find('\n', at);
        const size_t from = b == std::string::npos ? 0 : b + 1;
        c.raw = log.substr(from, e == std::string::npos ? std::string::npos : e - from);
    } else {
        c.raw = fallback;
    }
    // the texts are NVIDIA's own (cudaGetErrorString)
    if (has("unsupported toolchain")) {
        c.kind = "card";
        c.why = "the NVIDIA driver is too old for the code this build has for this card";
    } else if (has("no kernel image is available") || has("device kernel image is invalid")) {
        c.kind = "card";
        c.why = "this build has no code for this card";
    } else if (has("PTX JIT comp")) {     // "a PTX JIT compilation failed", "PTX JIT compiler library not found"
        c.kind = "card";
        c.why = "the NVIDIA driver could not prepare this build's code for this card";
    } else if (has("out of memory")) {
        c.kind = "memory";
        c.why = "the card's memory is full";
    } else {
        c.kind = "other";
        c.why = "llama.cpp stopped with: " + c.raw;
    }
    return c;
}

static args_t g_args;                           // what to answer, and where, if llama.cpp gives up
static std::string g_check_device;              // check: the card being tested
static std::atomic<bool> g_answered{ false };   // one answer only, whichever thread gets there first

enum { EXIT_FAILED = 1, EXIT_CANT_TELL = 3 };   // check: 3 = this says nothing about the card, so ask again later

// end now: no destructors and no library clean-up, which could hang on a card in trouble
[[noreturn]] static void stop_now(int code) {
    fflush(stdout);
    fflush(stderr);
#ifdef _WIN32
    TerminateProcess(GetCurrentProcess(), (UINT) code);
#endif
    _exit(code);
}

// the reason on one line for the start scripts: only characters that mean nothing to cmd or bash
static void write_why(const std::string & why) {
    if (g_args.why.empty()) return;
    std::string o;
    for (char c : why) {
        const bool plain = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        o += plain || (c && strchr(" .,:;'/_-", c)) ? c : ' ';
        if (o.size() >= 200) break;
    }
    try { write_out(g_args.why, o + "\n"); } catch (...) { }
}

static std::string crash_json(const crash_t & c) {
    const std::string & cmd = g_args.cmd;
    std::string say = c.why;
    if (cmd != "check" && !strcmp(c.kind, "card")) say = "llama.cpp can't run on this card: " + c.why;
    if (cmd != "check" && !strcmp(c.kind, "memory")) say = "llama.cpp stopped: " + c.why;
    std::string o = cmd == "live" ? std::string("{\"event\": \"error\", \"fatal\": true")
                                  : "{\"ok\": false, \"command\": " + json_str(cmd);
    o += ", \"crash\": \"" + std::string(c.kind) + "\", \"error\": " + json_str(say) + ", \"why\": " + json_str(c.why) +
         ", \"engine_error\": " + json_str(c.raw);
    if (!g_check_device.empty()) o += ", \"device\": " + json_str(g_check_device);
    return o + "}\n";
}

// returns for the first caller only; any later one waits here while the first answers and ends the program
static void claim_answer() {
    while (g_answered.exchange(true)) std::this_thread::sleep_for(std::chrono::seconds(1));
}

[[noreturn]] static void answer_and_stop(const crash_t & c) {
    claim_answer();
    const std::string o = crash_json(c);
    write_why(c.why);
    try { write_out(g_args.cmd == "live" ? "" : g_args.out, o); } catch (...) { fwrite(o.data(), 1, o.size(), stdout); }
    const bool cant_tell = !strcmp(c.kind, "memory") || !strcmp(c.kind, "no-card");
    stop_now(cant_tell && g_args.cmd == "check" ? EXIT_CANT_TELL : EXIT_FAILED);
}

static void on_abort(const char * message) {
    fprintf(stderr, "%s\n", message);
    answer_and_stop(explain_crash(g_last_error_log, message));
}

static std::string g_backend_dir;

// folder of the loaded llama library (llama.dll / libllama.so), "" if it cannot be told
static std::string llama_lib_dir() {
    std::string p;
#ifdef _WIN32
    HMODULE h = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCWSTR) (void *) &llama_backend_init, &h)) {
        wchar_t w[4096];
        const DWORD n = GetModuleFileNameW(h, w, 4096);
        if (n > 0 && n < 4096) {
            int len = WideCharToMultiByte(CP_UTF8, 0, w, (int) n, nullptr, 0, nullptr, nullptr);
            p.assign((size_t) len, char(0));
            WideCharToMultiByte(CP_UTF8, 0, w, (int) n, &p[0], len, nullptr, nullptr);
        }
    }
#else
    Dl_info info;
    void * sym = dlsym(RTLD_DEFAULT, "llama_backend_init");   // the library's own address, not a PLT stub
    if (sym && dladdr(sym, &info) && info.dli_fname) p = info.dli_fname;
#endif
    const size_t cut = p.find_last_of("/\\");
    return cut == std::string::npos ? std::string() : p.substr(0, cut);
}

static void load_backends(const args_t & a) {
    llama_log_set(log_cb, nullptr);
    ggml_set_abort_callback(on_abort);
    std::string dir = a.llama_dir;
    if (dir.empty()) {
        const char * e = getenv("ICECORE_LLAMA_DIR");
        if (e && *e) dir = e;
    }
    if (dir.empty()) dir = llama_lib_dir();   // the backends ship next to llama's own library
    if (!dir.empty()) {
        ggml_backend_load_all_from_path(dir.c_str());
        g_backend_dir = dir;
    }
    if (ggml_backend_dev_count() == 0) {
        ggml_backend_load_all();   // next to the executable, then the current folder
        g_backend_dir = "(next to the probe)";
    }
#ifdef ICECORE_TEST_RPC
    // test builds only (README, "A stand-in card"): llama.cpp's own ggml-rpc-server on this PC, used as if it were a card
    if (const char * port = getenv("ICECORE_TEST_RPC_PORT")) {
        typedef ggml_backend_reg_t (*add_server_t)(const char * endpoint);
        ggml_backend_reg_t rpc = ggml_backend_reg_by_name("RPC");
        auto add = rpc ? (add_server_t) ggml_backend_reg_get_proc_address(rpc, "ggml_backend_rpc_add_server") : nullptr;
        ggml_backend_reg_t reg = add ? add(("127.0.0.1:" + std::to_string(atoi(port))).c_str()) : nullptr;
        if (!reg) throw probe_error("the stand-in card did not answer");
        ggml_backend_register(reg);
    }
#endif
    llama_backend_init();
    if (ggml_backend_dev_count() == 0) {
        throw probe_error("no ggml backend found; put the probe next to llama.cpp's libraries or pass --llama-dir");
    }
}

static const char * dev_type_name(enum ggml_backend_dev_type t) {
    switch (t) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:   return "cpu";
        case GGML_BACKEND_DEVICE_TYPE_GPU:   return "gpu";
        case GGML_BACKEND_DEVICE_TYPE_IGPU:  return "igpu";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "accel";
        default:                             return "other";
    }
}

static std::string devices_json() {
    std::string o = "[";
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(d, &fr, &tot);
        ggml_backend_dev_props props = {};
        ggml_backend_dev_get_props(d, &props);
        if (i) o += ", ";
        o += "{\"name\": " + json_str(ggml_backend_dev_name(d)) + ", \"description\": " +
             json_str(ggml_backend_dev_description(d)) + ", \"type\": \"" + dev_type_name(ggml_backend_dev_type(d)) +
             "\", \"memory_free_bytes\": " + std::to_string(fr) + ", \"memory_total_bytes\": " + std::to_string(tot) +
             ", \"bus_id\": " + (props.device_id && *props.device_id ? json_str(props.device_id) : "null") + "}";
    }
    return o + "]";
}

static std::string probe_json() {
    return std::string("{\"name\": \"icecore-probe\", \"version\": \"") + ICECORE_PROBE_VERSION +
           "\", \"llama_build\": \"" + ICECORE_LLAMA_BUILD +
           "\", \"features\": [\"attn\", \"speed\", \"dice\", \"top_k_top_p\", \"kv\"]}";   // live requests this probe knows beyond 1.1.0's
}

static std::string piece_of(const llama_vocab * vocab, llama_token id, bool special = true) {
    std::string p(16, '\0');
    int n = llama_token_to_piece(vocab, id, &p[0], (int32_t) p.size(), 0, special);
    if (n < 0) {
        p.resize(-n);
        n = llama_token_to_piece(vocab, id, &p[0], (int32_t) p.size(), 0, special);
    }
    p.resize(n < 0 ? 0 : n);
    return p;
}

static std::string token_json(const llama_vocab * vocab, llama_token id, int index = -1) {
    const std::string p = piece_of(vocab, id);
    std::string o = "{";
    if (index >= 0) o += "\"i\": " + std::to_string(index) + ", ";
    o += "\"id\": " + std::to_string(id) + ", \"piece\": " + json_str(p);
    if (!utf8_valid(p)) o += ", \"piece_hex\": \"" + hex(p) + "\"";
    return o + "}";
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special,
                                         bool parse_special) {
    std::vector<llama_token> t(text.size() + 4);
    int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), t.data(), (int32_t) t.size(), add_special,
                           parse_special);
    if (n < 0) {
        t.resize(-n);
        n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), t.data(), (int32_t) t.size(), add_special,
                           parse_special);
    }
    if (n < 0) throw probe_error("the tokenizer failed on this text");
    t.resize(n);
    return t;
}

static std::string read_file(const std::string & path) {
#ifdef _WIN32
    int wl = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring w(wl, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &w[0], wl);
    FILE * f = _wfopen(w.c_str(), L"rb");
#else
    FILE * f = fopen(path.c_str(), "rb");
#endif
    if (!f) throw probe_error("cannot open " + path);
    std::string s;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
    fclose(f);
    return s;
}

static llama_model * load_model(const args_t & a, bool vocab_only, int ngl,
                                std::vector<llama_model_tensor_buft_override> * overrides = nullptr) {
    if (a.model.empty()) throw probe_error("no model given (-m MODEL)");
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = vocab_only;
    mp.n_gpu_layers = ngl; mp.load_mode = llama_load_mode_from_str(a.load_mode.c_str());   // "none": read the file, don't map it (#23)
    if (overrides && !overrides->empty()) mp.tensor_buft_overrides = overrides->data();
    g_last_error_log.clear();
    llama_model * m = llama_model_load_from_file(a.model.c_str(), mp);
    if (!m) {
        std::string why = g_last_error_log;
        while (!why.empty() && (why.back() == '\n' || why.back() == '\r')) why.pop_back();
        throw probe_error("llama.cpp could not load the model " + a.model + (why.empty() ? "" : ": " + why));
    }
    return m;
}

// Which tables go where, for the loader: the first pattern that matches a tensor's name wins.
// -ot: "pattern=place,..." as llama.cpp's own option takes it and its fit calculator prints it (passed on unchanged).
// --n-cpu-moe N: the expert tables of the first N layers in system memory (like llama.cpp's option); after -ot's.
struct plan_t {
    std::list<std::string> patterns;             // the loader keeps pointers to them: a list never moves its items
    std::vector<llama_model_tensor_buft_override> ov;
    std::vector<std::regex> re;                  // the same patterns, to check the result (weights_json)
};

static void make_plan(const args_t & a, plan_t & plan) {
    auto add = [&](const std::string & pattern, ggml_backend_buffer_type_t buft) {
        try { plan.re.emplace_back(pattern); }
        catch (const std::regex_error &) { throw probe_error("-ot: '" + pattern + "' is not a pattern llama.cpp can read"); }
        plan.patterns.push_back(pattern);
        plan.ov.push_back({ plan.patterns.back().c_str(), buft });
    };
    if (!a.ot.empty()) {
        std::map<std::string, ggml_backend_buffer_type_t> places;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_buffer_type_t b = ggml_backend_dev_buffer_type(ggml_backend_dev_get(i));
            if (b) places[ggml_backend_buft_name(b)] = b;
        }
        std::stringstream ss(a.ot);
        std::string item;
        while (std::getline(ss, item, ',')) {
            const size_t eq = item.find('=');
            if (eq == std::string::npos || eq == 0) throw probe_error("-ot takes pattern=place,... and got '" + item + "'");
            const auto it = places.find(item.substr(eq + 1));
            if (it == places.end()) {
                std::string have;
                for (const auto & p : places) have += (have.empty() ? "" : ", ") + p.first;
                throw probe_error("-ot: this llama.cpp has no place called '" + item.substr(eq + 1) + "' (it has: " + have + ")");
            }
            add(item.substr(0, eq), it->second);
        }
    }
    if (a.n_cpu_moe > 0) {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu) throw probe_error("--n-cpu-moe needs the CPU backend, which was not found");
        for (int i = 0; i < a.n_cpu_moe; ++i) {
            add(fmt("blk\\.%d\\.ffn_(up|down|gate|gate_up)_(ch|)exps", i), ggml_backend_dev_buffer_type(cpu));
        }
    }
    if (!plan.ov.empty()) plan.ov.push_back({ nullptr, nullptr });
}

static std::string meta(const llama_model * m, const std::string & key) {
    char buf[512] = { 0 };
    if (llama_model_meta_val_str(m, key.c_str(), buf, sizeof(buf)) < 0) return "";
    return buf;
}

// ------------------------------------------------------------------ tokenize

static std::string cmd_tokenize(const args_t & a) {
    load_backends(a);
    llama_model * model = load_model(a, true, 0);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab) && !a.no_bos;   // llama-tokenize's default
    const bool parse_special = !a.no_parse_special;                     // llama-tokenize's default: parse them
    std::vector<std::string> texts;
    bool from_file = false;
    if (!a.file.empty()) {
        from_file = true;
        std::string all = read_file(a.file);
        std::stringstream ss(all);
        std::string line;
        while (std::getline(ss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            texts.push_back(line);
        }
    } else if (!a.prompt.empty()) {
        texts.push_back(a.prompt);
    } else {
        llama_model_free(model);
        throw probe_error("tokenize needs -p TEXT or --file FILE");
    }
    std::string items;
    for (size_t k = 0; k < texts.size(); ++k) {
        std::string text = texts[k];
        if (!a.no_escape) process_escapes(text);
        const auto ids = tokenize(vocab, text, add_bos, parse_special);
        std::string idl, tl;
        for (size_t i = 0; i < ids.size(); ++i) {
            idl += (i ? ", " : "") + std::to_string(ids[i]);
            tl += (i ? ", " : "") + token_json(vocab, ids[i]);
        }
        items += std::string(k ? ",\n  " : "") + "{\"text\": " + json_str(text) + ", \"n_tokens\": " +
                 std::to_string(ids.size()) + ", \"ids\": [" + idl + "], \"tokens\": [" + tl + "]}";
    }
    std::string o = "{\"ok\": true, \"command\": \"tokenize\", \"probe\": " + probe_json() + ",\n \"model\": " +
                    json_str(a.model) + ", \"arch\": " + json_str(meta(model, "general.architecture")) +
                    ", \"n_vocab\": " + std::to_string(llama_vocab_n_tokens(vocab)) + ",\n" +
                    " \"settings\": {\"add_bos\": " + (add_bos ? "true" : "false") +
                    ", \"add_bos_why\": \"the model's own add_bos flag" + (a.no_bos ? ", turned off by --no-bos" : "") +
                    "\", \"parse_special\": " + (parse_special ? "true" : "false") +
                    ", \"escapes\": " + (a.no_escape ? "false" : "true") +
                    ", \"same_as\": \"llama-tokenize defaults (add BOS if the model asks, parse special tokens, "
                    "process \\\\n-style escapes)\", \"input\": \"" + (from_file ? "file, one text per line" : "-p") +
                    "\"},\n \"texts\": [\n  " + items + "]}\n";
    llama_model_free(model);
    return o;
}

// ------------------------------------------------------------------ trace

static const char * W_NAMES[4] = { "ffn_moe_weights-", "ffn_moe_weights_softmax-", "ffn_moe_weights_norm-",
                                   "ffn_moe_weights_scaled-" };   // graph order; the last one present is final

static int name_layer(const char * name, const char * prefix) {
    const size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0) return -1;
    const char * p = name + n;
    if (!*p) return -1;
    for (const char * q = p; *q; ++q) if (*q < '0' || *q > '9') return -1;   // views like "x-3 (reshaped)"
    return atoi(p);
}

struct layer_rec {
    std::vector<std::vector<int32_t>> experts;   // [token][k], empty = not computed for that token
    std::vector<std::vector<float>>   weights;   // [token][k]
    std::vector<int> w_rank;                     // [token] rank in W_NAMES of the weights kept, -1 none
    std::vector<double> norm;                    // [token], NaN = not computed
    std::string out_name, ran_on, topk_ran_on;
    int final_w_rank = -1;
    int64_t out_values = 0;
    int topk_seen = 0, out_seen = 0;             // in the current graph run
};

struct trace_state {
    int n_layer = 0;
    int pos0 = 0, n_tok = 0;     // current graph run: first position and token count
    std::vector<int> out_pos;    // positions of the tokens with an output requested in this run
    int n_total = 0;
    std::vector<layer_rec> layers;
    std::string out_prefix = "l_out-";
    std::vector<uint8_t> raw;
    std::string bad;
    int extra_topk = 0;
    bool obs_topk = false, obs_weights = false, obs_out = true;   // obs_topk/obs_weights: the old, splitting way
    bool obs_router_end = true;  // observe only the end of each router chain, read the ids through its sources
    bool passive = false;        // check pass: observe nothing
    bool discover = false;       // discovery pass: observe nothing, record the graph's node names
    std::vector<std::string> seen_names;
    // the model's tables the graph uses, from the discovery pass. A name can be there twice: a word table that is also
    // the output table is loaded once in system memory and once on the card.
    std::set<std::pair<std::string, const ggml_tensor *>> weights;
    std::map<std::string, std::pair<int, int>> router_end;   // node name -> (layer, rank in W_NAMES)
    int64_t out_row_values = 0;  // values per token of the layer output, measured on layer 0 (never cropped)
    int64_t n_used = 0;          // experts per token, from the first ffn_moe_topk seen
};

static float read_f(const uint8_t * p, ggml_type t) {
    if (t == GGML_TYPE_F32) { float v; memcpy(&v, p, 4); return v; }
    if (t == GGML_TYPE_F16) { ggml_fp16_t h; memcpy(&h, p, 2); return ggml_fp16_to_fp32(h); }
    if (t == GGML_TYPE_BF16) { ggml_bf16_t h; memcpy(&h, p, 2); return ggml_bf16_to_fp32(h); }
    return NAN;
}

static std::string where(const ggml_tensor * t) {
    if (t->buffer) return ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer));
    return "unknown";
}

// The rows of one observed tensor in this graph run: every token of the run, or, in the last layer (cropped by
// llama.cpp to the tokens whose output is requested), only those. per_row is the number of values one token has in
// this tensor (measured, see trace_state). Sets axis (the token axis; GGML_MAX_DIMS when there is one row) and the
// prompt position of each row. False if the shape fits neither.
static bool row_positions(const trace_state * s, const ggml_tensor * t, int64_t per_row, int & axis,
                          std::vector<int> & pos) {
    pos.clear();
    axis = -1;
    if (per_row <= 0 || ggml_nelements(t) % per_row != 0) return false;
    const int64_t rows = ggml_nelements(t) / per_row;
    if (rows == s->n_tok) {
        for (int k = 0; k < s->n_tok; ++k) pos.push_back(s->pos0 + k);
    } else if (rows == (int64_t) s->out_pos.size()) {
        pos = s->out_pos;
    } else {
        return false;
    }
    if (rows == 1) { axis = GGML_MAX_DIMS; return true; }
    int64_t below = 1;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (below == per_row && t->ne[d] == rows) {
            bool rest_one = true;
            for (int e = d + 1; e < GGML_MAX_DIMS; ++e) if (t->ne[e] != 1) rest_one = false;
            if (rest_one) { axis = d; return true; }
        }
        below *= t->ne[d];
    }
    return false;
}

// values of row k (all axes except the token axis), in ggml order
static void row_values(const ggml_tensor * t, const uint8_t * data, int axis, int k, std::vector<float> & out) {
    const int64_t per = ggml_nelements(t) / (axis < GGML_MAX_DIMS ? t->ne[axis] : 1);
    out.resize(per);
    for (int64_t e = 0; e < per; ++e) {
        int64_t idx[GGML_MAX_DIMS] = { 0, 0, 0, 0 };
        int64_t rem = e;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (d == axis) continue;
            idx[d] = rem % t->ne[d];
            rem /= t->ne[d];
        }
        if (axis < GGML_MAX_DIMS) idx[axis] = k;
        size_t off = 0;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) off += idx[d] * t->nb[d];
        out[e] = read_f(data + off, t->type);
    }
}

// the tensor named `name` among t's sources (depth-first, a few steps back), or nullptr
static const ggml_tensor * find_src(const ggml_tensor * t, const std::string & name, int depth = 12) {
    if (!t || depth < 0) return nullptr;
    if (name == t->name) return t;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (const ggml_tensor * f = find_src(t->src[i], name, depth - 1)) return f;
    }
    return find_src(t->view_src, name, depth - 1);
}

// The end of a router chain (the final weights, after any reshape): read its weights, and the expert ids from the
// ffn_moe_topk tensor it was built from. Observing only the end keeps fused router kernels whole.
static bool router_end_cb(trace_state * s, const ggml_tensor * t, int il, int rank) {
    if (il < 0 || il >= s->n_layer) return true;
    auto & L = s->layers[il];
    const ggml_tensor * topk = find_src(t, "ffn_moe_topk-" + std::to_string(il));
    if (!topk || topk->type != GGML_TYPE_I32 || topk->nb[0] != sizeof(int32_t) || topk->ne[2] != 1) {
        s->bad = fmt("cannot find the expert ids (ffn_moe_topk-%d) behind %s", il, t->name);
        return true;
    }
    int axis = -1;
    std::vector<int> pos;
    if (!row_positions(s, topk, topk->ne[0], axis, pos) || topk->ne[1] != (int64_t) pos.size()) {
        s->bad = fmt("unexpected layout for ffn_moe_topk-%d in a run of %d tokens", il, s->n_tok);
        return true;
    }
    if (!s->n_used) s->n_used = topk->ne[0];
    std::vector<uint8_t> ids(ggml_nbytes(topk));
    ggml_backend_tensor_get(topk, ids.data(), 0, ids.size());
    for (size_t k = 0; k < pos.size(); ++k) {
        const int32_t * p = (const int32_t *) (ids.data() + k * topk->nb[1]);
        L.experts[pos[k]].assign(p, p + topk->ne[0]);
    }
    L.topk_seen++;
    L.topk_ran_on = where(topk);
    std::vector<int> wpos;
    if ((t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) || !row_positions(s, t, topk->ne[0], axis, wpos) ||
        wpos != pos) {
        s->bad = fmt("unexpected layout for %s in a run of %d tokens", t->name, s->n_tok);
        return true;
    }
    s->raw.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, s->raw.data(), 0, s->raw.size());
    std::vector<float> v;
    for (size_t k = 0; k < pos.size(); ++k) {
        row_values(t, s->raw.data(), axis, (int) k, v);
        L.weights[pos[k]] = v;
        L.w_rank[pos[k]] = rank;
    }
    L.final_w_rank = std::max(L.final_w_rank, rank);
    return true;
}

static bool kv_capture_on(); static bool kv_capture_cb(struct ggml_tensor * t, bool ask); static bool trace_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * s = (trace_state *) ud;
    const char * name = t->name;
    const int il_topk = name_layer(name, "ffn_moe_topk-");
    int il_w = -1, rank = -1;
    for (int r = 0; r < 4 && il_w < 0; ++r) { il_w = name_layer(name, W_NAMES[r]); rank = r; }
    const int il_out = name_layer(name, s->out_prefix.c_str()); if (kv_capture_on()) return kv_capture_cb(t, ask);   // floor 6: the notepad check
    if (ask && s->passive) return false;
    if (ask && s->discover) {
        s->seen_names.push_back(name);
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * w = t->src[k];
            while (w && w->view_src) w = w->view_src;
            if (w && w->buffer && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) s->weights.insert({ w->name, w });
        }
        return false;
    }
    const auto re = s->obs_router_end ? s->router_end.find(name) : s->router_end.end();
    if (ask) {
        return (s->obs_topk && il_topk >= 0) || (s->obs_weights && il_w >= 0) || (s->obs_out && il_out >= 0) ||
               re != s->router_end.end();
    }
    if (!s->bad.empty()) return true;
    if (ggml_nelements(t) == 0) return true;   // a layer cropped to no rows in this run
    if (re != s->router_end.end()) return router_end_cb(s, t, re->second.first, re->second.second);

    const int il = il_topk >= 0 ? il_topk : il_w >= 0 ? il_w : il_out;
    if (il >= s->n_layer) {                      // e.g. an MTP block after the trunk
        if (il_topk >= 0) s->extra_topk++;
        return true;
    }
    auto & L = s->layers[il];
    int axis = -1;
    std::vector<int> pos;
    const size_t span = ggml_nbytes(t);

    if (il_topk >= 0) {
        if (t->type != GGML_TYPE_I32 || t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(int32_t) ||
            !row_positions(s, t, t->ne[0], axis, pos) || t->ne[1] != (int64_t) pos.size()) {
            s->bad = fmt("unexpected layout for %s [%lld, %lld, %lld] (%s) in a run of %d tokens", name,
                         (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], ggml_type_name(t->type),
                         s->n_tok);
            return true;
        }
        s->raw.resize(span);
        ggml_backend_tensor_get(t, s->raw.data(), 0, span);   // one read of the (possibly strided) span
        for (size_t k = 0; k < pos.size(); ++k) {
            const int32_t * ids = (const int32_t *) (s->raw.data() + k * t->nb[1]);
            L.experts[pos[k]].assign(ids, ids + t->ne[0]);
        }
        L.topk_seen++;
        L.topk_ran_on = where(t);
        if (!s->n_used) s->n_used = t->ne[0];
        return true;
    }
    if (il_w >= 0) {
        if ((t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) || !s->n_used ||
            !row_positions(s, t, s->n_used, axis, pos)) {
            s->bad = fmt("unexpected layout for %s in a run of %d tokens", name, s->n_tok);
            return true;
        }
        s->raw.resize(span);
        ggml_backend_tensor_get(t, s->raw.data(), 0, span);
        std::vector<float> v;
        for (size_t k = 0; k < pos.size(); ++k) {
            if (rank < L.w_rank[pos[k]]) continue;   // an earlier step of the chain arriving late
            row_values(t, s->raw.data(), axis, (int) k, v);
            L.weights[pos[k]] = v;
            L.w_rank[pos[k]] = rank;
        }
        L.final_w_rank = std::max(L.final_w_rank, rank);
        return true;
    }
    // layer output; layer 0 is never cropped, so it tells how many values one token has
    if (il == 0 && s->n_tok > 0 && ggml_nelements(t) % s->n_tok == 0) s->out_row_values = ggml_nelements(t) / s->n_tok;
    if ((t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) ||
        !row_positions(s, t, s->out_row_values, axis, pos)) {
        s->bad = fmt("unexpected layout for %s [%lld, %lld, %lld, %lld] in a run of %d tokens", name,
                     (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], s->n_tok);
        return true;
    }
    s->raw.resize(span);
    ggml_backend_tensor_get(t, s->raw.data(), 0, span);
    std::vector<float> v;
    for (size_t k = 0; k < pos.size(); ++k) {
        row_values(t, s->raw.data(), axis, (int) k, v);
        double sum = 0.0;
        for (float x : v) sum += (double) x * (double) x;
        L.norm[pos[k]] = std::sqrt(sum);
    }
    L.out_values = (int64_t) v.size();
    L.out_name = name;
    L.ran_on = where(t);
    L.out_seen++;
    return true;
}

static bool in_system_memory(ggml_backend_buffer_type_t b) {
    ggml_backend_dev_t d = ggml_backend_buft_get_device(b);
    return ggml_backend_buft_is_host(b) || (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU);
}

// Where the model's tables are, read from the loaded tensors the graph uses (not from the plan): the total per place,
// every table's name per place, and, with a plan, every table it names. A plan's "CPU" means system memory: llama.cpp picks the kind (CPU_Mapped,
// CPU_REPACK). "null" when nothing was observed.
static std::string weights_json(const trace_state & s, const plan_t & plan) {
    if (s.weights.empty()) return "null";
    struct total_t { size_t n = 0, in_layers = 0, bytes = 0; bool ram = false; };
    std::map<std::string, total_t> places;
    std::map<std::string, std::string> named, every;
    std::string wrong;
    for (const auto & w : s.weights) {
        ggml_backend_buffer_type_t is = ggml_backend_buffer_get_type(w.second->buffer);
        auto & p = places[where(w.second)];
        std::string & all = every[where(w.second)];
        all += (all.empty() ? "" : ", ") + json_str(w.first);
        p.n++;
        p.in_layers += w.first.rfind("blk.", 0) == 0;
        p.bytes += ggml_nbytes(w.second);
        p.ram = in_system_memory(is);
        for (size_t i = 0; i < plan.re.size(); ++i) {
            if (!std::regex_search(w.first, plan.re[i])) continue;
            std::string & list = named[where(w.second)];
            list += (list.empty() ? "" : ", ") + json_str(w.first);
            if (is != plan.ov[i].buft && !(in_system_memory(plan.ov[i].buft) && in_system_memory(is))) {
                wrong += (wrong.empty() ? "" : ", ") + json_str(w.first);
            }
            break;
        }
    }
    std::string o = "{\"places\": [", sep;
    for (const auto & p : places) {
        o += sep + "{\"name\": " + json_str(p.first) + ", \"system_memory\": " + (p.second.ram ? "true" : "false") +
             ", \"tensors\": " + std::to_string(p.second.n) + ", \"layer_tensors\": " +
             std::to_string(p.second.in_layers) + ", \"bytes\": " + std::to_string(p.second.bytes) + "}";
        sep = ", ";
    }
    // every table the graph uses, by place (floor 2 draws each one where it really is)
    o += "], \"tables\": {";
    sep.clear();
    for (const auto & e : every) { o += sep + json_str(e.first) + ": [" + e.second + "]"; sep = ", "; }
    o += "}, \"plan\": ";
    if (plan.re.empty()) return o + "null}";
    o += "{\"tensors\": {";
    sep.clear();
    for (const auto & n : named) { o += sep + json_str(n.first) + ": [" + n.second + "]"; sep = ", "; }
    return o + "}, \"not_as_planned\": [" + wrong + "]}}";
}

// Which place holds each table the graph uses: {"CUDA0": [names], "CPU": [names]} (place = buffer type, as in
// weights_json). With it a page can add up the bytes one word reads on each device. "null" when nothing was observed.
static std::string tables_on_json(const trace_state & s) {
    if (s.weights.empty()) return "null";
    std::map<std::string, std::string> lists;
    for (const auto & w : s.weights) {
        std::string & l = lists[where(w.second)];
        l += (l.empty() ? "" : ", ") + json_str(w.first);
    }
    std::string o = "{", sep;
    for (const auto & l : lists) { o += sep + json_str(l.first) + ": [" + l.second + "]"; sep = ", "; }
    return o + "}";
}

// How llama-server b13019 cuts a prompt into decode calls (tools/server/server-context.cpp): batches of up to n_batch
// tokens, and, when the model's memory cannot be rolled back (recurrent or hybrid layers) or it uses sliding-window
// attention, the last 4 + n_ubatch and the last 4 tokens end a batch, so a checkpoint can be saved there. llama.cpp
// then runs each call in pieces of n_ubatch. Returns the sizes of the graph runs.
static std::vector<int> server_split(int n, int n_batch, int n_ubatch, bool checkpoints) {
    std::vector<int> calls;
    int p = 0;
    while (p < n) {
        int cnt = 0;
        while (p < n && cnt < n_batch) {
            ++p; ++cnt;
            bool brk = false;
            if (checkpoints) {
                for (int off : { 4 + n_ubatch, 4 }) {
                    if (n == p + std::min(n_batch, off)) brk = true;
                }
            }
            if (brk) break;
        }
        calls.push_back(cnt);
    }
    std::vector<int> runs;
    for (int c : calls) {
        for (int q = 0; q < c; q += n_ubatch) runs.push_back(std::min(n_ubatch, c - q));
    }
    return runs;
}

static std::string cmd_trace(const args_t & a) {
    if (a.prompt.empty() && a.file.empty()) throw probe_error("trace needs -p PROMPT (or --file with the prompt)");
    if (a.split != "server" && a.split != "none") throw probe_error("--split takes server or none");
    load_backends(a);
    std::string prompt = a.prompt.empty() ? read_file(a.file) : a.prompt;

    plan_t plan;
    make_plan(a, plan);

    const auto t0 = std::chrono::steady_clock::now();
    llama_model * model = load_model(a, false, a.ngl, &plan.ov);
    const auto t1 = std::chrono::steady_clock::now();
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string arch = meta(model, "general.architecture");

    trace_state st;
    st.n_layer = llama_model_n_layer(model);
    // --observe: "router" (the end of each router chain only; default), "router-split" (the ffn_moe_topk and
    // weights tensors themselves, which splits fused router kernels: the way llama-expert-log reads them), "out"
    st.obs_router_end = false;
    st.obs_out = false;
    {
        std::stringstream ss(a.observe);
        std::string w;
        while (std::getline(ss, w, ',')) {
            if (w == "router") st.obs_router_end = true;
            else if (w == "router-split") { st.obs_topk = true; st.obs_weights = true; }
            else if (w == "out") st.obs_out = true;
            else if (!w.empty()) { llama_model_free(model); throw probe_error("--observe takes router, router-split, out"); }
        }
    }
    if (arch == "qwen4exp") st.out_prefix = "l_last-";   // its layer output is the hc-wide residual, named l_last

    // the text that goes in: the prompt as given, or rendered with the model's own chat template
    std::string text = prompt;
    std::string tmpl_used;
    if (a.chat) {
        const char * tmpl = llama_model_chat_template(model, nullptr);
        if (!tmpl) { llama_model_free(model); throw probe_error("the model has no chat template; run without --chat"); }
        llama_chat_message msg = { "user", prompt.c_str() };
        std::vector<char> buf(prompt.size() * 2 + 4096);
        int n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
        if (n > (int) buf.size()) {
            buf.resize(n + 1);
            n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
        }
        if (n < 0) {
            llama_model_free(model);
            throw probe_error("llama.cpp's built-in chat templates do not know this model's template; run without "
                              "--chat and pass the already rendered text");
        }
        text.assign(buf.data(), n);
        tmpl_used = "llama_chat_apply_template (built-in template matched from the model's own)";
    }
    const auto toks = tokenize(vocab, text, /*add_special*/ true, /*parse_special*/ true);   // like llama-server
    if (toks.empty()) { llama_model_free(model); throw probe_error("the prompt gave no tokens"); }
    st.n_total = (int) toks.size();
    st.layers.resize(st.n_layer);
    for (auto & L : st.layers) {
        L.experts.assign(st.n_total, {});
        L.weights.assign(st.n_total, {});
        L.w_rank.assign(st.n_total, -1);
        L.norm.assign(st.n_total, NAN);
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = std::max<uint32_t>((uint32_t) a.n_ctx, (uint32_t) toks.size() + 1);
    cp.n_batch = a.n_batch;
    cp.n_ubatch = a.n_ubatch;
    cp.n_seq_max = 1;
    cp.swa_full = false;   // llama-server's default
    cp.flash_attn_type = a.fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                       : a.fa == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (a.threads > 0) { cp.n_threads = a.threads; cp.n_threads_batch = a.threads; }
    if (!a.plain) {
        cp.cb_eval = trace_cb;
        cp.cb_eval_user_data = &st;
    }
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); throw probe_error("llama.cpp could not make a context (out of memory?)"); }
    const int n_batch = (int) llama_n_batch(ctx);
    const int n_ubatch = (int) std::min(llama_n_batch(ctx), llama_n_ubatch(ctx));

    const bool checkpoints = llama_model_is_recurrent(model) || llama_model_is_hybrid(model) ||
                             llama_model_n_swa(model) > 0;
    const std::vector<int> runs = a.split == "server" ? server_split(st.n_total, n_batch, n_ubatch, checkpoints)
                                                      : server_split(st.n_total, n_ubatch, n_ubatch, false);

    llama_batch batch = llama_batch_init(n_ubatch, 0, 1);

    // discovery: decode the first token once while observing nothing, to learn the graph's node names, then forget
    // it. Each layer's router chain ends at the last of these that the graph has.
    if (!a.plain && st.obs_router_end) {
        st.discover = true;
        batch.n_tokens = 1;
        batch.token[0] = toks[0];
        batch.pos[0] = 0;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        const int rc = llama_decode(ctx, batch);
        llama_synchronize(ctx);
        st.discover = false;
        llama_memory_clear(llama_get_memory(ctx), true);
        if (rc != 0) {
            llama_batch_free(batch); llama_free(ctx); llama_model_free(model);
            throw probe_error("llama_decode failed (discovery pass)");
        }
        const std::set<std::string> seen(st.seen_names.begin(), st.seen_names.end());
        for (int il = 0; il < st.n_layer; ++il) {
            const std::string n = std::to_string(il);
            const std::string cand[4] = { std::string(W_NAMES[0]) + n, std::string(W_NAMES[1]) + n,
                                          std::string(W_NAMES[2]) + n + " (reshaped)", std::string(W_NAMES[3]) + n };
            for (int r = 3; r >= 0; --r) {
                if (seen.count(cand[r])) { st.router_end[cand[r]] = { il, r }; break; }
            }
        }
    }
    // one pass over the prompt, cut into graph runs like llama-server; one llama_decode per graph run, so each layer
    // is seen at most once per call
    auto run_all = [&]() {
        int i = 0;
        for (int n : runs) {
            batch.n_tokens = n;
            st.out_pos.clear();
            for (int k = 0; k < n; ++k) {
                batch.token[k] = toks[i + k];
                batch.pos[k] = i + k;
                batch.n_seq_id[k] = 1;
                batch.seq_id[k][0] = 0;
                const bool out = a.all_outputs || i + k == st.n_total - 1;
                batch.logits[k] = out ? 1 : 0;
                if (out) st.out_pos.push_back(i + k);
            }
            st.pos0 = i;
            st.n_tok = n;
            for (auto & L : st.layers) { L.topk_seen = 0; L.out_seen = 0; }
            if (llama_decode(ctx, batch) != 0) throw probe_error("llama_decode failed");
            llama_synchronize(ctx);
            if (!st.bad.empty()) throw probe_error(st.bad);
            for (int il = 0; il < st.n_layer; ++il) {
                const auto & L = st.layers[il];
                if (L.topk_seen > 1 || L.out_seen > 1) {
                    throw probe_error(fmt("layer %d was seen more than once in one graph run", il));
                }
            }
            i += n;
        }
    };
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const auto t2 = std::chrono::steady_clock::now();
    std::vector<float> traced;
    bool checked = false, identical = false;
    double max_diff = 0.0;
    try {
        run_all();
        // check that looking did not change the numbers: run again with the callback observing nothing (like plain
        // llama.cpp) and compare every logit of the last token
        if (!a.plain && !a.no_check) {
            const float * lt = llama_get_logits_ith(ctx, -1);
            traced.assign(lt, lt + n_vocab);
            llama_memory_clear(llama_get_memory(ctx), true);
            st.passive = true;
            run_all();
            st.passive = false;
            const float * lp = llama_get_logits_ith(ctx, -1);
            identical = true;
            for (int v = 0; v < n_vocab; ++v) {
                if (memcmp(&traced[v], &lp[v], sizeof(float)) != 0) identical = false;
                max_diff = std::max(max_diff, std::fabs((double) traced[v] - (double) lp[v]));
            }
            checked = true;
        }
    } catch (...) {
        llama_batch_free(batch); llama_free(ctx); llama_model_free(model);
        throw;
    }
    const auto t3 = std::chrono::steady_clock::now();

    // next word: softmax over the whole vocabulary, in double, from the last token's logits
    const float * logits = llama_get_logits_ith(ctx, -1);   // the unobserved pass when the check ran
    double mx = -INFINITY;
    for (int v = 0; v < n_vocab; ++v) mx = std::max(mx, (double) logits[v]);
    double z = 0.0;
    for (int v = 0; v < n_vocab; ++v) z += std::exp((double) logits[v] - mx);
    std::vector<int> order(n_vocab);
    for (int v = 0; v < n_vocab; ++v) order[v] = v;
    const int K = std::min(a.top, n_vocab);
    std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int x, int y) {
        return logits[x] != logits[y] ? logits[x] > logits[y] : x < y;
    });

    // ---- JSON
    std::string o = "{\"ok\": true, \"command\": \"trace\", \"probe\": " + probe_json() + ",\n";
    char desc[256] = { 0 };
    llama_model_desc(model, desc, sizeof(desc));
    int n_used = 0;
    for (auto & L : st.layers) {
        for (auto & e : L.experts) if (!e.empty()) { n_used = (int) e.size(); break; }
        if (n_used) break;
    }
    const std::string ne = meta(model, arch + ".expert_count");
    const int n_expert = ne.empty() ? 0 : atoi(ne.c_str());
    o += " \"model\": {\"path\": " + json_str(a.model) + ", \"arch\": " + json_str(arch) + ", \"desc\": " +
         json_str(desc) + ", \"n_layer\": " + std::to_string(st.n_layer) + ", \"n_embd\": " +
         std::to_string(llama_model_n_embd(model)) + ", \"n_vocab\": " + std::to_string(n_vocab) +
         ", \"n_expert\": " + std::to_string(n_expert) + ", \"n_expert_used\": " + std::to_string(n_used) +
         ", \"recurrent_or_hybrid\": " + ((llama_model_is_recurrent(model) || llama_model_is_hybrid(model)) ? "true" : "false") +
         ", \"n_swa\": " + std::to_string(llama_model_n_swa(model)) + "},\n";
    std::string rl;
    for (size_t r = 0; r < runs.size(); ++r) rl += (r ? ", " : "") + std::to_string(runs[r]);
    o += " \"settings\": {\"n_gpu_layers\": " + std::to_string(a.ngl) + ", \"n_cpu_moe\": " +
         std::to_string(a.n_cpu_moe) + ", \"override_tensor\": " + json_str(a.ot) + ", \"load_mode\": " + json_str(a.load_mode) + ", \"n_ctx\": " +
         std::to_string(llama_n_ctx(ctx)) + ", \"n_batch\": " +
         std::to_string(n_batch) + ", \"n_ubatch\": " + std::to_string(llama_n_ubatch(ctx)) +
         ", \"flash_attn\": \"" + a.fa + "\", \"threads\": " + std::to_string(a.threads) +
         ", \"chat\": " + (a.chat ? "true" : "false") + ", \"chat_template\": " + json_str(tmpl_used) +
         ", \"add_special\": true, \"parse_special\": true, \"split\": \"" + a.split + "\", \"graph_runs\": [" + rl +
         "], \"outputs\": \"" + (a.all_outputs ? "every token" : "last token only (like llama-server)") +
         "\", \"callback\": " + (a.plain ? "false" : "true") + "},\n";
    o += " \"system\": {\"backends_from\": " + json_str(g_backend_dir) + ", \"system_info\": " +
         json_str(llama_print_system_info()) + ", \"devices\": " + devices_json() + "},\n";
    o += " \"weights_on\": " + weights_json(st, plan) + ",\n";
    o += " \"prompt\": " + json_str(prompt) + ",\n \"text\": " + json_str(text) + ",\n";
    o += " \"tokens\": [";
    for (int k = 0; k < st.n_total; ++k) o += (k ? ", " : "") + token_json(vocab, toks[k], k);
    o += "],\n";
    o += " \"layer_out_norm_is\": " +
         json_str("L2 norm, sqrt(sum of squares) summed in float64, of one token's row of the layer output "
                  "tensor " + st.out_prefix + "<layer>" +
                  (arch == "qwen4exp" ? " (the hc-wide residual stream: all hc copies of n_embd values)"
                                      : " (n_embd values)")) + ",\n";
    o += " \"router_weights_are\": \"the last of ffn_moe_weights, _softmax, _norm, _scaled that the graph has: the "
         "weight each picked expert's output is multiplied by\",\n";
    o += " \"null_means\": \"not computed by llama.cpp: the last layer only runs the tokens whose output is "
         "requested (with outputs at the last token only, earlier tokens skip it)\",\n";
    o += " \"layers\": [\n";
    for (int il = 0; il < st.n_layer; ++il) {
        const auto & L = st.layers[il];
        o += std::string(il ? ",\n" : "") + "  {\"layer\": " + std::to_string(il) + ", \"out_tensor\": " +
             json_str(L.out_name) + ", \"out_values_per_token\": " + std::to_string(L.out_values) +
             ", \"ran_on\": " + json_str(L.ran_on) + ", \"out_norm\": [";
        for (int k = 0; k < st.n_total; ++k) o += (k ? ", " : "") + jnum(L.norm[k]);
        o += "]";
        bool has = false;
        for (auto & e : L.experts) if (!e.empty()) has = true;
        if (has) {
            o += ", \"router\": {\"weights_tensor\": " +
                 json_str(L.final_w_rank >= 0 ? std::string(W_NAMES[L.final_w_rank]) + std::to_string(il) : "") +
                 ", \"ran_on\": " + json_str(L.topk_ran_on) + ", \"experts\": [";
            for (int k = 0; k < st.n_total; ++k) {
                if (k) o += ", ";
                if (L.experts[k].empty()) { o += "null"; continue; }
                o += "[";
                for (size_t j = 0; j < L.experts[k].size(); ++j) o += (j ? ", " : "") + std::to_string(L.experts[k][j]);
                o += "]";
            }
            o += "], \"weights\": [";
            for (int k = 0; k < st.n_total; ++k) {
                if (k) o += ", ";
                if (L.weights[k].empty()) { o += "null"; continue; }
                o += "[";
                for (size_t j = 0; j < L.weights[k].size(); ++j) o += (j ? ", " : "") + jnum(L.weights[k][j]);
                o += "]";
            }
            o += "]}";
        } else {
            o += ", \"router\": null";
        }
        o += "}";
    }
    o += "\n ],\n";
    o += " \"next\": {\"after_token\": " + std::to_string(st.n_total - 1) +
         ", \"probs_are\": \"softmax over all " + std::to_string(n_vocab) +
         " logits of the last token, float64, temperature 1\", \"top\": [";
    for (int r = 0; r < K; ++r) {
        const int v = order[r];
        const double lp = (double) logits[v] - mx - std::log(z);
        std::string tj = token_json(vocab, v);
        tj.pop_back();
        o += std::string(r ? ",\n   " : "\n   ") + tj + ", \"logit\": " + jnum(logits[v]) + ", \"logprob\": " +
             jnum(lp, 12) + ", \"prob\": " + jnum(std::exp(lp), 12) + "}";
    }
    o += "]},\n";
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double run_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    o += " \"observation_check\": {\"done\": " + std::string(checked ? "true" : "false") +
         ", \"logits_identical\": " + (checked ? (identical ? "true" : "false") : "null") +
         ", \"max_abs_logit_diff\": " + (checked ? jnum(max_diff) : "null") +
         ", \"what\": \"the prompt was run a second time with the callback observing nothing (as plain llama.cpp); "
         "every logit of the last token is compared bit for bit with the traced run. next.top comes from that "
         "second run.\"},\n";
    o += " \"timing_ms\": {\"load\": " + jnum(load_ms, 6) + ", \"decode\": " + jnum(run_ms, 6) +
         ", \"note\": \"measured, both passes (traced and check); the eval callback splits the graph at every observed tensor, so this is "
         "slower than plain llama.cpp\"}";
    if (st.extra_topk) o += ",\n \"ignored_topk_tensors\": " + std::to_string(st.extra_topk);
    o += "\n}\n";

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return o;
}

// ------------------------------------------------------------------ live
//
// The model writes an answer token by token, and every step's router picks stream out as one JSON line each, so
// the page can light up the model while it works. One process keeps the model loaded and reads requests from stdin,
// one JSON object per line:
//   {"messages": [{"role": "user", "content": "..."}, ...], "max": 256, "think": false, "temp": 0, "seed": 1,
//    "top_k": 40, "top_p": 0.95, "top": 5, "read_picks": true, "watch": true}  or  {"prompt": "<already rendered text>", ...}
//   or  {"dice": {...}} (the dice tray: the sampler chain one sampler at a time, see dice below)  or  {"quit": true}
//    "top": 5, "read_picks": true, "watch": true}  or  {"prompt": "<already rendered text>", ...}  or  {"quit": true}
//   or  {"attn": {...}} (one word's look-back table, see attn_request above)
// It answers with JSON lines: {"event": "ready", ...} once; then per request {"event": "step", ...} for every token
// it reads or writes, and {"event": "done", ...}; or {"event": "error", ...}.

// a small JSON reader for the requests (objects, arrays, strings, numbers, true/false/null)
struct jval {
    enum kind { NUL, BOOL, NUM, STR, ARR, OBJ } k = NUL;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<jval> a;
    std::vector<std::pair<std::string, jval>> o;
    const jval * get(const std::string & key) const {
        for (auto & p : o) if (p.first == key) return &p.second;
        return nullptr;
    }
};

struct jreader {
    const std::string & s;
    size_t i = 0;
    explicit jreader(const std::string & src) : s(src) {}
    [[noreturn]] void fail(const char * what) { throw probe_error(fmt("bad request JSON at byte %zu: %s", i, what)); }
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i; }
    void put_utf8(std::string & o, uint32_t c) {
        if (c < 0x80) o += (char) c;
        else if (c < 0x800) { o += (char) (0xC0 | (c >> 6)); o += (char) (0x80 | (c & 0x3F)); }
        else if (c < 0x10000) { o += (char) (0xE0 | (c >> 12)); o += (char) (0x80 | ((c >> 6) & 0x3F)); o += (char) (0x80 | (c & 0x3F)); }
        else { o += (char) (0xF0 | (c >> 18)); o += (char) (0x80 | ((c >> 12) & 0x3F)); o += (char) (0x80 | ((c >> 6) & 0x3F)); o += (char) (0x80 | (c & 0x3F)); }
    }
    uint32_t hex4() {
        if (i + 4 > s.size()) fail("short \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else fail("bad \\u escape");
        }
        return v;
    }
    std::string str() {
        if (s[i] != '"') fail("expected a string");
        ++i;
        std::string o;
        while (true) {
            if (i >= s.size()) fail("unterminated string");
            const char c = s[i++];
            if (c == '"') return o;
            if (c != '\\') { o += c; continue; }
            if (i >= s.size()) fail("unterminated escape");
            const char e = s[i++];
            switch (e) {
                case '"': o += '"'; break;
                case '\\': o += '\\'; break;
                case '/': o += '/'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;
                case 't': o += '\t'; break;
                case 'u': {
                    uint32_t c1 = hex4();
                    if (c1 >= 0xD800 && c1 < 0xDC00 && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        i += 2;
                        const uint32_t c2 = hex4();
                        if (c2 >= 0xDC00 && c2 < 0xE000) c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                        else fail("bad surrogate pair");
                    }
                    put_utf8(o, c1);
                    break;
                }
                default: fail("unknown escape");
            }
        }
    }
    jval value() {
        ws();
        if (i >= s.size()) fail("unexpected end");
        jval v;
        const char c = s[i];
        if (c == '{') {
            v.k = jval::OBJ; ++i; ws();
            if (i < s.size() && s[i] == '}') { ++i; return v; }
            while (true) {
                ws();
                std::string key = str();
                ws();
                if (i >= s.size() || s[i] != ':') fail("expected ':'");
                ++i;
                v.o.emplace_back(key, value());
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return v; }
                fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            v.k = jval::ARR; ++i; ws();
            if (i < s.size() && s[i] == ']') { ++i; return v; }
            while (true) {
                v.a.push_back(value());
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return v; }
                fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v.k = jval::STR; v.s = str(); return v; }
        if (s.compare(i, 4, "true") == 0) { v.k = jval::BOOL; v.b = true; i += 4; return v; }
        if (s.compare(i, 5, "false") == 0) { v.k = jval::BOOL; i += 5; return v; }
        if (s.compare(i, 4, "null") == 0) { i += 4; return v; }
        char * end = nullptr;
        v.n = strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) fail("unexpected character");
        v.k = jval::NUM;
        i = (size_t) (end - s.c_str());
        return v;
    }
};

static void emit(const std::string & line) {
    fwrite(line.data(), 1, line.size(), stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

// the top-k next tokens from one row of logits: softmax over the whole vocabulary in double, temperature 1
static std::string next_top_json(const llama_vocab * vocab, const float * logits, int n_vocab, int K) {
    double mx = -INFINITY;
    for (int v = 0; v < n_vocab; ++v) mx = std::max(mx, (double) logits[v]);
    double z = 0.0;
    for (int v = 0; v < n_vocab; ++v) z += std::exp((double) logits[v] - mx);
    std::vector<int> order(n_vocab);
    for (int v = 0; v < n_vocab; ++v) order[v] = v;
    K = std::min(K, n_vocab);
    std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int x, int y) {
        return logits[x] != logits[y] ? logits[x] > logits[y] : x < y;
    });
    std::string o = "[";
    for (int r = 0; r < K; ++r) {
        const int v = order[r];
        std::string tj = token_json(vocab, v);
        tj.pop_back();
        o += (r ? ", " : "") + tj + ", \"prob\": " + jnum(std::exp((double) logits[v] - mx - std::log(z)), 6) + "}";
    }
    return o + "]";
}

// ------------------------------------------------------------------ attention (Live request "attn")
// One word's look-back table: in each attention layer, for each head, the share of attention the word gives to every
// word before it (and to itself). It is the kq_soft_max node of llama.cpp's attention without flash attention, read
// through the eval callback. A second, small context on the same loaded model runs it with flash attention off (flash
// attention fuses this step, so there is no node to read); Live's own context and memory are not touched.

static const int ATTN_MAX_TOKENS = 512;   // the table is tokens x tokens x heads floats per layer; keep it small

struct attn_layer {
    bool seen = false;
    int n_head = 0;
    int64_t n_kv = 0;
    std::vector<float> w;        // [head][token]: the word's row, cells 0..n_tok-1
    double outside = 0.0;        // the most any head gave to cells past the last token (masked: should be 0)
    double sum_min = INFINITY, sum_max = -INFINITY;   // each head's row sum (1 unless the model has attention sinks)
    int visible = -1, first_visible = -1;             // from the mask row: cells the word may look at
    std::string ran_on, mask_type;
};

struct attn_state {
    int n_layer = 0, n_tok = 0, extra = 0;
    std::vector<attn_layer> layers;
    std::vector<uint8_t> raw;
    std::string bad;
};

static bool attn_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * s = (attn_state *) ud;
    const int il = name_layer(t->name, "kq_soft_max-");
    if (ask) return il >= 0;
    if (il < 0 || !s->bad.empty()) return true;
    if (il >= s->n_layer) { s->extra++; return true; }   // e.g. an MTP block after the trunk
    const int n = s->n_tok, row = n - 1;
    // [n_kv, n_tokens, n_head, n_stream]: kq = k x q, then softmax over the cells (ne[0])
    if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || t->ne[1] != n || t->ne[0] < n || t->ne[3] != 1) {
        s->bad = fmt("unexpected layout for %s [%lld, %lld, %lld, %lld] (%s) in a run of %d tokens", t->name,
                     (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                     ggml_type_name(t->type), n);
        return true;
    }
    auto & L = s->layers[il];
    L.seen = true;
    L.n_head = (int) t->ne[2];
    L.n_kv = t->ne[0];
    L.ran_on = where(t);
    L.w.assign((size_t) L.n_head * n, 0.0f);
    std::vector<float> r((size_t) t->ne[0]);
    for (int h = 0; h < L.n_head; ++h) {
        ggml_backend_tensor_get(t, r.data(), (size_t) row * t->nb[1] + (size_t) h * t->nb[2], r.size() * sizeof(float));
        double sum = 0.0, out = 0.0;
        for (int64_t c = 0; c < t->ne[0]; ++c) {
            sum += r[c];
            if (c < n) L.w[(size_t) h * n + c] = r[c];
            else out += r[c];
        }
        L.outside = std::max(L.outside, out);
        L.sum_min = std::min(L.sum_min, sum);
        L.sum_max = std::max(L.sum_max, sum);
    }
    // the mask row: 0 where the word may look, -inf where it may not (the future, padding, and outside a window)
    const ggml_tensor * m = t->src[1];
    if (m && m->buffer && (m->type == GGML_TYPE_F32 || m->type == GGML_TYPE_F16) && m->ne[0] >= n && m->ne[1] > row) {
        const size_t es = ggml_type_size(m->type);
        s->raw.resize((size_t) m->ne[0] * es);
        ggml_backend_tensor_get(m, s->raw.data(), (size_t) row * m->nb[1], s->raw.size());
        L.visible = 0;
        L.mask_type = ggml_type_name(m->type);
        for (int64_t c = 0; c < m->ne[0]; ++c) {
            const float v = read_f(s->raw.data() + c * es, m->type);
            if (std::isinf(v) && v < 0) continue;
            if (c >= n) { s->bad = fmt("%s: the mask lets the word see cell %lld, past the last token", t->name, (long long) c); return true; }
            if (L.first_visible < 0) L.first_visible = (int) c;
            L.visible++;
        }
    }
    return true;
}

// the text of a request: rendered with the model's chat template, or as given (as Live's answers do)
static std::string request_text(const llama_model * model, const llama_vocab * vocab, const jval & req, std::string & how) {
    const jval * jth = req.get("think");
    const bool think = jth ? jth->b : true;
    if (const jval * msgs = req.get("messages")) {
        const char * tmpl = llama_model_chat_template(model, nullptr);
        if (!tmpl) throw probe_error("the model has no chat template; send \"prompt\" with rendered text");
        std::vector<std::string> roles, contents;
        for (auto & m : msgs->a) {
            const jval * r = m.get("role");
            const jval * c = m.get("content");
            if (!r || !c) throw probe_error("each message needs role and content");
            roles.push_back(r->s);
            contents.push_back(c->s);
        }
        std::vector<llama_chat_message> cm;
        size_t total = 0;
        for (size_t k = 0; k < roles.size(); ++k) { cm.push_back({ roles[k].c_str(), contents[k].c_str() }); total += contents[k].size(); }
        std::vector<char> buf(total * 2 + 4096);
        int n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), true, buf.data(), (int32_t) buf.size());
        if (n > (int) buf.size()) {
            buf.resize(n + 1);
            n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), true, buf.data(), (int32_t) buf.size());
        }
        if (n < 0) throw probe_error("llama.cpp's built-in chat templates do not know this model's template");
        std::string text(buf.data(), n);
        how = "llama_chat_apply_template";
        if (!think) {
            const auto tt = tokenize(vocab, "<think>", false, true);
            if (tt.size() == 1 && (llama_vocab_get_attr(vocab, tt[0]) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED))) {
                text += "<think>\n\n</think>\n\n";
                how += " + empty <think></think> (thinking off)";
            }
        }
        return text;
    }
    if (const jval * p = req.get("prompt")) { how = "as given"; return p->s; }
    throw probe_error("a request needs \"messages\" or \"prompt\"");
}

// {"attn": {"messages": [...] | "prompt": "...", "think": false, "word": -1}}: word is the token index (negative counts
// from the end; -1, the last token). Answers {"event": "attn", ...} then {"event": "done", "reason": "attn", ...}.
static void attn_request(llama_model * model, const llama_vocab * vocab, const jval & d, const args_t & a) {
    const auto t0 = std::chrono::steady_clock::now();
    std::string how;
    const std::string text = request_text(model, vocab, d, how);
    const auto toks = tokenize(vocab, text, true, true);
    if (toks.empty()) throw probe_error("attn: the request gave no tokens");
    const jval * jw = d.get("word");
    int word = jw ? (int) jw->n : -1;
    if (word < 0) word += (int) toks.size();
    if (word < 0 || word >= (int) toks.size()) throw probe_error(fmt("attn: word must be 0 to %zu (or negative, from the end)", toks.size() - 1));
    if (word >= ATTN_MAX_TOKENS) throw probe_error(fmt("attn: the word must be one of the first %d tokens (it is token %d)", ATTN_MAX_TOKENS, word));
    const int n = word + 1;   // later tokens can't change this word's row (each word looks back only), so they are not read

    attn_state s;
    s.n_layer = llama_model_n_layer(model);
    s.n_tok = n;
    s.layers.resize(s.n_layer);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) std::max(n, 256);
    cp.n_batch = cp.n_ubatch = (uint32_t) std::max(n, 1);   // one run: every token of it in one table
    cp.n_seq_max = 1;
    cp.swa_full = true;       // window layers keep every cell too, so cell i holds token i in every layer
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (a.threads > 0) { cp.n_threads = a.threads; cp.n_threads_batch = a.threads; }
    cp.cb_eval = attn_cb;
    cp.cb_eval_user_data = &s;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) throw probe_error("attn: llama.cpp could not make the small context with flash attention off (out of memory?)");
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int k = 0; k < n; ++k) {
        batch.token[k] = toks[k]; batch.pos[k] = k; batch.n_seq_id[k] = 1; batch.seq_id[k][0] = 0; batch.logits[k] = k == n - 1;
    }
    batch.n_tokens = n;
    const auto d0 = std::chrono::steady_clock::now();
    const int rc = llama_decode(ctx, batch);
    llama_synchronize(ctx);
    const double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count();
    llama_batch_free(batch);
    llama_free(ctx);
    if (rc != 0) throw probe_error("attn: llama_decode failed");
    if (!s.bad.empty()) throw probe_error("attn: " + s.bad);

    std::string tj = "[";
    for (int k = 0; k < n; ++k) tj += (k ? ", " : "") + token_json(vocab, toks[k], k);
    tj += "]";
    std::string lj = "[";
    int seen = 0;
    for (int il = 0; il < s.n_layer; ++il) {
        const auto & L = s.layers[il];
        lj += il ? ", " : "";
        if (!L.seen) { lj += "{\"il\": " + std::to_string(il) + ", \"seen\": false}"; continue; }
        ++seen;
        std::string hj = "[";
        for (int h = 0; h < L.n_head; ++h) {
            hj += h ? ", [" : "[";
            for (int c = 0; c < n; ++c) hj += (c ? "," : "") + jnum(L.w[(size_t) h * n + c], 4);
            hj += "]";
        }
        hj += "]";
        lj += "{\"il\": " + std::to_string(il) + ", \"seen\": true, \"n_head\": " + std::to_string(L.n_head) +
              ", \"n_kv\": " + std::to_string(L.n_kv) + ", \"visible\": " + std::to_string(L.visible) +
              ", \"first_visible\": " + std::to_string(L.first_visible) + ", \"mask_type\": " + json_str(L.mask_type) +
              ", \"outside\": " + jnum(L.outside, 4) + ", \"sum_min\": " + jnum(L.sum_min, 6) + ", \"sum_max\": " +
              jnum(L.sum_max, 6) + ", \"ran_on\": " + json_str(L.ran_on) + ", \"heads\": " + hj + "}";
    }
    lj += "]";
    const std::string arch = meta(model, "general.architecture");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    emit("{\"event\": \"attn\", \"word\": " + std::to_string(word) + ", \"prompt_tokens\": " + std::to_string(toks.size()) +
         ", \"tokens\": " + tj + ", \"n_layer\": " + std::to_string(s.n_layer) + ", \"layers_seen\": " + std::to_string(seen) +
         ", \"extra_layers_seen\": " + std::to_string(s.extra) + ", \"n_swa\": " + std::to_string(llama_model_n_swa(model)) +
         ", \"head_count\": " + json_str(meta(model, arch + ".attention.head_count")) + ", \"head_count_kv\": " +
         json_str(meta(model, arch + ".attention.head_count_kv")) + ", \"sliding_window\": " +
         json_str(meta(model, arch + ".attention.sliding_window")) + ", \"layers\": " + lj +
         ", \"flash_attn\": \"off\", \"decode_ms\": " + jnum(decode_ms, 6) + ", \"attn_ms\": " + jnum(ms, 6) +
         ", \"read_is\": \"kq_soft_max-<layer> (llama.cpp's attention without flash attention), row of the word, every "
         "head; visible: cells its mask row leaves open; outside: the most any head gave to cells past the last token\"}");
    emit("{\"event\": \"done\", \"reason\": \"attn\", \"watched\": false, \"text\": \"\", \"prompt_how\": " + json_str(how) +
         ", \"prompt_tokens\": " + std::to_string(toks.size()) + ", \"reused_tokens\": 0}");
}

// ------------------------------------------------------------------ the counter (floor 8)
// Live's request {"speed": {...}}: reading speed and writing speed, measured apart, in the loaded process. Both are the
// same call, llama_decode; the only difference is how many tokens go into one call. So it measures:
//   sweep: one text of N tokens read again and again from an empty memory, each time cut into pieces of a different size
//          (1 token per call up to n_ubatch per call). Scores are asked for the last token only, as when Live reads.
//   serve: one prompt read the way Live reads it (pieces of n_ubatch), then up to `max` tokens written, greedy, one
//          llama_decode per token, each call timed on its own.
// Every time is llama_decode plus llama_synchronize, from std::chrono::steady_clock. The callback, when there is one,
// asks for nothing meanwhile (as for "watch": false). The memory is emptied before and after.
// Emits {"event": "speed", ...}, then {"event": "done", "reason": "speed"}.
static std::string speed_render(llama_model * model, const llama_vocab * vocab, const jval & sp, std::string & how) {
    if (const jval * msgs = sp.get("messages")) {
        const char * tmpl = llama_model_chat_template(model, nullptr);
        if (!tmpl) throw probe_error("the model has no chat template; send \"prompt\" with rendered text");
        std::vector<std::string> roles, contents;
        for (auto & m : msgs->a) {
            const jval * r = m.get("role");
            const jval * c = m.get("content");
            if (!r || !c) throw probe_error("each message needs role and content");
            roles.push_back(r->s);
            contents.push_back(c->s);
        }
        std::vector<llama_chat_message> cm;
        size_t total = 0;
        for (size_t k = 0; k < roles.size(); ++k) { cm.push_back({ roles[k].c_str(), contents[k].c_str() }); total += contents[k].size(); }
        std::vector<char> buf(total * 2 + 4096);
        int n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), true, buf.data(), (int32_t) buf.size());
        if (n > (int) buf.size()) {
            buf.resize(n + 1);
            n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), true, buf.data(), (int32_t) buf.size());
        }
        if (n < 0) throw probe_error("llama.cpp's built-in chat templates do not know this model's template");
        std::string text(buf.data(), n);
        how = "llama_chat_apply_template";
        const jval * jth = sp.get("think");
        if (!(jth && jth->b)) {   // thinking off, as Live does it
            const auto tt = tokenize(vocab, "<think>", false, true);
            if (tt.size() == 1 && (llama_vocab_get_attr(vocab, tt[0]) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED))) {
                text += "<think>\n\n</think>\n\n";
                how += " + empty <think></think> (thinking off)";
            }
        }
        return text;
    }
    if (const jval * p = sp.get("prompt")) { how = "as given"; return p->s; }
    throw probe_error("speed needs \"messages\" or \"prompt\"");
}

static void speed_run(llama_model * model, llama_context * ctx, llama_batch & batch, const jval & sp, int n_ctx,
                      int n_ubatch) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_memory_t mem = llama_get_memory(ctx);
    using clk = std::chrono::steady_clock;
    // one timed llama_decode of toks[i, i + n) at positions i.., scores for the last token of toks only
    auto call = [&](const std::vector<llama_token> & toks, size_t i, int n) -> double {
        batch.n_tokens = n;
        for (int k = 0; k < n; ++k) {
            batch.token[k] = toks[i + k]; batch.pos[k] = (llama_pos) (i + k);
            batch.n_seq_id[k] = 1; batch.seq_id[k][0] = 0;
            batch.logits[k] = i + k == toks.size() - 1;
        }
        const auto d0 = clk::now();
        if (llama_decode(ctx, batch) != 0) throw probe_error("llama_decode failed in the speed run");
        llama_synchronize(ctx);
        return std::chrono::duration<double, std::milli>(clk::now() - d0).count();
    };
    // the whole text, from an empty memory, in pieces of `size`: the time of each call
    auto read_all = [&](const std::vector<llama_token> & toks, int size) {
        llama_memory_clear(mem, true);
        std::vector<double> ms;
        for (size_t i = 0; i < toks.size(); i += size) ms.push_back(call(toks, i, (int) std::min<size_t>(size, toks.size() - i)));
        return ms;
    };
    auto list = [](const std::vector<double> & v) {
        std::string o = "[";
        for (size_t k = 0; k < v.size(); ++k) o += (k ? ", " : "") + jnum(v[k], 5);
        return o + "]";
    };
    auto sum = [](const std::vector<double> & v) { double t = 0; for (double x : v) t += x; return t; };

    // ---- sweep ----
    std::string sweep = "null";
    if (const jval * jw = sp.get("sweep")) {
        const jval * jt = jw->get("text");
        if (!jt || jt->s.empty()) throw probe_error("speed.sweep needs \"text\"");
        const jval * jn = jw->get("tokens");
        const int want = jn ? (int) jn->n : 256;
        if (want < 2 || want > n_ctx - 1) throw probe_error(fmt("speed.sweep.tokens must be 2 to %d", n_ctx - 1));
        std::vector<llama_token> toks = tokenize(vocab, jt->s, true, false);
        if (toks.empty()) throw probe_error("the sweep text gave no tokens");
        while ((int) toks.size() < want) {   // the text again, until there are enough tokens
            const auto more = tokenize(vocab, jt->s, false, false);
            toks.insert(toks.end(), more.begin(), more.end());
        }
        toks.resize(want);
        std::vector<int> sizes;
        if (const jval * js = jw->get("sizes")) for (auto & v : js->a) sizes.push_back((int) v.n);
        if (sizes.empty()) for (int s = 1; s <= n_ubatch; s *= 2) sizes.push_back(s);
        for (int & s : sizes) s = std::max(1, std::min({ s, n_ubatch, want }));
        std::sort(sizes.begin(), sizes.end());
        sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
        if (sizes.size() > 16) throw probe_error("speed.sweep.sizes: at most 16 sizes");
        const jval * jr = jw->get("repeat");
        const int reps = jr ? std::max(1, std::min(3, (int) jr->n)) : 1;
        const auto w0 = clk::now();
        read_all(toks, sizes.back());   // warm-up, not counted: the first calls set up the kernels and buffers
        const double warm = std::chrono::duration<double, std::milli>(clk::now() - w0).count();
        std::string runs;
        for (int s : sizes) {
            std::string rep_ms;
            std::vector<double> best;
            double best_t = INFINITY;
            for (int r = 0; r < reps; ++r) {
                const auto ms = read_all(toks, s);
                const double t = sum(ms);
                rep_ms += (r ? ", " : "") + jnum(t, 6);
                if (t < best_t) { best_t = t; best = ms; }
            }
            runs += std::string(runs.empty() ? "" : ", ") + "{\"size\": " + std::to_string(s) + ", \"calls\": " +
                    std::to_string(best.size()) + ", \"decode_ms\": " + jnum(best_t, 6) + ", \"tok_s\": " +
                    jnum(want * 1000.0 / best_t, 6) + ", \"repeats_ms\": [" + rep_ms + "], \"call_ms\": " + list(best) + "}";
        }
        std::string ids = "[";
        for (int k = 0; k < std::min(want, 24); ++k) ids += (k ? ", " : "") + token_json(vocab, toks[k]);
        sweep = "{\"tokens\": " + std::to_string(want) + ", \"first_tokens\": " + ids + "], \"repeat\": " +
                std::to_string(reps) + ", \"kept\": \"the fastest of the repeats\", \"warmup_ms\": " + jnum(warm, 6) +
                ", \"runs\": [" + runs + "]}";
    }

    // ---- serve: read the prompt as Live does, then write, one call per token ----
    std::string serve = "null";
    if (sp.get("messages") || sp.get("prompt")) {
        std::string how;
        const std::string text = speed_render(model, vocab, sp, how);
        const auto toks = tokenize(vocab, text, true, true);
        if (toks.empty()) throw probe_error("the prompt gave no tokens");
        const jval * jm = sp.get("max");
        const int max_new = jm ? std::max(1, std::min(1024, (int) jm->n)) : 64;
        if ((int) toks.size() + 1 > n_ctx) throw probe_error(fmt("the prompt has %zu tokens; the context holds %d", toks.size(), n_ctx));
        const auto read_ms = read_all(toks, n_ubatch);
        llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
        std::vector<double> write_ms;
        std::string words = "[", reason = "max";
        std::vector<llama_token> one(1);
        int pos = (int) toks.size();
        llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        try {
            while (true) {
                if (llama_vocab_is_eog(vocab, tok)) { reason = "end of answer"; break; }
                if ((int) write_ms.size() >= max_new) { reason = "max"; break; }
                if (pos + 1 > n_ctx) { reason = "context full"; break; }
                batch.n_tokens = 1;
                batch.token[0] = tok; batch.pos[0] = pos; batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1;
                const auto d0 = clk::now();
                if (llama_decode(ctx, batch) != 0) throw probe_error("llama_decode failed while writing (speed run)");
                llama_synchronize(ctx);
                write_ms.push_back(std::chrono::duration<double, std::milli>(clk::now() - d0).count());
                words += (write_ms.size() > 1 ? ", " : "") + token_json(vocab, tok);
                tok = llama_sampler_sample(smpl, ctx, -1);
                ++pos;
            }
        } catch (...) { llama_sampler_free(smpl); throw; }
        llama_sampler_free(smpl);
        const double rt = sum(read_ms), wt = sum(write_ms);
        serve = "{\"prompt_how\": " + json_str(how) + ", \"prompt_tokens\": " + std::to_string(toks.size()) +
                ", \"read\": {\"tokens\": " + std::to_string(toks.size()) + ", \"calls\": " + std::to_string(read_ms.size()) +
                ", \"decode_ms\": " + jnum(rt, 6) + ", \"tok_s\": " + jnum(toks.size() * 1000.0 / rt, 6) +
                ", \"call_ms\": " + list(read_ms) + "}, \"write\": {\"tokens\": " + std::to_string(write_ms.size()) +
                ", \"decode_ms\": " + jnum(wt, 6) + ", \"tok_s\": " + jnum(write_ms.empty() ? 0 : write_ms.size() * 1000.0 / wt, 6) +
                ", \"call_ms\": " + list(write_ms) + ", \"words\": " + words + "]}, \"reason\": " + json_str(reason) + "}";
    }
    llama_memory_clear(mem, true);
    emit("{\"event\": \"speed\", \"n_ubatch\": " + std::to_string(n_ubatch) + ", \"n_ctx\": " + std::to_string(n_ctx) +
         ", \"sweep\": " + sweep + ", \"serve\": " + serve + ", \"timing_is\": \"llama_decode plus llama_synchronize per call, "
         "std::chrono::steady_clock, the callback asking for nothing; scores for the last token of a read only, and for "
         "every written token\"}");
    emit("{\"event\": \"done\", \"reason\": \"speed\"}");
}

static void kv_request(llama_model *, llama_context *, llama_batch &, const jval &, const args_t &, const std::string &, int, bool); static std::string cmd_live(const args_t & a) {
    load_backends(a);
    plan_t plan;
    make_plan(a, plan);
    const auto t0 = std::chrono::steady_clock::now();
    llama_model * model = load_model(a, false, a.ngl, &plan.ov);
    const auto t1 = std::chrono::steady_clock::now();
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string arch = meta(model, "general.architecture");
    const int n_vocab = llama_vocab_n_tokens(vocab);

    trace_state st;
    st.n_layer = llama_model_n_layer(model);
    st.obs_router_end = false;
    st.obs_out = false;
    const std::string observe = a.observe_set ? a.observe : "router";   // live watches the routers unless asked
    {
        std::stringstream ss(observe);
        std::string w;
        while (std::getline(ss, w, ',')) {
            if (w == "router") st.obs_router_end = true;
            else if (w == "out") st.obs_out = true;
            else if (!w.empty()) { llama_model_free(model); throw probe_error("live: --observe takes router and/or out"); }
        }
    }
    if (arch == "qwen4exp") st.out_prefix = "l_last-";

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) a.n_ctx;
    cp.n_batch = a.n_batch;
    cp.n_ubatch = a.n_ubatch;
    cp.n_seq_max = 1;
    cp.swa_full = false;
    cp.flash_attn_type = a.fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                       : a.fa == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (a.threads > 0) { cp.n_threads = a.threads; cp.n_threads_batch = a.threads; }
    if (!a.plain) { cp.cb_eval = trace_cb; cp.cb_eval_user_data = &st; }
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); throw probe_error("llama.cpp could not make a context (out of memory?)"); }
    const int n_ctx = (int) llama_n_ctx(ctx);
    const int n_ubatch = (int) std::min(llama_n_batch(ctx), llama_n_ubatch(ctx));
    const bool no_rollback = llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
    st.n_total = n_ctx;
    st.layers.resize(st.n_layer);
    for (auto & L : st.layers) {
        L.experts.assign(n_ctx, {});
        L.weights.assign(n_ctx, {});
        L.w_rank.assign(n_ctx, -1);
        L.norm.assign(n_ctx, NAN);
    }
    llama_batch batch = llama_batch_init(n_ubatch, 0, 1);
    auto cleanup = [&]() { llama_batch_free(batch); llama_free(ctx); llama_model_free(model); };

    // discovery, as in trace: one token observed for nothing, to learn the names that end each router chain
    if (!a.plain && st.obs_router_end) {
        llama_token tok0 = llama_vocab_bos(vocab);
        if (tok0 == LLAMA_TOKEN_NULL) tok0 = tokenize(vocab, "a", false, false).at(0);
        st.discover = true;
        batch.n_tokens = 1;
        batch.token[0] = tok0; batch.pos[0] = 0; batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1;
        const int rc = llama_decode(ctx, batch);
        llama_synchronize(ctx);
        st.discover = false;
        llama_memory_clear(llama_get_memory(ctx), true);
        if (rc != 0) { cleanup(); throw probe_error("llama_decode failed (discovery pass)"); }
        const std::set<std::string> seen(st.seen_names.begin(), st.seen_names.end());
        for (int il = 0; il < st.n_layer; ++il) {
            const std::string n = std::to_string(il);
            const std::string cand[4] = { std::string(W_NAMES[0]) + n, std::string(W_NAMES[1]) + n,
                                          std::string(W_NAMES[2]) + n + " (reshaped)", std::string(W_NAMES[3]) + n };
            for (int r = 3; r >= 0; --r) if (seen.count(cand[r])) { st.router_end[cand[r]] = { il, r }; break; }
        }
    }
    const std::string ne = meta(model, arch + ".expert_count");
    char desc[256] = { 0 };
    llama_model_desc(model, desc, sizeof(desc));
    emit("{\"event\": \"ready\", \"probe\": " + probe_json() + ", \"model\": {\"path\": " + json_str(a.model) +
         ", \"arch\": " + json_str(arch) + ", \"desc\": " + json_str(desc) + ", \"n_layer\": " +
         std::to_string(st.n_layer) + ", \"n_vocab\": " + std::to_string(n_vocab) + ", \"n_expert\": " +
         (ne.empty() ? "0" : ne) + ", \"router_ends_found\": " + std::to_string(st.router_end.size()) +
         ", \"no_rollback\": " + (no_rollback ? "true" : "false") + "}, \"settings\": {\"n_gpu_layers\": " +
         std::to_string(a.ngl) + ", \"n_cpu_moe\": " + std::to_string(a.n_cpu_moe) + ", \"override_tensor\": " +
         json_str(a.ot) + ", \"load_mode\": " + json_str(a.load_mode) + ", \"n_ctx\": " +
         std::to_string(n_ctx) + ", \"n_ubatch\": " + std::to_string(n_ubatch) + ", \"flash_attn\": \"" + a.fa +
         "\", \"callback\": " + (a.plain ? "false" : "true") + ", \"observe\": " + json_str(a.plain ? "" : observe) +
         "}, \"devices\": " + devices_json() + ", \"weights_on\": " + weights_json(st, plan) +
         ", \"tables_on\": " + tables_on_json(st) + ", \"load_ms\": " +
         jnum(std::chrono::duration<double, std::milli>(t1 - t0).count(), 6) + "}");

    // one step's picks: per layer the expert ids (null where llama.cpp did not run the router for this token),
    // the router weights, and the layer output size if observed. The record is cleared after it is sent.
    auto layers_json = [&](int pos) {
        std::string ex = "[", wt = "[", nm = "[";
        for (int il = 0; il < st.n_layer; ++il) {
            auto & L = st.layers[il];
            const char * sep = il ? ", " : "";
            if (L.experts[pos].empty()) { ex += std::string(sep) + "null"; }
            else {
                ex += std::string(sep) + "[";
                for (size_t j = 0; j < L.experts[pos].size(); ++j) ex += (j ? "," : "") + std::to_string(L.experts[pos][j]);
                ex += "]";
            }
            if (L.weights[pos].empty()) { wt += std::string(sep) + "null"; }
            else {
                wt += std::string(sep) + "[";
                for (size_t j = 0; j < L.weights[pos].size(); ++j) wt += (j ? "," : "") + jnum(L.weights[pos][j], 4);
                wt += "]";
            }
            nm += std::string(sep) + jnum(L.norm[pos], 6);
            L.experts[pos].clear(); L.weights[pos].clear(); L.w_rank[pos] = -1; L.norm[pos] = NAN;
        }
        std::string o;
        if (!st.router_end.empty()) o = "\"experts\": " + ex + "], \"weights\": " + wt + "]";   // a model with experts
        if (st.obs_out) o += std::string(o.empty() ? "" : ", ") + "\"out_norm\": " + nm + "]";
        return o;
    };

    std::vector<llama_token> cached;   // the tokens whose memory the context holds
    std::string line;
    // read one request's prompt: render it (chat template) or take it as given, keep what the context already holds,
    // and read the rest in pieces of n_ubatch. Scores are kept for the last token only (like llama-server).
    struct read_out { std::vector<llama_token> toks; size_t keep = 0; std::string how; double read_ms = 0, read_wall = 0; };
    auto read_prompt = [&](const jval & body, bool think, bool plain, bool read_picks) -> read_out {
        // the text: rendered with the model's chat template (llama.cpp's built-in templates), or as given
        std::string text, how;
        if (const jval * msgs = body.get("messages")) {
            const char * tmpl = llama_model_chat_template(model, nullptr);
            if (!tmpl) throw probe_error("the model has no chat template; send \"prompt\" with rendered text");
            std::vector<std::string> roles, contents;
            for (auto & m : msgs->a) {
                const jval * r = m.get("role");
                const jval * c = m.get("content");
                if (!r || !c) throw probe_error("each message needs role and content");
                roles.push_back(r->s);
                contents.push_back(c->s);
            }
            std::vector<llama_chat_message> cm;
            size_t total = 0;
            for (size_t k = 0; k < roles.size(); ++k) { cm.push_back({ roles[k].c_str(), contents[k].c_str() }); total += contents[k].size(); }
            std::vector<char> buf(total * 2 + 4096);
            int n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), true, buf.data(), (int32_t) buf.size());
            if (n > (int) buf.size()) {
                buf.resize(n + 1);
                n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), true, buf.data(), (int32_t) buf.size());
            }
            if (n < 0) throw probe_error("llama.cpp's built-in chat templates do not know this model's template");
            text.assign(buf.data(), n);
            how = "llama_chat_apply_template";
            // thinking off: the empty think block llama-server's Qwen3 template adds for enable_thinking false
            if (!think) {
                const auto tt = tokenize(vocab, "<think>", false, true);
                if (tt.size() == 1 && (llama_vocab_get_attr(vocab, tt[0]) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED))) {
                    text += "<think>\n\n</think>\n\n";
                    how += " + empty <think></think> (thinking off)";
                }
            }
        } else if (const jval * p = body.get("prompt")) {
            text = p->s;
            how = "as given";
        } else {
            throw probe_error("a request needs \"messages\" or \"prompt\"");
        }
        const auto toks = tokenize(vocab, text, true, true);
        if (toks.empty()) throw probe_error("the request gave no tokens");
        if ((int) toks.size() + 1 > n_ctx) throw probe_error(fmt("the prompt has %zu tokens; the context holds %d", toks.size(), n_ctx));

        // keep the memory of the tokens this prompt shares with the last one (like llama-server), else start over
        size_t keep = 0;
        while (keep < cached.size() && keep < toks.size() && cached[keep] == toks[keep]) ++keep;
        if (keep == toks.size()) --keep;   // the last prompt token is always read again, for its scores
        llama_memory_t mem = llama_get_memory(ctx);
        if (keep < cached.size()) {
            if (no_rollback || !llama_memory_seq_rm(mem, 0, (llama_pos) keep, -1)) {
                llama_memory_clear(mem, true);
                keep = 0;
            }
        }
        cached.assign(toks.begin(), toks.begin() + keep);

        // read the prompt in pieces of n_ubatch; scores are kept for the last token only (like llama-server)
        double read_ms = 0.0;
        const auto r0 = std::chrono::steady_clock::now();
        for (size_t i = keep; i < toks.size(); i += n_ubatch) {
            const int n = (int) std::min<size_t>(n_ubatch, toks.size() - i);
            batch.n_tokens = n;
            st.out_pos.clear();
            for (int k = 0; k < n; ++k) {
                batch.token[k] = toks[i + k]; batch.pos[k] = (llama_pos) (i + k);
                batch.n_seq_id[k] = 1; batch.seq_id[k][0] = 0;
                const bool out = i + k == toks.size() - 1;
                batch.logits[k] = out;
                if (out) st.out_pos.push_back((int) (i + k));
            }
            st.pos0 = (int) i; st.n_tok = n;
            for (auto & L : st.layers) { L.topk_seen = 0; L.out_seen = 0; }
            const auto d0 = std::chrono::steady_clock::now();
            if (llama_decode(ctx, batch) != 0) throw probe_error("llama_decode failed while reading the prompt");
            llama_synchronize(ctx);
            read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count();
            if (!st.bad.empty()) { const std::string b = st.bad; st.bad.clear(); throw probe_error(b); }
            for (int k = 0; k < n; ++k) {
                const int pos = (int) (i + k);
                if (read_picks && !plain) {
                    const std::string lj = layers_json(pos);
                    emit("{\"event\": \"step\", \"phase\": \"read\", \"pos\": " + std::to_string(pos) + ", \"token\": " +
                         token_json(vocab, toks[pos]) + (lj.empty() ? "" : ", " + lj) + "}");
                } else if (!plain) {
                    layers_json(pos);   // clears the record
                }
            }
            cached.insert(cached.end(), toks.begin() + i, toks.begin() + i + n);
        }
        const double read_wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
        read_out R;
        R.toks = toks; R.keep = keep; R.how = how; R.read_ms = read_ms; R.read_wall = read_wall;
        return R;
    };
    // ---- the dice tray: llama.cpp's own samplers, one at a time, on the scores after a prompt ----
    // {"dice": {"messages": [...] | "prompt": "...", "think": false, "top_k": 40, "top_p": 0.95, "temp": 0.8, "seed": 1,
    //           "rolls": 100, "show": 200, "beyond": 12}}
    // Runs the same four samplers Live's chain runs (top-k, top-p, temperature, the seeded die), in the same order,
    // with llama_sampler_apply on one candidate array, and sends what each one left. Then it throws that die `rolls`
    // times (one seeded die, thrown again and again, as it is through one answer) and runs llama.cpp's greedy
    // sampler on the same scores: what every Live answer without a temperature writes.
    auto dice = [&](const jval & d) {
        auto num_or = [&](const char * k, double dflt) { const jval * v = d.get(k); return v && v->k == jval::NUM ? v->n : dflt; };
        const jval * jth = d.get("think");
        const bool think = jth ? jth->b : false;
        const double k_d = num_or("top_k", 40), p_d = num_or("top_p", 0.95), t_d = num_or("temp", 0.8), s_d = num_or("seed", 1);
        if (!(k_d >= 1 && k_d <= n_vocab)) throw probe_error(fmt("dice: top_k must be 1 to %d", n_vocab));
        if (!(p_d > 0 && p_d <= 1)) throw probe_error("dice: top_p must be above 0 and at most 1");
        if (!(t_d >= 0 && t_d <= 100)) throw probe_error("dice: temp must be 0 to 100");
        // 4294967295 is LLAMA_DEFAULT_SEED: llama.cpp would pick a seed from the clock, and the rolls could not be replayed
        if (!(s_d >= 0 && s_d < 4294967295.0)) throw probe_error("dice: seed must be 0 to 4294967294");
        const int top_k = (int) k_d;
        const float top_p = (float) p_d, temp = (float) t_d;
        const uint32_t seed = (uint32_t) s_d;
        const int rolls = std::max(0, std::min((int) num_or("rolls", 1), 10000));
        const int show = std::max(1, std::min((int) num_or("show", 200), 2000));
        const int beyond = std::max(0, std::min((int) num_or("beyond", 12), 200));

        st.passive = !a.plain;          // no picks are needed: the engine never stops at a router
        const read_out R = read_prompt(d, think, true, false);
        st.passive = false;

        const auto t0 = std::chrono::steady_clock::now();
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) throw probe_error("dice: llama.cpp kept no scores for the last token");
        // every word's chance at temperature 1, softmax over the whole vocabulary in double (as next_top_json)
        double mx = -INFINITY;
        for (int v = 0; v < n_vocab; ++v) mx = std::max(mx, (double) logits[v]);
        double z = 0.0;
        for (int v = 0; v < n_vocab; ++v) z += std::exp((double) logits[v] - mx);
        const double lz = std::log(z);
        auto p_vocab = [&](llama_token v) { return std::exp((double) logits[v] - mx - lz); };

        std::vector<llama_token_data> base(n_vocab);
        for (llama_token v = 0; v < n_vocab; ++v) base[v] = { v, logits[v], 0.0f };

        // Live today: llama.cpp's greedy sampler on the same scores
        llama_token greedy;
        {
            std::vector<llama_token_data> g = base;
            llama_token_data_array ga = { g.data(), g.size(), -1, false };
            llama_sampler * sg = llama_sampler_init_greedy();
            llama_sampler_apply(sg, &ga);
            llama_sampler_free(sg);
            if (ga.selected < 0) throw probe_error("dice: the greedy sampler selected nothing");
            greedy = g[ga.selected].id;
        }

        // the chain, one sampler at a time, on one array (llama_sampler_sample fills it the same way: every token, its
        // score, unsorted)
        llama_sampler * smp[4] = { llama_sampler_init_top_k(top_k), llama_sampler_init_top_p(top_p, 1),
                                   llama_sampler_init_temp(temp), llama_sampler_init_dist(seed) };
        auto free_all = [&]() { for (auto * s : smp) llama_sampler_free(s); };
        std::vector<llama_token_data> cur = base;
        llama_token_data_array arr = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(smp[0], &arr);
        const std::vector<llama_token_data> after_k(cur.begin(), cur.begin() + arr.size);
        llama_sampler_apply(smp[1], &arr);
        // top-p writes its own chances into the array (softmax over what top-k kept), for the whole top-k set; at p 1 it
        // returns at once and writes nothing
        const bool p_ran = top_p < 1.0f;
        const std::vector<llama_token_data> after_p_all(cur.begin(), cur.begin() + after_k.size());
        const size_t n_p = arr.size;
        std::vector<char> kept_p(n_vocab, 0);
        for (size_t i = 0; i < n_p; ++i) kept_p[cur[i].id] = 1;
        llama_sampler_apply(smp[2], &arr);
        const std::vector<llama_token_data> after_t(cur.begin(), cur.begin() + arr.size);
        const bool sorted_t = arr.sorted;

        std::vector<int> at(n_vocab, -1);   // token id -> its place in the top-k list
        for (size_t i = 0; i < after_k.size(); ++i) at[after_k[i].id] = (int) i;
        std::vector<float> p_topk(after_k.size(), NAN), logit_t(after_k.size(), NAN), p_final(after_k.size(), NAN);
        if (p_ran) for (auto & c : after_p_all) if (at[c.id] >= 0) p_topk[at[c.id]] = c.p;
        for (auto & c : after_t) if (at[c.id] >= 0) logit_t[at[c.id]] = c.logit;

        // the die: llama.cpp's dist sampler, thrown on a fresh copy of the same array each time
        std::vector<int> roll_at;
        std::vector<double> roll_u;
        // its number, reproduced: a std::mt19937 with the same seed and the same uniform_real_distribution as
        // llama_sampler_dist_apply, walked over the same chances. Sent only if it lands where llama.cpp's die landed on
        // every roll (the two are separate builds of the C++ library, so this is checked, not assumed)
        std::mt19937 twin(seed);
        bool twin_ok = true;
        for (int r = 0; r < rolls; ++r) {
            std::vector<llama_token_data> c = after_t;
            llama_token_data_array ca = { c.data(), c.size(), -1, sorted_t };
            llama_sampler_apply(smp[3], &ca);
            if (ca.selected < 0 || ca.selected >= (int64_t) c.size()) { free_all(); throw probe_error("dice: the die selected nothing"); }
            if (r == 0) for (auto & x : c) if (at[x.id] >= 0) p_final[at[x.id]] = x.p;
            roll_at.push_back(at[c[ca.selected].id]);
            std::uniform_real_distribution<double> ud(0.0f, 1.0f);
            const double u = ud(twin);
            roll_u.push_back(u);
            int64_t mine = c.size() == 1 ? 0 : -1;
            if (mine < 0) {
                float max_l = after_t[0].logit;
                if (!sorted_t) for (auto & x : after_t) max_l = std::max(max_l, x.logit);
                double sum_cum = 0.0;
                std::vector<float> e(after_t.size());
                for (size_t i = 0; i < after_t.size(); ++i) { e[i] = expf(after_t[i].logit - max_l); sum_cum += e[i]; }
                const double tgt = sum_cum * u;
                double run = 0.0;
                for (size_t i = 0; i < e.size(); ++i) { run += e[i]; if (run >= tgt) { mine = (int64_t) i; break; } }
                if (mine < 0) mine = (int64_t) e.size() - 1;
            }
            if (mine != ca.selected) twin_ok = false;
        }
        std::string names = "[";
        for (int i = 0; i < 4; ++i) names += (i ? ", " : "") + json_str(llama_sampler_name(smp[i]));
        names += "]";
        free_all();

        // the words just past top-k's cut, by score (what top-k threw out first)
        std::vector<llama_token> past;
        if (beyond > 0 && (int) after_k.size() < n_vocab) {
            const int want = std::min(n_vocab, (int) after_k.size() + beyond);
            std::vector<llama_token> order(n_vocab);
            for (int v = 0; v < n_vocab; ++v) order[v] = v;
            std::partial_sort(order.begin(), order.begin() + want, order.end(), [&](llama_token x, llama_token y) {
                return logits[x] != logits[y] ? logits[x] > logits[y] : x < y;
            });
            for (int i = 0; i < want && (int) past.size() < beyond; ++i) if (at[order[i]] < 0) past.push_back(order[i]);
        }
        double mass_k = 0.0;
        for (auto & c : after_k) mass_k += p_vocab(c.id);
        const double dice_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        auto f_or_null = [](float v, int digits) { return std::isnan(v) ? std::string("null") : jnum(v, digits); };
        std::string cands = "[";
        for (size_t i = 0; i < after_k.size() && (int) i < show; ++i) {
            const auto & c = after_k[i];
            std::string tj = token_json(vocab, c.id);
            tj.pop_back();
            cands += (i ? ", " : "") + tj + ", \"logit\": " + jnum(c.logit, 7) + ", \"p_vocab\": " + jnum(p_vocab(c.id), 7) +
                     ", \"p_topk\": " + f_or_null(p_topk[i], 7) + ", \"kept_p\": " + (kept_p[c.id] ? "true" : "false") +
                     ", \"logit_t\": " + (std::isinf(logit_t[i]) ? std::string("\"-inf\"") : f_or_null(logit_t[i], 7)) +
                     ", \"p_final\": " + f_or_null(p_final[i], 7) + "}";
        }
        cands += "]";
        std::string pj = "[";
        for (size_t i = 0; i < past.size(); ++i) {
            std::string tj = token_json(vocab, past[i]);
            tj.pop_back();
            pj += (i ? ", " : "") + tj + ", \"logit\": " + jnum(logits[past[i]], 7) + ", \"p_vocab\": " + jnum(p_vocab(past[i]), 7) + "}";
        }
        pj += "]";
        std::string rj = "[", uj = "[";
        for (size_t i = 0; i < roll_at.size(); ++i) {
            rj += (i ? "," : "") + std::to_string(roll_at[i]);
            uj += (i ? "," : "") + jnum(roll_u[i], 9);
        }
        rj += "]"; uj += "]";
        std::string gj = token_json(vocab, greedy);
        gj.pop_back();
        gj += ", \"at\": " + std::to_string(at[greedy]) + "}";
        emit("{\"event\": \"dice\", \"pos\": " + std::to_string(R.toks.size() - 1) + ", \"n_vocab\": " + std::to_string(n_vocab) +
             ", \"settings\": {\"top_k\": " + std::to_string(top_k) + ", \"top_p\": " + jnum(top_p, 6) + ", \"min_keep\": 1" +
             ", \"temp\": " + jnum(temp, 6) + ", \"seed\": " + std::to_string(seed) + ", \"rolls\": " + std::to_string(rolls) +
             "}, \"chain\": " + names + ", \"sizes\": {\"vocab\": " + std::to_string(n_vocab) + ", \"top_k\": " +
             std::to_string(after_k.size()) + ", \"top_p\": " + std::to_string(n_p) + ", \"temp\": " + std::to_string(after_t.size()) +
             "}, \"top_p_ran\": " + (p_ran ? "true" : "false") + ", \"mass_top_k\": " + jnum(mass_k, 9) +
             ", \"greedy\": " + gj + ", \"cands\": " + cands + ", \"shown\": " + std::to_string(std::min((int) after_k.size(), show)) +
             ", \"beyond\": " + pj + ", \"rolls\": " + rj + ", \"u\": " + (twin_ok ? uj : std::string("null")) +
             ", \"u_check\": " + json_str(rolls == 0 ? "no rolls" : twin_ok ? "the same die number lands on llama.cpp's pick on every roll"
                                                       : "differs from llama.cpp's die on this build: not sent") +
             ", \"dice_ms\": " + jnum(dice_ms, 6) + "}");
        const int n_read = (int) (R.toks.size() - R.keep);
        emit("{\"event\": \"done\", \"reason\": \"dice\", \"watched\": false, \"text\": \"\", \"prompt_how\": " + json_str(R.how) +
             ", \"prompt_tokens\": " + std::to_string(R.toks.size()) + ", \"reused_tokens\": " + std::to_string(R.keep) +
             ", \"read\": {\"tokens\": " + std::to_string(n_read) + ", \"decode_ms\": " + jnum(R.read_ms, 6) +
             ", \"wall_ms\": " + jnum(R.read_wall, 6) + ", \"tok_s\": " + jnum(n_read ? n_read * 1000.0 / R.read_ms : 0, 6) + "}}");
    };
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        try {
            jreader jr(line);
            const jval req = jr.value();
            if (req.k != jval::OBJ) throw probe_error("a request is one JSON object per line");
            if (const jval * q = req.get("quit"); q && q->b) break; if (const jval * jk = req.get("kv")) { if (jk->k != jval::OBJ) throw probe_error("\"kv\" is one JSON object"); kv_request(model, ctx, batch, *jk, a, arch, n_ctx, a.plain); continue; }   // floor 6, look inside
            if (const jval * jd = req.get("dice")) {
                if (jd->k != jval::OBJ) throw probe_error("\"dice\" is one JSON object");
                dice(*jd);
                continue;
            }
            if (const jval * jsp = req.get("speed")) {   // floor 8: reading and writing speed, measured apart
                st.passive = !a.plain;
                cached.clear();                            // the speed run empties the memory
                try { speed_run(model, ctx, batch, *jsp, n_ctx, n_ubatch); } catch (...) { st.passive = false; throw; }
                st.passive = false;
                continue;
            }
            if (const jval * ja = req.get("attn")) {
                if (ja->k != jval::OBJ) throw probe_error("\"attn\" is one JSON object");
                attn_request(model, vocab, *ja, a);
                continue;
            }
            const jval * jm = req.get("max");
            const int max_new = jm ? (int) jm->n : 256;
            const jval * jt = req.get("temp");
            const double temp = jt ? jt->n : 0.0;
            const jval * js = req.get("seed");
            const uint32_t seed = js ? (uint32_t) js->n : 1;
            // the chain's cuts when temp is above 0 (top-k 40, top-p 0.95 unless the request says)
            const jval * jtk = req.get("top_k");
            const int top_k = jtk ? std::max(1, (int) jtk->n) : 40;
            const jval * jtp = req.get("top_p");
            const float top_p = jtp ? (float) std::max(0.0, std::min(1.0, jtp->n)) : 0.95f;
            const jval * jk = req.get("top");
            const int topk = jk ? std::max(1, (int) jk->n) : 5;
            const jval * jr2 = req.get("read_picks");
            const bool read_picks = jr2 ? jr2->b : true;
            const jval * jth = req.get("think");
            const bool think = jth ? jth->b : true;
            // "watch": false runs this request with the callback asking for nothing (the Live-off speed, measured in
            // the same loaded process: the engine never stops at a router, and no picks are sent)
            const jval * jw = req.get("watch");
            const bool plain = a.plain || (jw && jw->k == jval::BOOL && !jw->b);
            st.passive = plain && !a.plain;

            // the text: rendered with the model's chat template (llama.cpp's built-in templates), or as given
            std::string text, how;
            if (const jval * msgs = req.get("messages")) {
                const char * tmpl = llama_model_chat_template(model, nullptr);
                if (!tmpl) throw probe_error("the model has no chat template; send \"prompt\" with rendered text");
                std::vector<std::string> roles, contents;
                for (auto & m : msgs->a) {
                    const jval * r = m.get("role");
                    const jval * c = m.get("content");
                    if (!r || !c) throw probe_error("each message needs role and content");
                    roles.push_back(r->s);
                    contents.push_back(c->s);
                }
                std::vector<llama_chat_message> cm;
                size_t total = 0;
                for (size_t k = 0; k < roles.size(); ++k) { cm.push_back({ roles[k].c_str(), contents[k].c_str() }); total += contents[k].size(); }
                std::vector<char> buf(total * 2 + 4096);
                int n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), true, buf.data(), (int32_t) buf.size());
                if (n > (int) buf.size()) {
                    buf.resize(n + 1);
                    n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), true, buf.data(), (int32_t) buf.size());
                }
                if (n < 0) throw probe_error("llama.cpp's built-in chat templates do not know this model's template");
                text.assign(buf.data(), n);
                how = "llama_chat_apply_template";
                // thinking off: the empty think block llama-server's Qwen3 template adds for enable_thinking false
                if (!think) {
                    const auto tt = tokenize(vocab, "<think>", false, true);
                    if (tt.size() == 1 && (llama_vocab_get_attr(vocab, tt[0]) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED))) {
                        text += "<think>\n\n</think>\n\n";
                        how += " + empty <think></think> (thinking off)";
                    }
                }
            } else if (const jval * p = req.get("prompt")) {
                text = p->s;
                how = "as given";
            } else {
                throw probe_error("a request needs \"messages\" or \"prompt\"");
            }
            const auto toks = tokenize(vocab, text, true, true);
            if (toks.empty()) throw probe_error("the request gave no tokens");
            if ((int) toks.size() + 1 > n_ctx) throw probe_error(fmt("the prompt has %zu tokens; the context holds %d", toks.size(), n_ctx));

            // keep the memory of the tokens this prompt shares with the last one (like llama-server), else start over
            size_t keep = 0;
            while (keep < cached.size() && keep < toks.size() && cached[keep] == toks[keep]) ++keep;
            if (keep == toks.size()) --keep;   // the last prompt token is always read again, for its scores
            llama_memory_t mem = llama_get_memory(ctx);
            if (keep < cached.size()) {
                if (no_rollback || !llama_memory_seq_rm(mem, 0, (llama_pos) keep, -1)) {
                    llama_memory_clear(mem, true);
                    keep = 0;
                }
            }
            cached.assign(toks.begin(), toks.begin() + keep);

            // read the prompt in pieces of n_ubatch; scores are kept for the last token only (like llama-server)
            double read_ms = 0.0;
            const auto r0 = std::chrono::steady_clock::now();
            for (size_t i = keep; i < toks.size(); i += n_ubatch) {
                const int n = (int) std::min<size_t>(n_ubatch, toks.size() - i);
                batch.n_tokens = n;
                st.out_pos.clear();
                for (int k = 0; k < n; ++k) {
                    batch.token[k] = toks[i + k]; batch.pos[k] = (llama_pos) (i + k);
                    batch.n_seq_id[k] = 1; batch.seq_id[k][0] = 0;
                    const bool out = i + k == toks.size() - 1;
                    batch.logits[k] = out;
                    if (out) st.out_pos.push_back((int) (i + k));
                }
                st.pos0 = (int) i; st.n_tok = n;
                for (auto & L : st.layers) { L.topk_seen = 0; L.out_seen = 0; }
                const auto d0 = std::chrono::steady_clock::now();
                if (llama_decode(ctx, batch) != 0) throw probe_error("llama_decode failed while reading the prompt");
                llama_synchronize(ctx);
                read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count();
                if (!st.bad.empty()) { const std::string b = st.bad; st.bad.clear(); throw probe_error(b); }
                for (int k = 0; k < n; ++k) {
                    const int pos = (int) (i + k);
                    if (read_picks && !plain) {
                        const std::string lj = layers_json(pos);
                        emit("{\"event\": \"step\", \"phase\": \"read\", \"pos\": " + std::to_string(pos) + ", \"token\": " +
                             token_json(vocab, toks[pos]) + (lj.empty() ? "" : ", " + lj) + "}");
                    } else if (!plain) {
                        layers_json(pos);   // clears the record
                    }
                }
                cached.insert(cached.end(), toks.begin() + i, toks.begin() + i + n);
            }
            const double read_wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();

            // write: sample from the last scores, read the new token, repeat
            llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
            if (temp <= 0.0) llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
            else {
                llama_sampler_chain_add(smpl, llama_sampler_init_top_k(top_k));
                llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
                llama_sampler_chain_add(smpl, llama_sampler_init_temp((float) temp));
                llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));
            }
            std::string out_text, reason = "max";
            int written = 0;
            double write_ms = 0.0;
            int pos = (int) toks.size();
            std::string next = next_top_json(vocab, llama_get_logits_ith(ctx, -1), n_vocab, topk);
            llama_token tok = llama_sampler_sample(smpl, ctx, -1);
            emit("{\"event\": \"step\", \"phase\": \"read-end\", \"pos\": " + std::to_string(pos - 1) + ", \"next\": " + next +
                 ", \"chosen\": " + token_json(vocab, tok) + "}");
            const auto w0 = std::chrono::steady_clock::now();
            while (true) {
                if (llama_vocab_is_eog(vocab, tok)) { reason = "end of answer"; break; }
                if (written >= max_new) { reason = "max"; break; }
                if (pos + 1 > n_ctx) { reason = "context full"; break; }
                out_text += piece_of(vocab, tok);
                batch.n_tokens = 1;
                batch.token[0] = tok; batch.pos[0] = pos; batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1;
                st.out_pos.assign(1, pos);
                st.pos0 = pos; st.n_tok = 1;
                for (auto & L : st.layers) { L.topk_seen = 0; L.out_seen = 0; }
                const auto d0 = std::chrono::steady_clock::now();
                if (llama_decode(ctx, batch) != 0) { llama_sampler_free(smpl); throw probe_error("llama_decode failed while writing"); }
                llama_synchronize(ctx);
                write_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count();
                if (!st.bad.empty()) { llama_sampler_free(smpl); const std::string b = st.bad; st.bad.clear(); throw probe_error(b); }
                cached.push_back(tok);
                ++written;
                const std::string lj = plain ? std::string() : layers_json(pos);
                next = next_top_json(vocab, llama_get_logits_ith(ctx, -1), n_vocab, topk);
                const llama_token nt = llama_sampler_sample(smpl, ctx, -1);
                emit("{\"event\": \"step\", \"phase\": \"write\", \"pos\": " + std::to_string(pos) + ", \"token\": " +
                     token_json(vocab, tok) + (lj.empty() ? "" : ", " + lj) + ", \"next\": " + next + ", \"chosen\": " +
                     token_json(vocab, nt) + "}");
                tok = nt;
                ++pos;
            }
            const double write_wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
            llama_sampler_free(smpl);
            const int n_read = (int) (toks.size() - keep);
            st.passive = false;
            // the notepad after this answer: cells sequence 0 holds, and the bytes llama.cpp would save for it
            llama_memory_t mem_end = llama_get_memory(ctx);
            const llama_pos pmin = llama_memory_seq_pos_min(mem_end, 0), pmax = llama_memory_seq_pos_max(mem_end, 0);
            const size_t state_bytes = llama_state_seq_get_size(ctx, 0);
            emit("{\"event\": \"done\", \"reason\": " + json_str(reason) + ", \"watched\": " + (plain ? "false" : "true") +
                 ", \"text\": " + json_str(out_text) +
                 ", \"prompt_how\": " + json_str(how) + ", \"prompt_tokens\": " + std::to_string(toks.size()) +
                 ", \"reused_tokens\": " + std::to_string(keep) +
                 ", \"memory\": {\"pos_min\": " + std::to_string(pmin) + ", \"pos_max\": " + std::to_string(pmax) +
                 ", \"n_ctx\": " + std::to_string(n_ctx) + ", \"state_bytes\": " + std::to_string(state_bytes) + "}" +
                 ", \"read\": {\"tokens\": " + std::to_string(n_read) + ", \"decode_ms\": " + jnum(read_ms, 6) +
                 ", \"wall_ms\": " + jnum(read_wall, 6) + ", \"tok_s\": " + jnum(n_read ? n_read * 1000.0 / read_ms : 0, 6) +
                 "}, \"write\": {\"tokens\": " + std::to_string(written) + ", \"decode_ms\": " + jnum(write_ms, 6) +
                 ", \"wall_ms\": " + jnum(write_wall, 6) + ", \"tok_s\": " + jnum(written ? written * 1000.0 / write_ms : 0, 6) +
                 ", \"wall_tok_s\": " + jnum(written ? written * 1000.0 / write_wall : 0, 6) +
                 "}, \"timing_is\": \"decode_ms: llama_decode plus synchronize only (the engine's work, with the callback "
                 "when it is on); wall_ms: also scoring the top next tokens, sampling and sending the lines\"}");
        } catch (const std::exception & e) {
            st.passive = false;
            emit("{\"event\": \"error\", \"error\": " + json_str(e.what()) + "}");
        }
    }
    cleanup();
    return "";
}

// ------------------------------------------------------------------ eval
//
// Floor 11, the inspector: how good is this file, measured against a fixed list. One run, one model, one JSON answer:
//   1. perplexity: the job's text is read once, and at every position the model's chance for the word that really
//      comes next is taken from its full softmax (double, temperature 1, like next_top_json). Surprise = -ln(chance);
//      perplexity = e^(mean surprise). Every token after the first is scored (the first has nothing before it).
//   2. questions: each question goes in the model's own chat template (thinking off, as Live's "think": false), the
//      answer is written greedily (always the top word: no die, so two runs and two files are comparable), and the
//      known answer is also scored word by word as if the model had written it (its chance, its rank).
// The job comes in a file (--file JOB.json):
//   {"text": "...", "questions": [{"id": "q1", "ask": "...", "answer": "Paris"}], "max": 48, "think": false, "top": 3}
// Grading (does the answer contain the known answer?) is not done here: the helper does it, and says how.

// one row of logits as chances: the chance and rank of `want`, the top few, and the row's own entropy
struct row_stats { double p = 0, nll = 0, entropy = 0; int rank = 0; std::vector<std::pair<int, double>> top; };

static row_stats score_row(const float * logits, int n_vocab, int want, int K) {
    row_stats r;
    double mx = -INFINITY;
    for (int v = 0; v < n_vocab; ++v) mx = std::max(mx, (double) logits[v]);
    double z = 0.0;
    for (int v = 0; v < n_vocab; ++v) z += std::exp((double) logits[v] - mx);
    const double lz = std::log(z);
    double h = 0.0;
    for (int v = 0; v < n_vocab; ++v) {
        const double lp = (double) logits[v] - mx - lz;
        if (lp > -700) h -= std::exp(lp) * lp;
    }
    r.entropy = h;
    if (want >= 0) {
        const float lw = logits[want];
        r.nll = -((double) lw - mx - lz);
        r.p = std::exp(-r.nll);
        for (int v = 0; v < n_vocab; ++v) if (logits[v] > lw || (logits[v] == lw && v < want)) ++r.rank;
    }
    K = std::min(K, n_vocab);
    std::vector<int> order(n_vocab);
    for (int v = 0; v < n_vocab; ++v) order[v] = v;
    std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int x, int y) {
        return logits[x] != logits[y] ? logits[x] > logits[y] : x < y;
    });
    for (int k = 0; k < K; ++k) r.top.push_back({ order[k], std::exp((double) logits[order[k]] - mx - lz) });
    return r;
}

static std::string top_json(const llama_vocab * vocab, const row_stats & r) {
    std::string o = "[";
    for (size_t k = 0; k < r.top.size(); ++k) {
        std::string tj = token_json(vocab, r.top[k].first);
        tj.pop_back();
        o += (k ? ", " : "") + tj + ", \"p\": " + jnum(r.top[k].second, 6) + "}";
    }
    return o + "]";
}

static std::string cmd_eval(const args_t & a) {
    if (a.file.empty()) throw probe_error("eval needs --file JOB.json (see the eval section of icecore-probe.cpp)");
    const std::string job_text = read_file(a.file);
    jreader jr(job_text);
    const jval job = jr.value();
    if (job.k != jval::OBJ) throw probe_error("the eval job is one JSON object");
    const jval * jtext = job.get("text");
    const jval * jqs = job.get("questions");
    const jval * jmax = job.get("max");
    const int max_new = jmax ? std::max(1, (int) jmax->n) : 48;
    const jval * jth = job.get("think");
    const bool think = jth ? jth->b : false;
    const jval * jtop = job.get("top");
    const int K = jtop ? std::max(1, std::min(10, (int) jtop->n)) : 3;

    load_backends(a);
    plan_t plan;
    make_plan(a, plan);
    const auto t0 = std::chrono::steady_clock::now();
    llama_model * model = load_model(a, false, a.ngl, &plan.ov);
    const auto t1 = std::chrono::steady_clock::now();
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string arch = meta(model, "general.architecture");
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) a.n_ctx;
    cp.n_batch = a.n_batch;
    cp.n_ubatch = a.n_ubatch;
    cp.n_seq_max = 1;
    cp.swa_full = false;
    cp.flash_attn_type = a.fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                       : a.fa == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (a.threads > 0) { cp.n_threads = a.threads; cp.n_threads_batch = a.threads; }
    cp.no_perf = true;   // no callback: the inspector only reads the final scores, so the engine runs as it always does
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); throw probe_error("llama.cpp could not make a context (out of memory?)"); }
    const int n_ctx = (int) llama_n_ctx(ctx);
    const int n_ubatch = (int) std::min(llama_n_batch(ctx), llama_n_ubatch(ctx));
    llama_batch batch = llama_batch_init(n_ubatch, 0, 1);
    auto cleanup = [&]() { llama_batch_free(batch); llama_free(ctx); llama_model_free(model); };
    llama_memory_t mem = llama_get_memory(ctx);

    // read toks[from..] after a clean memory of toks[0..from); scores kept for every position in `want_out`
    // (a callback per scored position: row of logits, position)
    auto read = [&](const std::vector<llama_token> & toks, size_t from, size_t out_from,
                    const std::function<void(const float *, size_t)> & on_row) {
        for (size_t i = from; i < toks.size(); i += n_ubatch) {
            const int n = (int) std::min<size_t>(n_ubatch, toks.size() - i);
            batch.n_tokens = n;
            for (int k = 0; k < n; ++k) {
                batch.token[k] = toks[i + k]; batch.pos[k] = (llama_pos) (i + k);
                batch.n_seq_id[k] = 1; batch.seq_id[k][0] = 0;
                batch.logits[k] = i + k >= out_from;
            }
            if (llama_decode(ctx, batch) != 0) throw probe_error("llama_decode failed while reading");
            llama_synchronize(ctx);
            for (int k = 0; k < n; ++k) if (i + k >= out_from) on_row(llama_get_logits_ith(ctx, k), i + k);
        }
    };
    auto ms_since = [](std::chrono::steady_clock::time_point s) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count();
    };

    std::string o;
    try {
        // ---- 1. perplexity on the fixed text ----
        std::string ppl_json = "null";
        if (jtext && jtext->k == jval::STR && !jtext->s.empty()) {
            auto toks = tokenize(vocab, jtext->s, true, false);   // BOS as the model asks; the text's own words only
            const size_t all = toks.size();
            bool cut = false;
            if ((int) toks.size() > n_ctx) { toks.resize(n_ctx); cut = true; }
            if (toks.size() < 2) throw probe_error("the text gave fewer than two tokens: nothing to score");
            llama_memory_clear(mem, true);
            const bool bos = llama_vocab_get_add_bos(vocab) && toks[0] == llama_vocab_bos(vocab);
            const size_t first = bos ? 1 : 1;   // with a BOS, the first word of the text is scored after it
            std::vector<row_stats> rows(toks.size());
            const auto r0 = std::chrono::steady_clock::now();
            read(toks, 0, first - 1, [&](const float * lg, size_t pos) {
                if (pos + 1 < toks.size()) rows[pos + 1] = score_row(lg, n_vocab, toks[pos + 1], K);
            });
            const double read_ms = ms_since(r0);
            double sum = 0.0;
            int n = 0;
            std::string items;
            for (size_t i = 0; i < toks.size(); ++i) {
                std::string tj = token_json(vocab, toks[i], (int) i);
                if (i < first) { items += (i ? ", " : "") + tj; continue; }
                tj.pop_back();
                const row_stats & r = rows[i];
                sum += r.nll; ++n;
                items += (i ? ", " : "") + tj + ", \"p\": " + jnum(r.p, 6) + ", \"nll\": " + jnum(r.nll, 6) +
                         ", \"rank\": " + std::to_string(r.rank) + ", \"entropy\": " + jnum(r.entropy, 5) +
                         ", \"top\": " + top_json(vocab, r) + "}";
            }
            ppl_json = "{\"tokens_in_text\": " + std::to_string(all) + ", \"cut_to_context\": " + (cut ? "true" : "false") +
                       ", \"scored\": " + std::to_string(n) + ", \"nll_sum\": " + jnum(sum, 9) +
                       ", \"nll_mean\": " + jnum(sum / n, 9) + ", \"ppl\": " + jnum(std::exp(sum / n), 9) +
                       ", \"bos\": " + (bos ? "true" : "false") + ", \"read_ms\": " + jnum(read_ms, 6) +
                       ", \"how\": \"one pass over the text in pieces of n_ubatch, scores kept at every position; chance = "
                       "softmax over the whole vocabulary in double at temperature 1; nll = -ln(chance); ppl = "
                       "exp(nll_sum / scored). The first token is not scored (nothing comes before it).\""
                       ", \"tokens\": [" + items + "]}";
        }

        // ---- 2. the question set ----
        std::string qs_json = "[";
        const char * tmpl = llama_model_chat_template(model, nullptr);
        if (jqs && jqs->k == jval::ARR) {
            for (size_t qi = 0; qi < jqs->a.size(); ++qi) {
                const jval & q = jqs->a[qi];
                const jval * jid = q.get("id");
                const jval * jask = q.get("ask");
                const jval * jans = q.get("answer");
                if (!jask || jask->k != jval::STR) throw probe_error("each question needs \"ask\"");
                const std::string ask = jask->s, ans = jans && jans->k == jval::STR ? jans->s : "";
                std::string text, how;
                if (tmpl) {
                    llama_chat_message msg = { "user", ask.c_str() };
                    std::vector<char> buf(ask.size() * 2 + 4096);
                    int n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
                    if (n > (int) buf.size()) {
                        buf.resize(n + 1);
                        n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
                    }
                    if (n >= 0) {
                        text.assign(buf.data(), n);
                        how = "llama_chat_apply_template";
                        if (!think) {   // the same empty think block as live (thinking off)
                            const auto tt = tokenize(vocab, "<think>", false, true);
                            if (tt.size() == 1 && (llama_vocab_get_attr(vocab, tt[0]) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED))) {
                                text += "<think>\n\n</think>\n\n";
                                how += " + empty <think></think> (thinking off)";
                            }
                        }
                    }
                }
                if (how.empty()) { text = "Question: " + ask + "\nAnswer:"; how = "no chat template llama.cpp knows: plain \"Question: ...\\nAnswer:\""; }
                const auto ptoks = tokenize(vocab, text, true, true);
                if ((int) ptoks.size() + max_new + 1 > n_ctx) throw probe_error(fmt("question %zu has %zu tokens; with the answer it does not fit the context of %d", qi + 1, ptoks.size(), n_ctx));

                // a) the model's own answer, greedy
                const auto q0 = std::chrono::steady_clock::now();
                llama_memory_clear(mem, true);
                std::vector<float> last(n_vocab);
                read(ptoks, 0, ptoks.size() - 1, [&](const float * lg, size_t) { std::copy(lg, lg + n_vocab, last.begin()); });
                std::string steps, out_text, reason = "max";
                int pos = (int) ptoks.size();
                for (int w = 0; ; ++w) {
                    row_stats r = score_row(last.data(), n_vocab, -1, K);
                    const llama_token tok = r.top[0].first;   // greedy: the top word (ties: the lower id, as next_top_json)
                    r.p = r.top[0].second;
                    const double second = r.top.size() > 1 ? r.top[1].second : 0.0;
                    std::string tj = token_json(vocab, tok, w);
                    tj.pop_back();
                    steps += (w ? ", " : "") + tj + ", \"p\": " + jnum(r.p, 6) + ", \"margin\": " + jnum(r.p - second, 6) +
                             ", \"entropy\": " + jnum(r.entropy, 5) + ", \"eog\": " + (llama_vocab_is_eog(vocab, tok) ? "true" : "false") +
                             ", \"top\": " + top_json(vocab, r) + "}";
                    if (llama_vocab_is_eog(vocab, tok)) { reason = "end of answer"; break; }
                    if (w >= max_new) { reason = "max"; break; }
                    out_text += piece_of(vocab, tok, false);
                    batch.n_tokens = 1;
                    batch.token[0] = tok; batch.pos[0] = pos; batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1;
                    if (llama_decode(ctx, batch) != 0) throw probe_error("llama_decode failed while writing");
                    llama_synchronize(ctx);
                    const float * lg = llama_get_logits_ith(ctx, -1);
                    std::copy(lg, lg + n_vocab, last.begin());
                    ++pos;
                }
                const double write_ms = ms_since(q0);

                // b) the known answer, scored word by word as if the model had written it (teacher forcing)
                std::string exp_json = "null";
                if (!ans.empty()) {
                    auto full = tokenize(vocab, text + ans, true, true);
                    std::vector<llama_token> atoks;
                    std::string split_how;
                    if (full.size() > ptoks.size() && std::equal(ptoks.begin(), ptoks.end(), full.begin())) {
                        atoks.assign(full.begin() + ptoks.size(), full.end());
                        split_how = "the question and the answer tokenized together; the answer's tokens are the ones after the question's";
                    } else {
                        atoks = tokenize(vocab, ans, false, false);
                        full = ptoks;
                        full.insert(full.end(), atoks.begin(), atoks.end());
                        split_how = "together they split differently at the seam, so the answer was tokenized on its own";
                    }
                    if ((int) full.size() > n_ctx) throw probe_error("the known answer does not fit the context");
                    llama_memory_clear(mem, true);
                    std::vector<row_stats> rows(full.size());
                    read(full, 0, ptoks.size() - 1, [&](const float * lg, size_t p) {
                        if (p + 1 < full.size()) rows[p + 1] = score_row(lg, n_vocab, full[p + 1], K);
                    });
                    double sum = 0.0;
                    std::string items;
                    for (size_t i = ptoks.size(); i < full.size(); ++i) {
                        std::string tj = token_json(vocab, full[i], (int) (i - ptoks.size()));
                        tj.pop_back();
                        sum += rows[i].nll;
                        items += (i > ptoks.size() ? ", " : "") + tj + ", \"p\": " + jnum(rows[i].p, 6) + ", \"rank\": " +
                                 std::to_string(rows[i].rank) + ", \"top\": " + top_json(vocab, rows[i]) + "}";
                    }
                    exp_json = "{\"text\": " + json_str(ans) + ", \"nll_sum\": " + jnum(sum, 9) + ", \"p_all\": " +
                               jnum(std::exp(-sum), 6) + ", \"split_how\": " + json_str(split_how) + ", \"tokens\": [" + items + "]}";
                }
                qs_json += std::string(qi ? ",\n  " : "\n  ") + "{\"id\": " + json_str(jid && jid->k == jval::STR ? jid->s : std::to_string(qi + 1)) +
                           ", \"ask\": " + json_str(ask) + ", \"prompt_how\": " + json_str(how) + ", \"prompt_tokens\": " +
                           std::to_string(ptoks.size()) + ", \"answer\": " + json_str(out_text) +
                           (utf8_valid(out_text) ? "" : ", \"answer_hex\": \"" + hex(out_text) + "\"") +
                           ", \"reason\": " + json_str(reason) + ", \"write_ms\": " + jnum(write_ms, 6) +
                           ", \"steps\": [" + steps + "], \"known\": " + exp_json + "}";
            }
        }
        qs_json += "]";

        char desc[256] = { 0 };
        llama_model_desc(model, desc, sizeof(desc));
        o = "{\"ok\": true, \"command\": \"eval\", \"probe\": " + probe_json() + ",\n \"model\": {\"path\": " + json_str(a.model) +
            ", \"arch\": " + json_str(arch) + ", \"desc\": " + json_str(desc) + ", \"n_vocab\": " + std::to_string(n_vocab) +
            ", \"n_params\": " + std::to_string(llama_model_n_params(model)) + ", \"size_bytes\": " +
            std::to_string(llama_model_size(model)) + "},\n \"settings\": {\"n_gpu_layers\": " + std::to_string(a.ngl) +
            ", \"n_cpu_moe\": " + std::to_string(a.n_cpu_moe) + ", \"override_tensor\": " + json_str(a.ot) +
            ", \"load_mode\": " + json_str(a.load_mode) + ", \"n_ctx\": " + std::to_string(n_ctx) + ", \"n_ubatch\": " + std::to_string(n_ubatch) +
            ", \"flash_attn\": \"" + a.fa + "\", \"max\": " + std::to_string(max_new) + ", \"think\": " + (think ? "true" : "false") +
            ", \"top\": " + std::to_string(K) + ", \"sampler\": \"greedy (the top word every time)\"}, \"load_ms\": " +
            jnum(std::chrono::duration<double, std::milli>(t1 - t0).count(), 6) + ",\n \"perplexity\": " + ppl_json +
            ",\n \"questions\": " + qs_json + "}\n";
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
    return o;
}

// ------------------------------------------------------------------ lora
//
// Floor 10, the renovation: what a LoRA adapter does to the words. One model, one adapter (llama_adapter_lora_init),
// one prompt. For each scale asked (0 = the base model alone, 1 = the adapter at full strength), the answer is written
// greedily (the top word every time, so the runs are comparable), with the top chances at every step. Then the
// adapter, at every scale above 0, reads the base model's own answer word by word, so the same words are scored
// both ways: how much more or less likely the adapter finds each word the base model chose.
// The job comes in a file (--file JOB.json):
//   {"lora": "/path/adapter.gguf", "prompt": "Once upon a time", "scales": [0, 1], "max": 40, "top": 5}
// The prompt is read as given (with the start token the model asks for), so any model and adapter work alike.

static std::string cmd_lora(const args_t & a) {
    if (a.file.empty()) throw probe_error("lora needs --file JOB.json (see the lora section of icecore-probe.cpp)");
    const std::string job_text = read_file(a.file);
    jreader jr(job_text);
    const jval job = jr.value();
    if (job.k != jval::OBJ) throw probe_error("the lora job is one JSON object");
    const jval * jl = job.get("lora");
    const jval * jp = job.get("prompt");
    if (!jl || jl->k != jval::STR || jl->s.empty()) throw probe_error("the lora job needs \"lora\": the adapter's path");
    if (!jp || jp->k != jval::STR || jp->s.empty()) throw probe_error("the lora job needs \"prompt\"");
    std::vector<float> scales;
    if (const jval * js = job.get("scales"); js && js->k == jval::ARR)
        for (auto & v : js->a) scales.push_back((float) std::max(0.0, std::min(4.0, v.n)));
    if (scales.empty()) scales = { 0.0f, 1.0f };
    if (scales.size() > 6) throw probe_error("at most 6 scales");
    if (std::find(scales.begin(), scales.end(), 0.0f) == scales.end()) scales.insert(scales.begin(), 0.0f);   // the base model always runs
    const jval * jmax = job.get("max");
    const int max_new = jmax ? std::max(1, std::min(256, (int) jmax->n)) : 40;
    const jval * jtop = job.get("top");
    const int K = jtop ? std::max(1, std::min(10, (int) jtop->n)) : 5;

    load_backends(a);
    plan_t plan;
    make_plan(a, plan);
    const auto t0 = std::chrono::steady_clock::now();
    llama_model * model = load_model(a, false, a.ngl, &plan.ov);
    const auto t1 = std::chrono::steady_clock::now();
    llama_adapter_lora * ad = llama_adapter_lora_init(model, jl->s.c_str());
    const auto t2 = std::chrono::steady_clock::now();
    if (!ad) { llama_model_free(model); throw probe_error("llama.cpp could not load the adapter (not a LoRA for this model?)"); }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) a.n_ctx;
    cp.n_batch = a.n_batch;
    cp.n_ubatch = a.n_ubatch;
    cp.n_seq_max = 1;
    cp.flash_attn_type = a.fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                       : a.fa == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (a.threads > 0) { cp.n_threads = a.threads; cp.n_threads_batch = a.threads; }
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); throw probe_error("llama.cpp could not make a context (out of memory?)"); }
    const int n_ctx = (int) llama_n_ctx(ctx);
    const int n_ubatch = (int) std::min(llama_n_batch(ctx), llama_n_ubatch(ctx));
    llama_batch batch = llama_batch_init(n_ubatch, 0, 1);
    auto cleanup = [&]() { llama_batch_free(batch); llama_free(ctx); llama_model_free(model); };   // frees the adapter too
    llama_memory_t mem = llama_get_memory(ctx);

    // the adapter at this scale; 0 takes it off the context, so the base model runs exactly as without it
    auto set_scale = [&](float s) {
        int32_t rc = s > 0.0f ? llama_set_adapters_lora(ctx, &ad, 1, &s) : llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
        if (rc != 0) throw probe_error("llama_set_adapters_lora failed");
        llama_memory_clear(mem, true);   // the notepad was written by the other weights
    };
    // read toks[0..] in pieces; on_row gets the logits of every position >= out_from
    auto read = [&](const std::vector<llama_token> & toks, size_t out_from, const std::function<void(const float *, size_t)> & on_row) {
        for (size_t i = 0; i < toks.size(); i += n_ubatch) {
            const int n = (int) std::min<size_t>(n_ubatch, toks.size() - i);
            batch.n_tokens = n;
            for (int k = 0; k < n; ++k) {
                batch.token[k] = toks[i + k]; batch.pos[k] = (llama_pos) (i + k);
                batch.n_seq_id[k] = 1; batch.seq_id[k][0] = 0;
                batch.logits[k] = i + k >= out_from;
            }
            if (llama_decode(ctx, batch) != 0) throw probe_error("llama_decode failed while reading");
            llama_synchronize(ctx);
            for (int k = 0; k < n; ++k) if (i + k >= out_from) on_row(llama_get_logits_ith(ctx, k), i + k);
        }
    };

    std::string o;
    try {
        const auto ptoks = tokenize(vocab, jp->s, true, false);
        if (ptoks.empty()) throw probe_error("the prompt gave no tokens");
        if ((int) ptoks.size() + max_new + 1 > n_ctx) throw probe_error(fmt("the prompt has %zu tokens; with the answer it does not fit the context of %d", ptoks.size(), n_ctx));
        std::string prompt_items;
        for (size_t i = 0; i < ptoks.size(); ++i) prompt_items += (i ? ", " : "") + token_json(vocab, ptoks[i], (int) i);

        // 1. each scale writes its own answer, greedy
        std::vector<llama_token> base_answer;
        std::string runs = "[";
        for (size_t si = 0; si < scales.size(); ++si) {
            const auto w0 = std::chrono::steady_clock::now();
            set_scale(scales[si]);
            std::vector<float> last(n_vocab);
            read(ptoks, ptoks.size() - 1, [&](const float * lg, size_t) { std::copy(lg, lg + n_vocab, last.begin()); });
            std::string steps, text, reason = "max";
            std::vector<llama_token> answer;
            int pos = (int) ptoks.size();
            for (int w = 0; ; ++w) {
                row_stats r = score_row(last.data(), n_vocab, -1, K);
                const llama_token tok = r.top[0].first;
                std::string tj = token_json(vocab, tok, w);
                tj.pop_back();
                steps += (w ? ", " : "") + tj + ", \"p\": " + jnum(r.top[0].second, 6) + ", \"entropy\": " + jnum(r.entropy, 5) +
                         ", \"top\": " + top_json(vocab, r) + "}";
                if (llama_vocab_is_eog(vocab, tok)) { reason = "end of answer"; break; }
                if (w >= max_new) break;
                text += piece_of(vocab, tok, false);
                answer.push_back(tok);
                batch.n_tokens = 1;
                batch.token[0] = tok; batch.pos[0] = pos; batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1;
                if (llama_decode(ctx, batch) != 0) throw probe_error("llama_decode failed while writing");
                llama_synchronize(ctx);
                const float * lg = llama_get_logits_ith(ctx, -1);
                std::copy(lg, lg + n_vocab, last.begin());
                ++pos;
            }
            if (scales[si] == 0.0f && base_answer.empty()) base_answer = answer;   // the base model's own answer
            runs += std::string(si ? ",\n  " : "\n  ") + "{\"scale\": " + jnum(scales[si], 4) + ", \"text\": " + json_str(text) +
                    (utf8_valid(text) ? "" : ", \"text_hex\": \"" + hex(text) + "\"") + ", \"reason\": " + json_str(reason) +
                    ", \"ms\": " + jnum(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count(), 6) +
                    ", \"steps\": [" + steps + "]}";
        }
        runs += "]";

        // 2. the same words both ways: every scale above 0 reads the base model's answer, and scores each of its words
        std::string same = "null";
        if (!base_answer.empty()) {
            std::vector<llama_token> all = ptoks;
            all.insert(all.end(), base_answer.begin(), base_answer.end());
            same = "[";
            bool first = true;
            for (float s : scales) {
                set_scale(s);
                std::string items;
                read(all, ptoks.size() - 1, [&](const float * lg, size_t pos) {
                    const size_t w = pos + 1 - ptoks.size();
                    if (w >= base_answer.size()) return;
                    row_stats r = score_row(lg, n_vocab, base_answer[w], K);
                    std::string tj = token_json(vocab, base_answer[w], (int) w);
                    tj.pop_back();
                    items += (w ? ", " : "") + tj + ", \"p\": " + jnum(r.p, 6) + ", \"rank\": " + std::to_string(r.rank) +
                             ", \"top\": " + top_json(vocab, r) + "}";
                });
                same += std::string(first ? "" : ", ") + "{\"scale\": " + jnum(s, 4) + ", \"words\": [" + items + "]}";
                first = false;
            }
            same += "]";
        }

        // the adapter's own header facts, as llama.cpp read them
        std::string am = "{";
        const int32_t nm = llama_adapter_meta_count(ad);
        for (int32_t i = 0; i < nm; ++i) {
            char kb[256] = { 0 }, vb[512] = { 0 };
            if (llama_adapter_meta_key_by_index(ad, i, kb, sizeof(kb)) < 0) continue;
            if (llama_adapter_meta_val_str_by_index(ad, i, vb, sizeof(vb)) < 0) continue;
            am += std::string(am.size() > 1 ? ", " : "") + json_str(kb) + ": " + json_str(vb);
        }
        am += "}";
        char desc[256] = { 0 };
        llama_model_desc(model, desc, sizeof(desc));
        o = "{\"ok\": true, \"command\": \"lora\", \"probe\": " + probe_json() + ",\n \"model\": {\"path\": " + json_str(a.model) +
            ", \"desc\": " + json_str(desc) + ", \"n_vocab\": " + std::to_string(n_vocab) + "},\n \"adapter\": {\"path\": " +
            json_str(jl->s) + ", \"load_ms\": " + jnum(std::chrono::duration<double, std::milli>(t2 - t1).count(), 6) +
            ", \"meta\": " + am + "},\n \"settings\": {\"n_gpu_layers\": " + std::to_string(a.ngl) + ", \"load_mode\": " + json_str(a.load_mode) + ", \"n_ctx\": " +
            std::to_string(n_ctx) + ", \"max\": " + std::to_string(max_new) + ", \"top\": " + std::to_string(K) +
            ", \"sampler\": \"greedy (the top word every time)\", \"how\": \"llama_adapter_lora_init once; llama_set_adapters_lora "
            "with the scale before each run (scale 0: no adapter on the context); the notepad is cleared between runs\"}, \"load_ms\": " +
            jnum(std::chrono::duration<double, std::milli>(t1 - t0).count(), 6) + ",\n \"prompt\": [" + prompt_items + "],\n \"runs\": " +
            runs + ",\n \"same_words\": " + same + "}\n";
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
    return o;
}

// ------------------------------------------------------------------ weights

static std::string cmd_weights(const args_t & a) {
    if (a.model.empty()) throw probe_error("no model given (-m MODEL)");
    if (a.tensor.empty()) throw probe_error("weights needs -t TENSOR");
    if (a.rows.empty()) throw probe_error("weights needs --rows i,j,...");
    llama_log_set(log_cb, nullptr);
    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp = { /*no_alloc*/ true, /*ctx*/ &meta_ctx };
    gguf_context * g = gguf_init_from_file(a.model.c_str(), gp);
    if (!g) throw probe_error("cannot read the GGUF header of " + a.model);
    const int64_t tid = gguf_find_tensor(g, a.tensor.c_str());
    if (tid < 0) { gguf_free(g); ggml_free(meta_ctx); throw probe_error("no tensor named " + a.tensor); }
    const ggml_type type = gguf_get_tensor_type(g, tid);
    const int64_t * ne = gguf_get_tensor_ne(g, tid);
    const int64_t nrows = ne[1] * ne[2] * ne[3];
    const size_t row_bytes = ggml_row_size(type, ne[0]);
    const uint64_t base = (uint64_t) gguf_get_data_offset(g) + gguf_get_tensor_offset(g, tid);
    const auto * tr = ggml_get_type_traits(type);
    std::vector<int64_t> rows;
    {
        std::stringstream ss(a.rows);
        std::string part;
        while (std::getline(ss, part, ',')) {
            if (part.empty()) continue;
            char * end = nullptr;
            long long r = strtoll(part.c_str(), &end, 10);
            if (*end || r < 0 || r >= nrows) {
                gguf_free(g); ggml_free(meta_ctx);
                throw probe_error(fmt("row '%s' is not in 0..%lld", part.c_str(), (long long) nrows - 1));
            }
            rows.push_back(r);
        }
    }
    if (type != GGML_TYPE_F32 && !tr->to_float) {
        gguf_free(g); ggml_free(meta_ctx);
        throw probe_error(std::string("ggml has no decoder for type ") + ggml_type_name(type));
    }
#ifdef _WIN32
    int wl = MultiByteToWideChar(CP_UTF8, 0, a.model.c_str(), -1, nullptr, 0);
    std::wstring w(wl, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, a.model.c_str(), -1, &w[0], wl);
    FILE * f = _wfopen(w.c_str(), L"rb");
#else
    FILE * f = fopen(a.model.c_str(), "rb");
#endif
    if (!f) { gguf_free(g); ggml_free(meta_ctx); throw probe_error("cannot open " + a.model); }
    std::string o = "{\"ok\": true, \"command\": \"weights\", \"probe\": " + probe_json() + ",\n \"model\": " +
                    json_str(a.model) + ", \"tensor\": " + json_str(a.tensor) + ", \"type\": " +
                    json_str(ggml_type_name(type)) + ", \"shape\": [";
    int nd = 1;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) if (ne[d] != 1) nd = d + 1;
    for (int d = 0; d < nd; ++d) o += (d ? ", " : "") + std::to_string(ne[d]);
    o += "], \"n_rows\": " + std::to_string(nrows) + ", \"row_bytes\": " + std::to_string(row_bytes) +
         ", \"data_offset\": " + std::to_string(base) +
         ", \"decoded_with\": \"ggml_get_type_traits(type)->to_float (F32 copied as is)\", \"floats\": \"%.9g\",\n"
         " \"rows\": [";
    std::vector<uint8_t> buf(row_bytes);
    std::vector<float> vals(ne[0]);
    for (size_t i = 0; i < rows.size(); ++i) {
        const uint64_t off = base + (uint64_t) rows[i] * row_bytes;
#ifdef _WIN32
        const int sk = _fseeki64(f, (long long) off, SEEK_SET);
#else
        const int sk = fseeko(f, (off_t) off, SEEK_SET);
#endif
        if (sk != 0 || fread(buf.data(), 1, row_bytes, f) != row_bytes) {
            fclose(f); gguf_free(g); ggml_free(meta_ctx);
            throw probe_error(fmt("could not read row %lld (file too short?)", (long long) rows[i]));
        }
        if (type == GGML_TYPE_F32) memcpy(vals.data(), buf.data(), row_bytes);
        else tr->to_float(buf.data(), vals.data(), ne[0]);
        o += std::string(i ? ",\n  " : "\n  ") + "{\"row\": " + std::to_string(rows[i]) + ", \"values\": [";
        for (int64_t k = 0; k < ne[0]; ++k) o += (k ? ", " : "") + jnum(vals[k]);
        o += "]}";
    }
    o += "]}\n";
    fclose(f);
    gguf_free(g);
    ggml_free(meta_ctx);
    return o;
}

// ------------------------------------------------------------------ check
//
// Can this llama.cpp build really compute on the card? Listing a card only asks the driver for its name: the build's
// own code is first loaded at the first calculation, so a build that can't run still lists the card and then dies on
// the first word. This runs a small calculation with the operations every model uses (look up rows, multiply by a
// Q4_0 matrix, add, softmax) through ggml's normal path, on each card, and compares it with the CPU's answer. The
// numbers are made up and only used here: no page shows them.

static std::vector<float> check_compute(ggml_backend_dev_t dev) {
    const int n = 256, n_rows = 32, n_ids = 8;
    std::vector<float> table((size_t) n * n_rows), mat((size_t) n * n);
    for (size_t i = 0; i < table.size(); ++i) table[i] = (float) std::sin(0.37 * (double) i);
    for (size_t i = 0; i < mat.size(); ++i) mat[i] = (float) (std::cos(0.11 * (double) i) / 16.0);
    std::vector<int32_t> ids(n_ids);
    for (int i = 0; i < n_ids; ++i) ids[i] = (i * 5) % n_rows;
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q4_0, n) * n);
    ggml_quantize_chunk(GGML_TYPE_Q4_0, mat.data(), q.data(), 0, n, n, nullptr);

    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) throw probe_error("llama.cpp could not start on it");
    ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_rows);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, n, n);
    ggml_tensor * k = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_ids);
    ggml_tensor * h = ggml_get_rows(ctx, t, k);
    ggml_tensor * out = ggml_soft_max(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w, h), h));
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, out);
    std::vector<float> r((size_t) ggml_nelements(out));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_status st = GGML_STATUS_ALLOC_FAILED;
    if (buf) {
        ggml_backend_tensor_set(t, table.data(), 0, ggml_nbytes(t));
        ggml_backend_tensor_set(w, q.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_set(k, ids.data(), 0, ggml_nbytes(k));
        st = ggml_backend_graph_compute(be, g);
        if (st == GGML_STATUS_SUCCESS) ggml_backend_tensor_get(out, r.data(), 0, ggml_nbytes(out));
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    ggml_backend_free(be);
    if (st == GGML_STATUS_ALLOC_FAILED) answer_and_stop({ "memory", "the card's memory is full", g_last_error_log });
    if (st != GGML_STATUS_SUCCESS) throw probe_error("llama.cpp could not finish a calculation on it");
    return r;
}

static std::string cmd_check(const args_t & a) {
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);   // a crash must not wait for a click
#endif
    std::thread([s = a.seconds]() {
        std::this_thread::sleep_for(std::chrono::seconds(s));
        answer_and_stop({ "other", fmt("it gave no answer within %d seconds", s), "no answer" });
    }).detach();
    // tests only: end the way a card in trouble would (the start scripts must cope with each)
    const char * e = getenv("ICECORE_TEST_CARD_CHECK");
    const std::string test = e ? e : "";
    if (test == "fail") answer_and_stop({ "card", "TEST: made to fail", "ICECORE_TEST_CARD_CHECK" });
    if (test == "memory") answer_and_stop({ "memory", "TEST: the card's memory is full", "ICECORE_TEST_CARD_CHECK" });
    if (test == "crash") { volatile int * nowhere = nullptr; *nowhere = 1; }
    while (test == "hang") std::this_thread::sleep_for(std::chrono::seconds(1));

    load_backends(a);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) throw probe_error("llama.cpp's CPU part was not found, so there is nothing to compare with");
    const std::vector<float> want = check_compute(cpu);
    std::string list;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(d);
        const std::string reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(d));
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        if (!a.backend.empty() && reg != a.backend) continue;
        g_check_device = ggml_backend_dev_description(d);
        g_last_error_log.clear();
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<float> got = check_compute(d);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double worst = 0;
        for (size_t j = 0; j < want.size(); ++j) {
            const double diff = std::fabs((double) got[j] - want[j]) / want[j];      // a softmax is never 0 here
            worst = std::isfinite(diff) ? std::max(worst, diff) : INFINITY;
        }
        if (!(worst < 0.05)) throw probe_error("it gave wrong numbers");             // cards round a little differently
        list += std::string(list.empty() ? "" : ", ") + "{\"name\": " + json_str(ggml_backend_dev_name(d)) +
                ", \"description\": " + json_str(g_check_device) + ", \"backend\": " + json_str(reg) +
                ", \"ms\": " + jnum(ms, 6) + ", \"max_rel_diff_from_cpu\": " + jnum(worst, 4) + "}";
    }
    g_check_device.clear();
    if (list.empty()) answer_and_stop({ "no-card", "the test found no card", "" });
    return "{\"ok\": true, \"command\": \"check\", \"probe\": " + probe_json() + ", \"devices\": [" + list + "]}\n";
}

// ------------------------------------------------------------------ roads
//
// How fast each device reads its own memory, timed with the operation that writing one word is made of: a big weight
// table times one word's numbers (ggml_mul_mat with a single column, as in every layer of a decode step). The table is
// of the type given (--type, the model's own), filled with real quantized rows (ggml_quantize_chunk) repeated to the
// size asked for, so the kernel is the one llama.cpp picks for that type. The time is from ggml_backend_graph_compute,
// which waits for the device to finish (ggml_backend_synchronize). For each card, the link (PCIe) is timed too: the
// table is carried over with ggml_backend_tensor_set and read back with ggml_backend_tensor_get, from normal memory.
// Nothing here is a number from a spec sheet: every speed is bytes moved / time measured, on this PC.

struct road_t { size_t bytes = 0; int runs = 0, threads = 0; double best_ms = 0, median_ms = 0; std::string error; };

static std::string road_json(const road_t & r) {
    if (!r.error.empty()) return "{\"error\": " + json_str(r.error) + "}";
    const double gb = (double) r.bytes / 1e9;
    return "{\"bytes\": " + std::to_string(r.bytes) + ", \"runs\": " + std::to_string(r.runs) +
           (r.threads ? ", \"threads\": " + std::to_string(r.threads) : std::string()) +
           ", \"best_ms\": " + jnum(r.best_ms, 6) + ", \"median_ms\": " + jnum(r.median_ms, 6) +
           ", \"gb_s_best\": " + jnum(gb / (r.best_ms / 1000.0), 5) + ", \"gb_s_median\": " + jnum(gb / (r.median_ms / 1000.0), 5) + "}";
}

static void road_times(road_t & r, const std::vector<double> & ms) {
    std::vector<double> s = ms;
    std::sort(s.begin(), s.end());
    r.runs = (int) s.size();
    r.best_ms = s.front();
    r.median_ms = s.size() % 2 ? s[s.size() / 2] : (s[s.size() / 2 - 1] + s[s.size() / 2]) / 2;
}

// one table of `rows` rows of real quantized numbers, repeated: the first 64 rows are quantized for real, the rest copies
static std::vector<uint8_t> road_rows(ggml_type type, int64_t k, int64_t rows) {
    const int64_t n0 = std::min<int64_t>(64, rows);
    std::vector<float> f((size_t) (k * n0));
    for (size_t i = 0; i < f.size(); ++i) f[i] = (float) (std::sin(0.013 * (double) i) * std::cos(0.0007 * (double) i));
    const size_t rb = ggml_row_size(type, k);
    std::vector<uint8_t> one(rb * (size_t) n0);
    ggml_quantize_chunk(type, f.data(), one.data(), 0, n0, k, nullptr);
    return one;
}

// the read road of one device: a `bytes`-sized table of `type`, times one column, timed `want_ms` long (5 runs at least)
static road_t road_read(ggml_backend_dev_t dev, ggml_type type, size_t bytes, int threads, road_t * to_card,
                        road_t * from_card) {
    road_t r;
    const int64_t k = 4096;                                   // a row of 4096 numbers: a common width, a whole number of blocks
    const size_t rb = ggml_row_size(type, k);
    const int64_t rows = std::max<int64_t>(64, (int64_t) (bytes / rb));
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) { r.error = "llama.cpp could not start on it"; return r; }
    if (threads > 0) {
        auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_backend_set_n_threads");
        if (set_threads) set_threads(be, threads); else threads = 0;
    }
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, type, k, rows);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, y);
    auto done = [&]() { ggml_free(ctx); ggml_backend_free(be); };
    if (!ggml_backend_dev_supports_op(dev, y)) { done(); r.error = std::string("it has no kernel for ") + ggml_type_name(type) + " times one column"; return r; }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { done(); r.error = "its memory is too full for the test table"; return r; }
    const bool card = ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
    {   // fill: 64 real rows, copied in pieces of up to 64 MiB (each piece carried over the link to a card)
        const std::vector<uint8_t> one = road_rows(type, k, rows);
        const size_t piece_rows = std::max<size_t>(one.size() / rb, (64u << 20) / rb / (one.size() / rb) * (one.size() / rb));
        std::vector<uint8_t> piece(piece_rows * rb);
        for (size_t o = 0; o < piece.size(); o += one.size()) memcpy(piece.data() + o, one.data(), std::min(one.size(), piece.size() - o));
        const size_t total = ggml_nbytes(w);
        ggml_backend_synchronize(be);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t o = 0; o < total; o += piece.size()) ggml_backend_tensor_set(w, piece.data(), o, std::min(piece.size(), total - o));
        ggml_backend_synchronize(be);
        const double up = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (card && to_card) { to_card->bytes = total; road_times(*to_card, { up }); }
        if (card && from_card) {               // read back: the same pieces, three times
            std::vector<double> t;
            for (int rep = 0; rep < 3; ++rep) {
                const auto t1 = std::chrono::steady_clock::now();
                for (size_t o = 0; o < total; o += piece.size()) ggml_backend_tensor_get(w, piece.data(), o, std::min(piece.size(), total - o));
                t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
            }
            from_card->bytes = total; road_times(*from_card, t);
        }
        std::vector<float> xv((size_t) k);
        for (int64_t i = 0; i < k; ++i) xv[(size_t) i] = (float) std::cos(0.05 * (double) i);
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
    }
    std::vector<double> t;
    double spent = 0;
    ggml_status st = GGML_STATUS_SUCCESS;
    for (int rep = 0; rep < 2 && st == GGML_STATUS_SUCCESS; ++rep) st = ggml_backend_graph_compute(be, g);   // warm-up
    while (st == GGML_STATUS_SUCCESS && (t.size() < 5 || (spent < 1000 && t.size() < 200))) {
        const auto t0 = std::chrono::steady_clock::now();
        st = ggml_backend_graph_compute(be, g);
        const double m = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        t.push_back(m);
        spent += m;
    }
    if (st != GGML_STATUS_SUCCESS) r.error = "llama.cpp could not finish the test on it";
    else { r.bytes = ggml_nbytes(w); r.threads = threads; road_times(r, t); }
    ggml_backend_buffer_free(buf);
    done();
    return r;
}

static ggml_type type_by_name(const std::string & name) {
    std::string want = name;
    for (char & c : want) c = (char) tolower((unsigned char) c);
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const char * n = ggml_type_name((ggml_type) i);
        if (!n || ggml_get_type_traits((ggml_type) i)->blck_size == 0) continue;
        std::string have = n;
        for (char & c : have) c = (char) tolower((unsigned char) c);
        if (have == want) return (ggml_type) i;
    }
    throw probe_error("roads: no ggml type called '" + name + "'");
}

static std::string cmd_roads(const args_t & a) {
    load_backends(a);
    ggml_type type = type_by_name(a.type.empty() ? "q4_K" : a.type);
    std::string type_note;
    if (ggml_quantize_requires_imatrix(type) || 4096 % ggml_blck_size(type) != 0) {
        type_note = std::string(ggml_type_name(type)) + " needs an importance matrix to be made, so q4_K was timed instead";
        type = GGML_TYPE_Q4_K;
    }
    const size_t want = (size_t) std::max(64, a.mib) << 20;
    // the threads a llama.cpp context uses when nobody sets them (Live sets none): llama_context_default_params
    const int live_threads = (int) llama_context_default_params().n_threads;
    const int all_threads = (int) std::thread::hardware_concurrency();
    std::string list;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto type_d = ggml_backend_dev_type(d);
        if (type_d == GGML_BACKEND_DEVICE_TYPE_ACCEL) continue;
        const std::string reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(d));
        if (!a.backend.empty() && reg != a.backend && type_d != GGML_BACKEND_DEVICE_TYPE_CPU) continue;
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(d, &fr, &tot);
        size_t bytes = want;
        if (fr && fr / 4 < bytes) bytes = fr / 4;            // never more than a quarter of what is free
        std::string o = "{\"name\": " + json_str(ggml_backend_dev_name(d)) + ", \"description\": " +
                        json_str(ggml_backend_dev_description(d)) + ", \"type\": \"" + dev_type_name(type_d) +
                        "\", \"backend\": " + json_str(reg) + ", \"memory_free_bytes\": " + std::to_string(fr);
        if (bytes < (64u << 20)) {
            o += ", \"read\": {\"error\": \"less than 64 MiB of its memory is free\"}}";
        } else if (type_d == GGML_BACKEND_DEVICE_TYPE_CPU) {
            const int n1 = a.threads > 0 ? a.threads : live_threads;
            o += ", \"read\": " + road_json(road_read(d, type, bytes, n1, nullptr, nullptr));
            if (all_threads > 0 && all_threads != n1)
                o += ", \"read_all_threads\": " + road_json(road_read(d, type, bytes, all_threads, nullptr, nullptr));
            o += "}";
        } else {
            road_t up, down;
            const road_t r = road_read(d, type, bytes, 0, &up, &down);
            o += ", \"read\": " + road_json(r);
            if (r.error.empty()) o += ", \"link\": {\"to_card\": " + road_json(up) + ", \"from_card\": " + road_json(down) + "}";
            o += "}";
        }
        list += (list.empty() ? "" : ", ") + o;
    }
    return "{\"ok\": true, \"command\": \"roads\", \"probe\": " + probe_json() + ", \"type\": " +
           json_str(ggml_type_name(type)) + (type_note.empty() ? "" : ", \"type_note\": " + json_str(type_note)) +
           ", \"row_values\": 4096, \"live_threads\": " + std::to_string(live_threads) + ", \"all_threads\": " +
           std::to_string(all_threads) + ", \"devices\": [" + list + "]}\n";
}

// ------------------------------------------------------------------ devices

static std::string cmd_devices(const args_t & a) {
    load_backends(a);
    return "{\"ok\": true, \"command\": \"devices\", \"probe\": " + probe_json() + ", \"devices\": " + devices_json() + "}\n";
}

// ------------------------------------------------------------------ chat

//   icecore-probe chat -m MODEL --file REQUEST.json
// REQUEST: {"messages": [{"role": "user", "content": "..."}, ...]}. Loads the vocabulary only (no weights), then
// renders the messages twice, thinking on and thinking off, with the same steps as a Live request (cmd_live: the
// model's template through llama_chat_apply_template, then the empty think block when thinking is off), and cuts each
// render into tokens as Live does (add special tokens, parse special tokens). It also names every built-in llama.cpp
// template that gives the same text, so a page can say which one llama.cpp matched to the file's own template.

static std::string chat_render(const char * tmpl, const std::vector<llama_chat_message> & cm, size_t total) {
    std::vector<char> buf(total * 2 + 4096);
    int n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), true, buf.data(), (int32_t) buf.size());
    if (n > (int) buf.size()) {
        buf.resize(n + 1);
        n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), true, buf.data(), (int32_t) buf.size());
    }
    if (n < 0) return std::string("\x01");   // llama.cpp does not know this template
    return std::string(buf.data(), n);
}

static std::string attr_name(const llama_vocab * vocab, llama_token id) {
    const auto at = llama_vocab_get_attr(vocab, id);
    if (at & LLAMA_TOKEN_ATTR_CONTROL) return "control";
    if (at & LLAMA_TOKEN_ATTR_USER_DEFINED) return "user_defined";
    if (at & LLAMA_TOKEN_ATTR_BYTE) return "byte";
    if (at & LLAMA_TOKEN_ATTR_UNKNOWN) return "unknown";
    return "normal";
}

static std::string cmd_chat(const args_t & a) {
    if (a.file.empty()) throw probe_error("chat needs --file REQUEST.json");
    const std::string src = read_file(a.file);
    jreader jr(src);
    const jval req = jr.value();
    const jval * msgs = req.get("messages");
    if (!msgs || msgs->k != jval::ARR || msgs->a.empty()) throw probe_error("chat needs \"messages\": a list of {role, content}");
    load_backends(a);
    llama_model * model = load_model(a, true, 0);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const char * tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl) {
        llama_model_free(model);
        throw probe_error("the model file has no chat template (tokenizer.chat_template)");
    }
    std::vector<std::string> roles, contents;
    for (auto & m : msgs->a) {
        const jval * r = m.get("role");
        const jval * c = m.get("content");
        if (!r || !c) { llama_model_free(model); throw probe_error("each message needs role and content"); }
        roles.push_back(r->s);
        contents.push_back(c->s);
    }
    std::vector<llama_chat_message> cm;
    size_t total = 0;
    for (size_t k = 0; k < roles.size(); ++k) { cm.push_back({ roles[k].c_str(), contents[k].c_str() }); total += contents[k].size(); }
    const std::string base = chat_render(tmpl, cm, total);
    if (base == "\x01") {
        llama_model_free(model);
        throw probe_error("llama.cpp's built-in chat templates do not know this model's template");
    }
    // which built-in templates give the same text (llama_chat_apply_template takes a name as well as a template)
    std::vector<const char *> names(256);
    const int32_t nn = llama_chat_builtin_templates(names.data(), names.size());
    std::string same;
    for (int32_t k = 0; k < nn && k < (int32_t) names.size(); ++k) {
        if (chat_render(names[k], cm, total) == base) same += std::string(same.empty() ? "" : ", ") + json_str(names[k]);
    }
    // thinking off: the same rule as Live (cmd_live), the empty think block when <think> is one special token
    const auto tt = tokenize(vocab, "<think>", false, true);
    const bool think_tok = tt.size() == 1 && (llama_vocab_get_attr(vocab, tt[0]) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED));
    std::string renders;
    for (int think = 1; think >= 0; --think) {
        std::string text = base, how = "llama_chat_apply_template";
        if (!think && think_tok) {
            text += "<think>\n\n</think>\n\n";
            how += " + empty <think></think> (thinking off)";
        }
        const auto toks = tokenize(vocab, text, true, true);
        std::string tl;
        for (size_t i = 0; i < toks.size(); ++i) {
            std::string tj = token_json(vocab, toks[i]);
            tj.pop_back();
            tl += (i ? ", " : "") + tj + ", \"attr\": " + json_str(attr_name(vocab, toks[i])) + "}";
        }
        renders += std::string(renders.empty() ? "" : ",\n  ") + "{\"think\": " + (think ? "true" : "false") +
                   ", \"text\": " + json_str(text) + ", \"how\": " + json_str(how) + ", \"n_tokens\": " +
                   std::to_string(toks.size()) + ", \"tokens\": [" + tl + "]}";
    }
    std::string o = "{\"ok\": true, \"command\": \"chat\", \"probe\": " + probe_json() + ",\n \"model\": " +
                    json_str(a.model) + ", \"arch\": " + json_str(meta(model, "general.architecture")) +
                    ", \"n_vocab\": " + std::to_string(llama_vocab_n_tokens(vocab)) +
                    ", \"add_bos\": " + (llama_vocab_get_add_bos(vocab) ? "true" : "false") +
                    ", \"think_token\": " + (think_tok ? "true" : "false") +
                    ",\n \"template_chars\": " + std::to_string(strlen(tmpl)) + ", \"builtin_same\": [" + same + "]" +
                    ",\n \"same_as\": \"a Live request with messages (cmd_live): llama_chat_apply_template, the empty think "
                    "block for thinking off, tokenize with add_special and parse_special\",\n \"renders\": [\n  " +
                    renders + "]}\n";
    llama_model_free(model);
    return o;
}

// ------------------------------------------------------------------ main

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    args_t a;
    std::string out_path;
    try {
        const auto av = utf8_argv(argc, argv);
        if (av.size() >= 2 && (av[1] == "--help" || av[1] == "-h" || av[1] == "help")) {
            write_out("", "{\"ok\": true, \"command\": \"help\", \"probe\": " + probe_json() +
                          ", \"commands\": [\"tokenize\", \"chat\", \"trace\", \"live\", \"weights\", \"check\", \"devices\", \"eval\", \"lora\", \"roads\", \"version\"]}\n");
            return 0;
        }
        if (av.size() >= 2 && av[1] == "version") {
            write_out("", "{\"ok\": true, \"command\": \"version\", \"probe\": " + probe_json() + "}\n");
            return 0;
        }
        a = parse_args(av);
        out_path = a.out;
        g_verbose = a.verbose;
        g_args = a;
        std::string o;
        if (a.cmd == "tokenize") o = cmd_tokenize(a);
        else if (a.cmd == "trace") o = cmd_trace(a);
        else if (a.cmd == "live") o = cmd_live(a);
        else if (a.cmd == "weights") o = cmd_weights(a);
        else if (a.cmd == "check") o = cmd_check(a);
        else if (a.cmd == "devices") o = cmd_devices(a);
        else if (a.cmd == "chat") o = cmd_chat(a);
        else if (a.cmd == "eval") o = cmd_eval(a);
        else if (a.cmd == "lora") o = cmd_lora(a);
        else if (a.cmd == "roads") o = cmd_roads(a);
        else throw probe_error("unknown command '" + a.cmd + "'; use tokenize, chat, trace, live, eval, lora, weights, check, devices or roads");
        if (a.cmd == "check") claim_answer();
        write_out(out_path, o);
        if (a.cmd == "check") stop_now(0);
        return 0;
    } catch (const std::exception & e) {
        if (a.cmd == "check") answer_and_stop({ "other", e.what(), g_last_error_log });
        const std::string o = "{\"ok\": false, \"command\": " + json_str(a.cmd) + ", \"error\": " +
                              json_str(e.what()) + "}\n";
        try { write_out(out_path, o); } catch (...) { fwrite(o.data(), 1, o.size(), stdout); }
        return 1;
    }
}

// ---- floor 6, look inside: the memory llama.cpp holds for the conversation, read from its own saved bytes ----
// llama_state_seq_get_data hands out the same bytes llama-server writes when it saves a slot. Their layout is
// llama.cpp b13019's (src/llama-kv-cache.cpp state_write, src/llama-memory-recurrent.cpp state_write, and the hybrid
// memories, which write the attention part, then the recurrent part, then the indexer's part). This reader follows
// that layout and accounts for every byte; if anything does not add up it refuses rather than guess.
// the notepad check: while it runs, trace_cb hands every node to kv_capture_cb, which keeps each attention layer's
// last Kcur-<il> and Vcur-<il> (the ones llama.cpp stores; a later node of the same name replaces an earlier one)
struct kv_capture_t {
    bool on = false;
    std::map<int, std::vector<float>> k, v;
};
static kv_capture_t g_kvcap;
static bool kv_capture_on() { return g_kvcap.on; }
static bool kv_capture_cb(struct ggml_tensor * t, bool ask) {
    const int ik = name_layer(t->name, "Kcur-"), iv = name_layer(t->name, "Vcur-");
    if (ask) return ik >= 0 || iv >= 0;
    if (ik < 0 && iv < 0) return true;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) return true;
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> v;
    v.reserve((size_t) ggml_nelements(t));
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0)
                    v.push_back(read_f(raw.data() + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], t->type));
    (ik >= 0 ? g_kvcap.k[ik] : g_kvcap.v[iv]) = std::move(v);
    return true;
}

struct kv_part {
    std::string group;            // "notes" (attention keys and values), "index" (the indexer's keys), "summary" (running memory)
    std::string what;             // "key", "value", "conv", "ple_conv", "state"
    int section = 0, slot = 0;    // which part of the saved bytes, and the k-th layer in it
    int il = -1;                  // the model layer, when the file makes it certain
    ggml_type type = GGML_TYPE_COUNT;
    uint64_t rows = 0, cols = 0;  // rows: cells (one per word kept for notes; one for a running memory); cols: numbers per row
    uint64_t row_bytes = 0;
    bool transposed = false;      // stored column by column (llama.cpp's v_trans)
    std::vector<std::pair<size_t, size_t>> src;   // (offset, bytes) in the saved bytes, in reading order
    uint64_t out_off = 0;         // where its rows start in the file written for the helper (row after row)
    float mn = 0, mx = 0;
    double mean_abs = 0;
    uint64_t n_bad = 0;           // numbers that are not finite
};
struct kv_section {
    std::string kind;             // "kv", "kv_k_only", "recurrent"
    uint32_t cells = 0, n_layer = 0, n_rot_k = 0, n_rot_v = 0;
    bool v_trans = false;
    std::vector<int32_t> pos;
    size_t begin = 0, end = 0;
};
struct kv_layers_t {             // the model's layers by what they keep, from the file's own tables
    std::vector<int> attn, index, recur, ple;
    bool has_ext = false;         // cells carry 2D positions / token ids (M-RoPE or PLE), see llama_kv_cache::has_cell_ext
};

struct kv_reader {
    const uint8_t * b; size_t n; size_t p = 0;
    template <class T> T get(const char * what) {
        if (p + sizeof(T) > n) throw probe_error(fmt("the saved memory ends early, at byte %zu of %zu, reading %s", p, n, what));
        T v; memcpy(&v, b + p, sizeof(T)); p += sizeof(T); return v;
    }
    size_t take(size_t k, const char * what) {
        if (k > n - p) throw probe_error(fmt("the saved memory ends early, at byte %zu of %zu, reading %s", p, n, what));
        const size_t at = p; p += k; return at;
    }
};

static bool kv_value_type(ggml_type t) { return t == GGML_TYPE_F16 || t == GGML_TYPE_F32 || t == GGML_TYPE_BF16; }

static void kv_type_check(int32_t ti, uint64_t row_bytes, const char * what, ggml_type & t, uint64_t & cols) {
    if (ti < 0 || ti >= GGML_TYPE_COUNT) throw probe_error(fmt("%s: type number %d is not a ggml type", what, ti));
    t = (ggml_type) ti;
    if (!kv_value_type(t))
        throw probe_error(fmt("%s is stored as %s; this view reads F16, BF16 and F32 only", what, ggml_type_name(t)));
    const size_t ts = ggml_type_size(t);
    if (row_bytes == 0 || row_bytes % ts) throw probe_error(fmt("%s: a row of %llu bytes is not whole %s numbers", what,
                                                                (unsigned long long) row_bytes, ggml_type_name(t)));
    cols = row_bytes / ts;
}

// one llama_kv_cache::state_write (sequence 0): cells, then each layer's keys, then values unless k_only
static void kv_read_cache(kv_reader & r, bool k_only, bool has_ext, int sec_no, kv_section & S, std::vector<kv_part> & parts) {
    S.begin = r.p;
    const uint32_t n_stream = r.get<uint32_t>("the number of streams");
    if (n_stream == 0 || n_stream > 64) throw probe_error(fmt("section %d: %u streams is not a plausible count", sec_no, n_stream));
    bool seen = false;
    for (uint32_t s = 0; s < n_stream; ++s) {
        const uint32_t cc = r.get<uint32_t>("a cell count");
        if (cc == 0) continue;
        if (seen) throw probe_error(fmt("section %d: one conversation spread over two streams; not read", sec_no));
        seen = true;
        S.cells = cc;
        for (uint32_t i = 0; i < cc; ++i) {
            const int32_t pos = r.get<int32_t>("a cell's position");
            const uint32_t nsq = r.get<uint32_t>("a cell's sequence count");
            if (has_ext) r.take(3 * sizeof(int32_t), "a cell's extra position");   // llama_kv_cell_ext {x, y, tok}
            if (nsq != 1) throw probe_error(fmt("section %d: a cell belongs to %u sequences, expected 1", sec_no, nsq));
            const int32_t sid = r.get<int32_t>("a cell's sequence");
            if (sid != 0) throw probe_error(fmt("section %d: a cell of sequence %d, expected 0", sec_no, sid));
            if (!S.pos.empty() && pos <= S.pos.back())
                throw probe_error(fmt("section %d: positions do not grow (%d after %d)", sec_no, pos, S.pos.back()));
            S.pos.push_back(pos);
        }
        S.v_trans = r.get<uint32_t>("v_trans") != 0;
        S.n_layer = r.get<uint32_t>("the layer count");
        S.n_rot_k = r.get<uint32_t>("n_rot_k");
        S.n_rot_v = r.get<uint32_t>("n_rot_v");
        if (S.n_layer == 0 || S.n_layer > 4096) throw probe_error(fmt("section %d: %u layers is not plausible", sec_no, S.n_layer));
        for (uint32_t l = 0; l < S.n_layer; ++l) {
            kv_part P; P.group = k_only ? "index" : "notes"; P.what = "key"; P.section = sec_no; P.slot = (int) l; P.rows = cc;
            const int32_t ti = r.get<int32_t>("a key type");
            P.row_bytes = r.get<uint64_t>("a key row size");
            kv_type_check(ti, P.row_bytes, "a key", P.type, P.cols);
            P.src.push_back({ r.take(P.row_bytes * cc, "keys"), P.row_bytes * cc });
            parts.push_back(P);
        }
        if (!k_only) {
            for (uint32_t l = 0; l < S.n_layer; ++l) {
                kv_part P; P.group = "notes"; P.what = "value"; P.section = sec_no; P.slot = (int) l; P.rows = cc;
                const int32_t ti = r.get<int32_t>("a value type");
                if (!S.v_trans) {
                    P.row_bytes = r.get<uint64_t>("a value row size");
                    kv_type_check(ti, P.row_bytes, "a value", P.type, P.cols);
                    P.src.push_back({ r.take(P.row_bytes * cc, "values"), P.row_bytes * cc });
                } else {
                    const uint32_t el = r.get<uint32_t>("a value element size");
                    const uint32_t nv = r.get<uint32_t>("a value width");
                    kv_type_check(ti, (uint64_t) el * nv, "a value", P.type, P.cols);
                    if (el != ggml_type_size(P.type) || P.cols != nv) throw probe_error("a value's element size does not match its type");
                    P.row_bytes = (uint64_t) el * nv;
                    P.transposed = true;
                    for (uint32_t j = 0; j < nv; ++j) P.src.push_back({ r.take((size_t) el * cc, "values"), (size_t) el * cc });
                }
                parts.push_back(P);
            }
        }
    }
    if (!seen) S.cells = 0;
    S.end = r.p;
}

// llama_memory_recurrent::state_write (sequence 0): one cell, then each recurrent layer's conv rows (and PLE rows),
// then each layer's state. n_layer counts all the model's layers; the recurrent ones come from the file's tables.
static void kv_read_recurrent(kv_reader & r, const kv_layers_t & K, bool rs_replay, int sec_no, kv_section & S,
                              std::vector<kv_part> & parts) {
    S.begin = r.p;
    S.kind = "recurrent";
    const uint32_t cc = r.get<uint32_t>("the running memory's cell count");
    if (cc > 1) throw probe_error(fmt("section %d: %u running-memory cells for one conversation, expected 1", sec_no, cc));
    S.cells = cc;
    for (uint32_t i = 0; i < cc; ++i) {
        S.pos.push_back(r.get<int32_t>("the running memory's position"));
        const uint32_t nsq = r.get<uint32_t>("the running memory's sequence count");
        for (uint32_t k = 0; k < nsq; ++k) r.get<int32_t>("a sequence id");
        if (rs_replay) r.get<uint32_t>("rs_pend");
    }
    const uint32_t s_trans = r.get<uint32_t>("s_trans");
    S.n_layer = r.get<uint32_t>("the layer count");
    if (s_trans) throw probe_error("the running memory is stored transposed; this build of the view does not read that");
    for (size_t l = 0; l < K.recur.size(); ++l) {
        const int il = K.recur[l];
        kv_part P; P.group = "summary"; P.what = "conv"; P.section = sec_no; P.slot = (int) l; P.il = il; P.rows = cc;
        const int32_t ti = r.get<int32_t>("a conv-state type");
        P.row_bytes = r.get<uint64_t>("a conv-state row size");
        kv_type_check(ti, P.row_bytes, "a conv state", P.type, P.cols);
        P.src.push_back({ r.take(P.row_bytes * cc, "conv states"), P.row_bytes * cc });
        parts.push_back(P);
        if (std::find(K.ple.begin(), K.ple.end(), il) != K.ple.end()) {
            kv_part Q = P; Q.what = "ple_conv"; Q.src.clear();
            Q.row_bytes = r.get<uint64_t>("a PLE row size");
            if (Q.row_bytes % ggml_type_size(Q.type)) throw probe_error("a PLE row is not whole numbers");
            Q.cols = Q.row_bytes / ggml_type_size(Q.type);
            Q.src.push_back({ r.take(Q.row_bytes * cc, "PLE rows"), Q.row_bytes * cc });
            parts.push_back(Q);
        }
    }
    for (size_t l = 0; l < K.recur.size(); ++l) {
        kv_part P; P.group = "summary"; P.what = "state"; P.section = sec_no; P.slot = (int) l; P.il = K.recur[l]; P.rows = cc;
        const int32_t ti = r.get<int32_t>("a state type");
        P.row_bytes = r.get<uint64_t>("a state row size");
        kv_type_check(ti, P.row_bytes, "a running state", P.type, P.cols);
        P.src.push_back({ r.take(P.row_bytes * cc, "states"), P.row_bytes * cc });
        parts.push_back(P);
    }
    S.end = r.p;
}

// which layers keep what, from the file's own tables (the same names llama.cpp loads)
static kv_layers_t kv_layers(const std::string & path, const std::string & arch, int n_layer, llama_model * model) {
    kv_layers_t K;
    gguf_init_params gp = { /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) throw probe_error("could not read the model file's tables");
    std::vector<std::set<std::string>> per(n_layer);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const std::string nm = gguf_get_tensor_name(g, i);
        if (nm.rfind("blk.", 0) != 0) continue;
        const size_t dot = nm.find('.', 4);
        if (dot == std::string::npos) continue;
        const int il = atoi(nm.substr(4, dot - 4).c_str());
        if (il >= 0 && il < n_layer) per[il].insert(nm.substr(dot + 1));
    }
    auto has = [&](int il, const char * pre) {
        for (auto & s : per[il]) if (s.rfind(pre, 0) == 0) return true;
        return false;
    };
    auto u32_key = [&](const std::string & k) -> int64_t {
        const int64_t id = gguf_find_key(g, k.c_str());
        if (id < 0) return 0;
        const gguf_type t = gguf_get_kv_type(g, id);
        if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(g, id);
        if (t == GGUF_TYPE_INT32) return gguf_get_val_i32(g, id);
        return 0;
    };
    for (int il = 0; il < n_layer; ++il) {
        const bool rec = has(il, "ssm_") || has(il, "time_mix_") || has(il, "shortconv");
        const bool att = !rec && (has(il, "attn_k.") || has(il, "attn_qkv.") || has(il, "attn_k_b.") || has(il, "attn_kv_a_mqa."));
        if (rec) K.recur.push_back(il);
        if (att) K.attn.push_back(il);
        if (has(il, "indexer.k_proj")) K.index.push_back(il);
    }
    const bool ple = u32_key(arch + ".ple.heads_per_ngram") > 0;
    if (ple && u32_key(arch + ".ple.conv_kernel") > 0) {
        const int64_t id = gguf_find_key(g, (arch + ".ple.layers").c_str());
        if (id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_ARRAY) {
            const gguf_type at = gguf_get_arr_type(g, id);
            const size_t n = gguf_get_arr_n(g, id);
            const void * d = gguf_get_arr_data(g, id);
            for (size_t k = 0; k < n; ++k) {
                const int il = at == GGUF_TYPE_UINT32 ? (int) ((const uint32_t *) d)[k] : at == GGUF_TYPE_INT32 ? ((const int32_t *) d)[k] : -1;
                if (std::find(K.recur.begin(), K.recur.end(), il) != K.recur.end()) K.ple.push_back(il);
            }
        }
    }
    gguf_free(g);
    const llama_rope_type rt = llama_model_rope_type(model);
    K.has_ext = rt == LLAMA_ROPE_TYPE_MROPE || rt == LLAMA_ROPE_TYPE_IMROPE || ple;
    return K;
}

// read all of sequence 0's saved memory; the layout follows the kind of memory the model has
static void kv_parse(const std::vector<uint8_t> & B, const kv_layers_t & K, bool hybrid, bool recurrent, bool iswa,
                     bool rs_replay, std::vector<kv_section> & secs, std::vector<kv_part> & parts, std::string & layout) {
    kv_reader r{ B.data(), B.size() };
    secs.clear(); parts.clear();
    // llama_context::state_seq_get_data's own header: its magic number, then the sequence id
    const uint32_t magic = r.get<uint32_t>("the header's magic number");
    if (magic != 0xaf143cd8u) throw probe_error(fmt("the saved bytes start with 0x%08x, not llama.cpp's 0xaf143cd8", magic));
    const int32_t seq = r.get<int32_t>("the header's sequence id");
    if (seq != 0) throw probe_error(fmt("the saved bytes are for sequence %d, not 0", seq));
    auto cache = [&](bool k_only, const char * kind) {
        kv_section S; S.kind = kind;
        kv_read_cache(r, k_only, K.has_ext, (int) secs.size(), S, parts);
        secs.push_back(S);
    };
    if (recurrent) {
        kv_section S; kv_read_recurrent(r, K, rs_replay, 0, S, parts); secs.push_back(S); layout = "recurrent";
    } else if (hybrid) {
        cache(false, "kv");
        kv_section S; kv_read_recurrent(r, K, rs_replay, (int) secs.size(), S, parts); secs.push_back(S);
        layout = "hybrid: attention notes, then running memory";
        if (r.p < r.n) { cache(true, "kv_k_only"); layout += ", then the indexer's keys"; }
    } else if (iswa) {
        cache(false, "kv"); cache(false, "kv");
        layout = "two notepads: layers that keep every word, then window layers";
    } else {
        cache(false, "kv");
        layout = "one notepad";
    }
    if (r.p != r.n) throw probe_error(fmt("%zu of the %zu saved bytes are left over after reading the layout (%s)",
                                          r.n - r.p, r.n, layout.c_str()));
    // layers: the notes follow the file's attention layers in order and the index cards its indexer layers, when the
    // counts agree. With two notepads (window models) the file alone doesn't say which layer is which: left to the page.
    for (size_t si = 0; si < secs.size(); ++si) {
        const auto & S = secs[si];
        if (S.kind == "recurrent" || (S.kind == "kv" && iswa)) continue;
        const std::vector<int> & L = S.kind == "kv_k_only" ? K.index : K.attn;
        if (S.n_layer != L.size()) continue;
        for (auto & P : parts) if (P.section == (int) si && P.slot < (int) L.size()) P.il = L[P.slot];
    }
}

// copy each part, row after row, into one buffer (a transposed value is put back row by row; no number is changed),
// and work out its smallest, largest and mean size
static std::vector<uint8_t> kv_rows(const std::vector<uint8_t> & B, std::vector<kv_part> & parts) {
    std::vector<uint8_t> out;
    for (auto & P : parts) {
        P.out_off = out.size();
        const size_t ts = ggml_type_size(P.type);
        const size_t start = out.size();
        out.resize(start + P.rows * P.row_bytes);
        uint8_t * o = out.data() + start;
        if (!P.transposed) {
            size_t at = 0;
            for (auto & s : P.src) { memcpy(o + at, B.data() + s.first, s.second); at += s.second; }
        } else {
            for (uint64_t j = 0; j < P.cols; ++j)
                for (uint64_t i = 0; i < P.rows; ++i)
                    memcpy(o + (i * P.cols + j) * ts, B.data() + P.src[j].first + i * ts, ts);
        }
        const uint64_t n = P.rows * P.cols;
        double sa = 0; bool first = true;
        for (uint64_t k = 0; k < n; ++k) {
            const float v = read_f(o + k * ts, P.type);
            if (!std::isfinite(v)) { P.n_bad++; continue; }
            if (first) { P.mn = P.mx = v; first = false; }
            P.mn = std::min(P.mn, v); P.mx = std::max(P.mx, v);
            sa += std::fabs(v);
        }
        P.mean_abs = n > P.n_bad ? sa / (double) (n - P.n_bad) : 0;
    }
    return out;
}

static std::string kv_parts_json(const std::vector<kv_part> & parts) {
    std::string o = "[";
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto & P = parts[i];
        o += std::string(i ? ", " : "") + "{\"group\": \"" + P.group + "\", \"what\": \"" + P.what + "\", \"section\": " +
             std::to_string(P.section) + ", \"slot\": " + std::to_string(P.slot) + ", \"il\": " +
             (P.il >= 0 ? std::to_string(P.il) : std::string("null")) + ", \"type\": \"" + ggml_type_name(P.type) +
             "\", \"rows\": " + std::to_string(P.rows) + ", \"cols\": " + std::to_string(P.cols) + ", \"row_bytes\": " +
             std::to_string(P.row_bytes) + ", \"transposed\": " + (P.transposed ? "true" : "false") + ", \"offset\": " +
             std::to_string(P.out_off) + ", \"min\": " + jnum(P.mn, 9) + ", \"max\": " + jnum(P.mx, 9) +
             ", \"mean_abs\": " + jnum(P.mean_abs, 9) + ", \"not_finite\": " + std::to_string(P.n_bad) + "}";
    }
    return o + "]";
}

static std::string kv_secs_json(const std::vector<kv_section> & secs) {
    std::string o = "[";
    for (size_t i = 0; i < secs.size(); ++i) {
        const auto & S = secs[i];
        std::string ps = "[";
        for (size_t k = 0; k < S.pos.size(); ++k) ps += (k ? "," : "") + std::to_string(S.pos[k]);
        o += std::string(i ? ", " : "") + "{\"kind\": \"" + S.kind + "\", \"cells\": " + std::to_string(S.cells) +
             ", \"n_layer\": " + std::to_string(S.n_layer) + ", \"v_trans\": " + (S.v_trans ? "true" : "false") +
             ", \"bytes\": " + std::to_string(S.end - S.begin) + ", \"pos\": " + ps + "]}";
    }
    return o + "]";
}

// The kv request: {"kv": {"file": "<path to write the rows to>", "check": true}}. Answers {"event": "kv", ...} with the
// layout, then {"event": "done", "reason": "kv"}. With check, it also proves the bytes are the live memory (see below)
// and leaves the memory exactly as it found it.
static void kv_request(llama_model * model, llama_context * ctx, llama_batch & batch, const jval & d,
                       const args_t & a, const std::string & arch, int n_ctx, bool plain) {
    const auto t0 = std::chrono::steady_clock::now();
    const jval * jf = d.get("file");
    if (!jf || jf->s.empty()) throw probe_error("kv needs \"file\": where to write the rows");
    const jval * jc = d.get("check");
    const bool check = jc && jc->b;
    llama_memory_t mem = llama_get_memory(ctx);
    const llama_pos pmin = llama_memory_seq_pos_min(mem, 0), pmax = llama_memory_seq_pos_max(mem, 0);
    if (pmax < 0) throw probe_error("the memory is empty: ask Live something first");

    const size_t n = llama_state_seq_get_size(ctx, 0);
    std::vector<uint8_t> B0(n);
    const size_t got = llama_state_seq_get_data(ctx, B0.data(), n, 0);
    if (got != n) throw probe_error(fmt("llama.cpp handed out %zu of the %zu bytes it announced", got, n));

    const bool recurrent = llama_model_is_recurrent(model), hybrid = llama_model_is_hybrid(model);
    const bool iswa = !recurrent && !hybrid && llama_model_n_swa(model) > 0;
    const bool rs_replay = llama_n_rs_seq(ctx) > 0;   // the probe never asks for rollback snapshots
    const kv_layers_t K = kv_layers(a.model, arch, llama_model_n_layer(model), model);
    std::vector<kv_section> secs;
    std::vector<kv_part> parts;
    std::string layout;
    kv_parse(B0, K, hybrid, recurrent, iswa, rs_replay, secs, parts, layout);
    for (auto & S : secs)
        if (!S.pos.empty() && S.pos.back() != pmax)
            throw probe_error(fmt("a section's last position is %d, llama.cpp says the memory ends at %d", S.pos.back(), pmax));
    const auto rows = kv_rows(B0, parts);   // written to the file only once the read and its check have passed (below)
    const double read_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // The check, three ways, then the memory is put back byte for byte:
    //  1. same notes a second way: one more word is read while the callback catches each attention layer's last Kcur
    //     and Vcur (after RoPE); rounded to the stored type, they must equal the new stored row exactly, and every
    //     older row must be unchanged;
    //  2. the bytes are the memory: wipe it, load the bytes back, read that word again: the scores must be identical;
    //  3. planted: zero one layer's keys (and one running state) before loading back: the scores must change.
    std::string cj = "null";
    if (check) {
        if (pmax + 1 >= n_ctx) throw probe_error("the context is full; the check needs room for one more word");
        const llama_token t = llama_vocab_bos(llama_model_get_vocab(model)) != LLAMA_TOKEN_NULL
                            ? llama_vocab_bos(llama_model_get_vocab(model)) : (llama_token) 0;
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        auto decode1 = [&](bool capture) -> std::vector<float> {
            g_kvcap.k.clear(); g_kvcap.v.clear();
            g_kvcap.on = capture && !plain;
            batch.n_tokens = 1;
            batch.token[0] = t; batch.pos[0] = pmax + 1; batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1;
            const int rc = llama_decode(ctx, batch);
            llama_synchronize(ctx);
            g_kvcap.on = false;
            if (rc != 0) throw probe_error(fmt("llama_decode failed during the check (%d)", rc));
            const float * lg = llama_get_logits_ith(ctx, -1);
            return std::vector<float>(lg, lg + n_vocab);
        };
        auto load = [&](const std::vector<uint8_t> & B) {
            llama_memory_clear(mem, true);
            if (llama_state_seq_set_data(ctx, B.data(), B.size(), 0) != B.size())
                throw probe_error("llama.cpp did not take the saved bytes back");
        };
        // from the first extra word on, the memory is changed: if anything below throws, put it back as it was
        struct put_back_t {
            std::function<void()> f; bool armed = true;
            ~put_back_t() { if (armed) { g_kvcap.on = false; try { f(); } catch (...) {} } }
        } put_back{ [&] { load(B0); } };
        auto same = [](const std::vector<float> & x, const std::vector<float> & y) {
            return x.size() == y.size() && memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
        };
        auto maxdiff = [](const std::vector<float> & x, const std::vector<float> & y) {
            double m = 0; for (size_t i = 0; i < x.size() && i < y.size(); ++i) m = std::max(m, (double) std::fabs(x[i] - y[i])); return m;
        };
        // 1.
        const auto La = decode1(true);
        const auto kk = g_kvcap.k, vv = g_kvcap.v;
        const size_t n1 = llama_state_seq_get_size(ctx, 0);
        std::vector<uint8_t> B1(n1);
        if (llama_state_seq_get_data(ctx, B1.data(), n1, 0) != n1) throw probe_error("could not read the memory after the extra word");
        std::vector<kv_section> secs1;
        std::vector<kv_part> parts1;
        std::string lay1;
        kv_parse(B1, K, hybrid, recurrent, iswa, rs_replay, secs1, parts1, lay1);
        const auto rows1 = kv_rows(B1, parts1);
        int layers_checked = 0, layers_equal = 0, old_rows_same = 1, matched_by_value = 0, unmatched = 0;
        uint64_t numbers_checked = 0;
        std::string first_diff;
        // the row of the new word in a part, or -1
        auto new_row = [&](const kv_part & P) -> long {
            const auto & S = secs1[P.section];
            const auto it = std::find(S.pos.begin(), S.pos.end(), pmax + 1);
            return it == S.pos.end() ? -1 : (long) (it - S.pos.begin());
        };
        // does the stored row hold exactly the caught numbers, rounded the way the cache stores them?
        auto row_equals = [&](const kv_part & P, size_t row, const std::vector<float> & c) -> bool {
            if (c.size() != P.cols) return false;
            const size_t ts = ggml_type_size(P.type);
            const uint8_t * stored = rows1.data() + P.out_off + row * P.row_bytes;
            for (uint64_t j = 0; j < P.cols; ++j) {
                uint8_t want[4];
                const float v = c[j];
                if (P.type == GGML_TYPE_F16) { ggml_fp16_t h = ggml_fp32_to_fp16(v); memcpy(want, &h, 2); }
                else if (P.type == GGML_TYPE_BF16) { ggml_bf16_t h = ggml_fp32_to_bf16(v); memcpy(want, &h, 2); }
                else memcpy(want, &v, 4);
                if (memcmp(want, stored + j * ts, ts)) return false;
            }
            return true;
        };
        // two notepads (a full one and a window one): the saved bytes don't say which layer each slot is.
        // Match each key slot to the one caught layer it equals exactly; accept only a clean one-to-one fit.
        {
            std::map<int, int> used;   // caught layer -> how many slots matched it
            std::vector<std::pair<size_t, int>> fit;   // part index -> layer
            for (size_t i = 0; i < parts1.size(); ++i) {
                const auto & P1 = parts1[i];
                if (P1.group != "notes" || P1.what != "key" || P1.il >= 0) continue;
                const long row = new_row(P1);
                if (row < 0) continue;
                int hit = -1, hits = 0;
                for (const auto & c : kk) if (row_equals(P1, (size_t) row, c.second)) { hit = c.first; hits++; }
                if (hits == 1) { fit.push_back({ i, hit }); used[hit]++; } else unmatched++;
            }
            for (const auto & f : fit) {
                if (used[f.second] != 1) { unmatched++; continue; }   // two slots claim one layer: not a clean fit
                const auto & P1 = parts1[f.first];
                for (size_t j = 0; j < parts1.size(); ++j)
                    if (parts1[j].group == "notes" && parts1[j].section == P1.section && parts1[j].slot == P1.slot) {
                        parts1[j].il = f.second;
                        if (j < parts.size() && parts[j].section == P1.section && parts[j].slot == P1.slot) parts[j].il = f.second;
                    }
                matched_by_value++;
            }
        }
        for (size_t i = 0; i < parts1.size() && i < parts.size(); ++i) {
            const auto & P1 = parts1[i];
            const auto & P0 = parts[i];
            if (P1.group != "notes") continue;
            const auto & S1 = secs1[P1.section];
            // the row of the new word, and the rows the old memory had (cells keep their order)
            const auto it = std::find(S1.pos.begin(), S1.pos.end(), pmax + 1);
            if (it == S1.pos.end()) continue;
            const size_t row = (size_t) (it - S1.pos.begin());
            const size_t ts = ggml_type_size(P1.type);
            // old rows: every position the old memory had and the new one still has must hold the same bytes
            const auto & S0 = secs[P0.section];
            for (size_t r0 = 0; r0 < S0.pos.size(); ++r0) {
                const auto f = std::find(S1.pos.begin(), S1.pos.end(), S0.pos[r0]);
                if (f == S1.pos.end()) continue;   // a window layer let it go
                const size_t r1 = (size_t) (f - S1.pos.begin());
                if (memcmp(rows.data() + P0.out_off + r0 * P0.row_bytes, rows1.data() + P1.out_off + r1 * P1.row_bytes, P1.row_bytes))
                    old_rows_same = 0;
            }
            if (P1.il < 0) continue;
            const auto & cap = (P1.what == "key" ? kk : vv);
            const auto c = cap.find(P1.il);
            if (c == cap.end()) continue;
            layers_checked++;
            if (c->second.size() != P1.cols) {
                if (first_diff.empty()) first_diff = fmt("layer %d %s: caught %zu numbers, stored %llu", P1.il, P1.what.c_str(),
                                                         c->second.size(), (unsigned long long) P1.cols);
                continue;
            }
            bool eq = true;
            const uint8_t * stored = rows1.data() + P1.out_off + row * P1.row_bytes;
            for (uint64_t j = 0; j < P1.cols; ++j) {
                uint8_t want[4];
                const float v = c->second[j];
                if (P1.type == GGML_TYPE_F16) { ggml_fp16_t h = ggml_fp32_to_fp16(v); memcpy(want, &h, 2); }
                else if (P1.type == GGML_TYPE_BF16) { ggml_bf16_t h = ggml_fp32_to_bf16(v); memcpy(want, &h, 2); }
                else memcpy(want, &v, 4);
                numbers_checked++;
                if (memcmp(want, stored + j * ts, ts)) {
                    if (eq && first_diff.empty()) first_diff = fmt("layer %d %s, number %llu: caught %.9g, stored %.9g", P1.il,
                        P1.what.c_str(), (unsigned long long) j, v, read_f(stored + j * ts, P1.type));
                    eq = false;
                }
            }
            if (eq) layers_equal++;
        }
        // 2.
        load(B0);
        const auto Lb = decode1(false);
        // 3.
        auto zeroed = [&](const char * group, const char * what) -> int {
            for (auto & P : parts) if (P.group == group && P.what == what) {
                std::vector<uint8_t> Z = B0;
                for (auto & s : P.src) memset(Z.data() + s.first, 0, s.second);
                load(Z);
                return P.il;
            }
            return -2;
        };
        std::string planted = "[";
        for (auto gw : { std::make_pair("notes", "key"), std::make_pair("summary", "state") }) {
            const int il = zeroed(gw.first, gw.second);
            if (il == -2) continue;
            const auto Lc = decode1(false);
            planted += std::string(planted.size() > 1 ? ", " : "") + "{\"zeroed\": \"" + gw.first + " " + gw.second +
                       "\", \"il\": " + std::to_string(il) + ", \"scores_changed\": " + (same(La, Lc) ? "false" : "true") +
                       ", \"max_diff\": " + jnum(maxdiff(La, Lc), 9) + "}";
        }
        planted += "]";
        // planted layout mistakes: the reader must refuse each one
        std::string layout_plants = "[";
        auto try_plant = [&](const char * name, const std::vector<uint8_t> & B, const kv_layers_t & KK, bool hy, bool re, bool sw) {
            std::vector<kv_section> s2;
            std::vector<kv_part> p2;
            std::string l2, why;
            bool refused = false;
            try { kv_parse(B, KK, hy, re, sw, rs_replay, s2, p2, l2); } catch (const std::exception & e) { refused = true; why = e.what(); }
            layout_plants += std::string(layout_plants.size() > 1 ? ", " : "") + "{\"plant\": \"" + name + "\", \"refused\": " +
                             (refused ? "true" : "false") + ", \"why\": " + json_str(why) + "}";
        };
        {
            std::vector<uint8_t> cut(B0.begin(), B0.end() - std::min<size_t>(4, B0.size()));
            try_plant("the last 4 bytes cut off", cut, K, hybrid, recurrent, iswa);
            std::vector<uint8_t> extra = B0;
            extra.insert(extra.end(), 4, 0);
            try_plant("4 extra bytes at the end", extra, K, hybrid, recurrent, iswa);
            std::vector<uint8_t> magic = B0;
            magic[0] ^= 1;
            try_plant("one bit of the header changed", magic, K, hybrid, recurrent, iswa);
            kv_layers_t K2 = K;
            K2.has_ext = !K.has_ext;
            try_plant(K.has_ext ? "cells read without their extra positions" : "cells read with extra positions", B0, K2, hybrid, recurrent, iswa);
            if (hybrid) try_plant("a hybrid read as one notepad", B0, K, false, false, false);
            else if (!recurrent) try_plant(iswa ? "two notepads read as one" : "one notepad read as two", B0, K, false, false, !iswa);
        }
        layout_plants += "]";
        // put the memory back as it was, and prove it
        load(B0);
        std::vector<uint8_t> B2(llama_state_seq_get_size(ctx, 0));
        const bool restored = B2.size() == B0.size() && llama_state_seq_get_data(ctx, B2.data(), B2.size(), 0) == B2.size() &&
                              memcmp(B2.data(), B0.data(), B0.size()) == 0;
        cj = std::string("{\"token\": ") + std::to_string(t) + ", \"pos\": " + std::to_string(pmax + 1) +
             ", \"callback\": " + (plain ? "false" : "true") +
             ", \"second_way\": {\"layers_checked\": " + std::to_string(layers_checked) + ", \"layers_equal\": " +
             std::to_string(layers_equal) + ", \"numbers_checked\": " + std::to_string(numbers_checked) +
             ", \"old_rows_unchanged\": " + (old_rows_same ? "true" : "false") +
             ", \"matched_by_value\": " + std::to_string(matched_by_value) + ", \"unmatched\": " + std::to_string(unmatched) +
             ", \"first_difference\": " +
             (first_diff.empty() ? "null" : json_str(first_diff)) + "}" +
             ", \"reload\": {\"scores_identical\": " + (same(La, Lb) ? "true" : "false") + ", \"max_diff\": " +
             jnum(maxdiff(La, Lb), 9) + "}, \"planted\": " + planted + ", \"planted_layout\": " + layout_plants + ", \"memory_restored\": " + (restored ? "true" : "false") + "}";
        if (!restored) throw probe_error("the memory could not be put back exactly after the check");
        put_back.armed = false;
    }
    write_out(jf->s, std::string((const char *) rows.data(), rows.size()));
    const double all_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    emit("{\"event\": \"kv\", \"bytes\": " + std::to_string(n) + ", \"file\": " + json_str(jf->s) + ", \"file_bytes\": " +
         std::to_string(rows.size()) + ", \"layout\": " + json_str(layout) + ", \"pos_min\": " + std::to_string(pmin) +
         ", \"pos_max\": " + std::to_string(pmax) + ", \"cell_ext\": " + (K.has_ext ? "true" : "false") +
         ", \"layers\": {\"attention\": " + std::to_string(K.attn.size()) + ", \"indexer\": " + std::to_string(K.index.size()) +
         ", \"running\": " + std::to_string(K.recur.size()) + ", \"total\": " + std::to_string(llama_model_n_layer(model)) +
         "}, \"sections\": " + kv_secs_json(secs) + ", \"parts\": " + kv_parts_json(parts) + ", \"check\": " + cj +
         ", \"read_ms\": " + jnum(read_ms, 6) + ", \"all_ms\": " + jnum(all_ms, 6) +
         ", \"source\": \"llama_state_seq_get_data (sequence 0), read with llama.cpp " ICECORE_LLAMA_BUILD "'s layout\"}");
    emit("{\"event\": \"done\", \"reason\": \"kv\"}");
}
