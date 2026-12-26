#!/usr/bin/env python3
"""Execute the production GPU-selection helper against a fake device registry.

These controls need no GPU SDK/model; they prove routing, not NPU inference.
Use --header to run the same controls against a historical production header.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / 'src/core/gpu_backend_pref.h'

MOCK = r'''
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#include <stdexcept>
enum ggml_backend_dev_type { GGML_BACKEND_DEVICE_TYPE_CPU, GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU };
struct Backend { int id; };
struct Device { const char* name; ggml_backend_dev_type type; Backend backend; bool fails = false; const char* description = "card"; };
struct Registry { const char* name; std::vector<Device*> devices; };
using ggml_backend_t = Backend*;
using ggml_backend_dev_t = Device*;
using ggml_backend_reg_t = Registry*;
std::vector<Device*> devices;
std::vector<Registry*> registries;
int enumerations = 0;
std::vector<int> initialized;
const char* coopmat = nullptr; // what ggml sees when it creates the device
Backend cpu{-1}, automatic{-2};
namespace core_metal_cache { inline bool apply() { return false; } }
namespace core_cpu_backend {
inline Backend* init() { return &cpu; }
inline bool is_cpu(Backend* b) { return b == &cpu; }
inline void set_n_threads(Backend*, int) {}
inline Backend* round_activations(Backend* b) { return b; }
}
size_t ggml_backend_dev_count() { ++enumerations; return devices.size(); }
Device* ggml_backend_dev_get(size_t i) { return devices.at(i); }
ggml_backend_dev_type ggml_backend_dev_type(Device* dev) { return dev->type; }
const char* ggml_backend_dev_name(Device* dev) { return dev->name; }
const char* ggml_backend_dev_description(Device* dev) { return dev->description; }
Backend* ggml_backend_dev_init(Device* dev, const char*) {
    initialized.push_back(dev->backend.id);
    coopmat = std::getenv("GGML_VK_DISABLE_COOPMAT");
    return dev->fails ? nullptr : &dev->backend;
}
size_t ggml_backend_reg_count() { return registries.size(); }
Registry* ggml_backend_reg_get(size_t i) { return registries.at(i); }
const char* ggml_backend_reg_name(Registry* reg) { return reg->name; }
size_t ggml_backend_reg_dev_count(Registry* reg) { return reg->devices.size(); }
Device* ggml_backend_reg_dev_get(Registry* reg, size_t i) { return reg->devices.at(i); }
Backend* ggml_backend_init_best() { coopmat = std::getenv("GGML_VK_DISABLE_COOPMAT"); return &automatic; }
'''

CONTROL = r'''
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::string mode = argv[1];
    Device host{"CPU", GGML_BACKEND_DEVICE_TYPE_CPU, {-1}};
    Device other{"CUDA0", GGML_BACKEND_DEVICE_TYPE_GPU, {9}};
    Device first{"CANN0", GGML_BACKEND_DEVICE_TYPE_GPU, {0}};
    Device second{"CANN1", GGML_BACKEND_DEVICE_TYPE_GPU, {1}};
    Registry reg{"CANN", {&host, &first, &second}};
    devices = {&host, &other, &first, &second};
    registries = {&reg};
    crispasr_set_gpu_backend_pref("cann");
    int expected = 0;
    if (mode == "direct-second" || mode == "registry-second") {
        crispasr_set_gpu_device_pref(1); expected = 1;
    }
    if (mode == "registry-default" || mode == "registry-second") {
        first.name = "Ascend910B0"; second.name = "Ascend910B1";
    }
    if (mode == "case-insensitive") crispasr_set_gpu_backend_pref("CaNn");
    if (mode == "invalid-index") { crispasr_set_gpu_device_pref(2); expected = -2; }
    if (mode == "failed-selected") {
        crispasr_set_gpu_device_pref(1); second.fails = true; expected = -2;
    }
    if (mode == "cpu") { crispasr_set_gpu_backend_pref("cpu"); expected = -1; }
    if (mode == "auto") { crispasr_set_gpu_backend_pref(""); expected = -2; }
    if (mode == "metal-alias") {
        crispasr_set_gpu_backend_pref("metal"); first.name = "MTL0"; expected = 0;
    }
    const char* software = "llvmpipe (LLVM 22.1.2, 256 bits)";
    if (mode == "software" || mode == "software-registry") first.description = software;
    if (mode == "software-registry") { first.name = "Ascend910B0"; second.name = "Ascend910B1"; }
    if (mode == "software-other") second.description = software;
    if (mode == "software-auto") {
        crispasr_set_gpu_backend_pref(""); first.description = software; expected = -2;
    }
    auto result = crispasr_init_gpu_backend(4);
    if (!result || result->id != expected) {
        fprintf(stderr, "%s: expected device %d, got %d\n", mode.c_str(), expected, result ? result->id : -99);
        return 1;
    }
    if (mode == "cpu" && enumerations != 0) return 3;
    if ((mode == "invalid-index" || mode == "auto") && !initialized.empty()) return 4;
    if (mode == "failed-selected") {
        for (int id : initialized) if (id != 1) return 5;
    }
    printf("%s\n", coopmat ? coopmat : "-");
    return 0;
}
'''


class GPUBackendSelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        text = HEADER.read_text()
        start = text.index('namespace crispasr_gpu_pref {')
        end = text.index('// ── Can this backend actually run')
        production = text[start:end]
        # The baseline predates the setter. This inert compatibility declaration
        # lets it compile while the second-device controls still expose the bug.
        compatibility = '' if 'inline void crispasr_set_gpu_device_pref(' in production else (
            'inline void crispasr_set_gpu_device_pref(int) {}\n')
        cls.temp = tempfile.TemporaryDirectory(prefix='crispasr-gpu-selection-')
        directory = Path(cls.temp.name)
        cls.binary = directory / 'selection'
        source = directory / 'selection.cpp'
        source.write_text(MOCK + compatibility + production + CONTROL)
        try:
            subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            str(source), '-o', str(cls.binary)], check=True,
                           capture_output=True, text=True, timeout=60)
        except BaseException:
            cls.temp.cleanup()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_registered_devices(self):
        for scenario in ('direct-default', 'direct-second', 'registry-default',
                         'registry-second', 'case-insensitive', 'invalid-index',
                         'failed-selected', 'cpu', 'auto', 'metal-alias'):
            with self.subTest(scenario=scenario):
                result = subprocess.run([str(self.binary), scenario],
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)


    def test_llvmpipe_without_cooperative_matrices(self):
        # ggml has to see the variable when it creates the device, and only for this driver.
        def seen(scenario, **extra):
            env = {k: v for k, v in os.environ.items()
                   if k not in ('GGML_VK_DISABLE_COOPMAT', 'CRISPASR_VK_LLVMPIPE_COOPMAT')}
            result = subprocess.run([str(self.binary), scenario], env={**env, **extra},
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout.strip()

        for scenario in ('software', 'software-registry', 'software-auto'):
            with self.subTest(scenario=scenario):
                self.assertEqual(seen(scenario), '1')
                self.assertEqual(seen(scenario, CRISPASR_VK_LLVMPIPE_COOPMAT='1'), '-')
                self.assertEqual(seen(scenario, GGML_VK_DISABLE_COOPMAT='user'), 'user')
        for scenario in ('direct-default', 'registry-default', 'auto', 'software-other'):
            with self.subTest(scenario=scenario):
                self.assertEqual(seen(scenario), '-')

    def test_cli_visible_device_ordinals(self):
        # #663: compile the CLI's device parsing and both Whisper selectors.
        # Check device identities, including the first weight buffer candidate.
        cli = (ROOT / "examples/cli/cli.cpp").read_text()
        whisper = (ROOT / "src/crispasr.cpp").read_text()
        header = (ROOT / "src/core/gpu_backend_pref.h").read_text()
        helper = header[header.index('namespace crispasr_gpu_pref {'):
                        header.index('// ── Can this backend actually run')]
        parser = cli[cli.index("static int parse_gpu_device("):
                     cli.index("static bool whisper_params_parse_arg_backend_vad(")]
        env = cli[cli.index('    if (const char* env_device ='):
                  cli.index('    for (int i = 1;', cli.index('static bool whisper_params_parse('))]
        flags = cli[cli.index('if (arg == "-dev"'):cli.index('    } else if (arg == "--backend")')]
        propagate = cli[cli.index("        const int pin = crispasr_gpu_pref::cli_device();"):
                        cli.index("\n    }", cli.index("        const int pin = crispasr_gpu_pref::cli_device();"))]
        compute = whisper[whisper.index('void crispasr_apply_cli_gpu_pref('):
                          whisper.index('static std::vector<ggml_backend_t> whisper_backend_init(')]
        weights = whisper[whisper.index('using buft_list_t ='):whisper.index('    // CPU Extra\n')]
        stubs = r"""
#include <cerrno>
#include <climits>
#define ggml_log_set(...)
#define CRISPASR_LOG_INFO(...)
#define CRISPASR_LOG_ERROR(...)
struct whisper_context_params { bool use_gpu = true; int gpu_device = 0; std::string gpu_backend; };
using ggml_backend_buffer_type_t = Backend*;
Backend* ggml_backend_dev_buffer_type(Device* dev) { return &dev->backend; }
"""
        main = """
    return buft_list;
}
int main(int argc, char** argv) {
    whisper_context_params params;
""" + env + """
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
#define ARGV_NEXT argv[++i]
""" + flags + r"""
        } else return 3;
    }
""" + propagate + r"""
    auto mask = [](const char* key) { auto* s = getenv(key); return s ? s : "-"; };
    const std::string vk = mask("GGML_VK_VISIBLE_DEVICES");
    Device host{"CPU", GGML_BACKEND_DEVICE_TYPE_CPU, {-1}};
    Device igpu{"Vulkan0", GGML_BACKEND_DEVICE_TYPE_IGPU, {0}};
    Device dgpu{"Vulkan1", GGML_BACKEND_DEVICE_TYPE_GPU, {1}};
    Device cuda{"CUDA0", GGML_BACKEND_DEVICE_TYPE_GPU, {9}};
    devices = {&host};
    if (getenv("MIXED")) devices.push_back(&cuda);
    if (vk == "1" || vk == "1,0") {
        std::swap(igpu.name, dgpu.name); // Vulkan numbers the visible order
        devices.push_back(&dgpu);
    }
    if (vk != "1") devices.push_back(&igpu);
    if (vk == "-") devices.push_back(&dgpu);
    auto* compute = whisper_backend_init_gpu(params);
    auto weights = make_buft_list(params);
    auto* shared = crispasr_init_gpu_backend(4);
    printf("%d %d %d %s %s\n", compute ? compute->id : -1,
           weights.empty() ? -1 : weights.front().second->id, shared ? shared->id : -99,
           vk.c_str(), mask("CUDA_VISIBLE_DEVICES"));
}
"""
        src = Path(self.temp.name) / "cli.cpp"
        exe = src.with_suffix("")
        src.write_text(MOCK + stubs + helper + parser + compute + weights + main)
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
                       check=True, timeout=60)
        clean = {k: v for k, v in os.environ.items() if k not in (
            "CRISPASR_ARG_DEVICE", "GGML_VK_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
            "CRISPASR_GPU_PREF_CPU_LEGACY", "MIXED")}
        for args, overrides, expected in (
            ("", {}, "0 0 -2"),  # shared helper keeps auto selection until explicitly pinned
            ("-dev 0", {}, "0 0 0"),
            ("-dev 1", {}, "1 1 1"),
            ("--gpu-backend AUTO -dev 1", {}, "1 1 1"),
            ("--device 1 --gpu-backend vulkan", {"MIXED": "1"}, "1 1 1"),
            ("--gpu-backend cuda -dev 0", {"MIXED": "1"}, "9 9 9"),
            ("--gpu-backend cuda -dev 1", {"MIXED": "1"}, "-1 -1 -1"),
            ("-dev 1", {"GGML_VK_VISIBLE_DEVICES": "1,0", "CUDA_VISIBLE_DEVICES": "2"}, "0 0 0"),
            ("-dev 0", {"GGML_VK_VISIBLE_DEVICES": "1"}, "1 1 1"),
            ("-dev 1", {"GGML_VK_VISIBLE_DEVICES": "1"}, "-1 -1 -1"),
            ("--gpu-backend cpu -dev 1", {}, "-1 -1 -1"),
            ("", {"CRISPASR_ARG_DEVICE": "1"}, "1 1 1"),
            ("-dev 0", {"CRISPASR_ARG_DEVICE": "1"}, "0 0 0"),
        ):
            with self.subTest(args=args, overrides=overrides):
                result = subprocess.run([str(exe), *args.split()], env={**clean, **overrides},
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                masks = [overrides.get(k, "-") for k in ("GGML_VK_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")]
                self.assertEqual(result.stdout.strip(), " ".join([expected, *masks]))
        for value in ("", "-1", "1x", "2147483648", "99999999999999999999999"):
            with self.subTest(value=value):
                result = subprocess.run([str(exe), "--device", value], env=clean,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_mini_bs_session_preserves_process_device_preference(self):
        source = (ROOT / "src/crispasr_c_api.cpp").read_text()
        begin = source.index('    if (s->backend == "mini-bs-roformer"')
        end = source.index("#endif", begin)
        dispatch = source[begin:end]
        header = (ROOT / "src/core/gpu_backend_pref.h").read_text()
        production = header[header.index('namespace crispasr_gpu_pref {'):
                            header.index('// ── Can this backend actually run')]
        model = r'''
#include "mini_bs_roformer.h"
struct mini_bs_roformer_context {};
mini_bs_roformer_context model_context;
mini_bs_roformer_params observed;
mini_bs_roformer_params mini_bs_roformer_default_params() { return {0, true, 0, 0, false}; }
mini_bs_roformer_context* mini_bs_roformer_init_from_file(const char*, mini_bs_roformer_params params) {
    observed = params; return &model_context;
}
struct crispasr_session {
    std::string backend;
    int n_threads = 3;
    mini_bs_roformer_context* mini_bsr_ctx = nullptr;
};
bool g_open_use_gpu_tls = true;
crispasr_session* dispatch_open(crispasr_session* s, const char* model_path) {
'''
        control = r'''
return nullptr;
}
int main() {
    for (const char* alias : {"mini-bs-roformer", "mini_bs_roformer", "mini-bs-roformer-v2.5"}) {
        for (int device : {0, 1, 7}) {
            for (bool enabled : {false, true}) {
                crispasr_session session;
                session.backend = alias;
                crispasr_set_gpu_device_pref(device);
                g_open_use_gpu_tls = enabled;
                if (dispatch_open(&session, "fixture.gguf") != &session) return 1;
                if (observed.gpu_device != device || observed.n_threads != 3 || observed.use_gpu != enabled) return 2;
                if (session.mini_bsr_ctx != &model_context) return 3;
            }
        }
    }
    return 0;
}
'''
        directory = Path(self.temp.name)
        fixture = directory / "mini-session.cpp"
        executable = directory / "mini-session"
        fixture.write_text(MOCK + production + model + dispatch + control)
        built = subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                                "-I", str(ROOT / "src"), str(fixture), "-o", str(executable)],
                               capture_output=True, text=True, timeout=60)
        self.assertEqual(built.returncode, 0, built.stderr)
        result = subprocess.run([str(executable)], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--header', type=Path)
    args, remaining = parser.parse_known_args()
    if args.header is not None:
        HEADER = args.header
    unittest.main(argv=[__file__, *remaining])
