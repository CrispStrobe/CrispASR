#!/usr/bin/env python3
"""Run the packed Compact Redux arithmetic tests as v73/HVX code in QEMU."""

import argparse
import hashlib
import math
from pathlib import Path
import re
import subprocess
import time


TESTS = ("test-ggml-hexagon-tq1-g128", "test-ggml-hexagon-tq1-g128-runtime")
PASS = b"HEXAGON_WITNESS_PASS"
FAIL = b"HEXAGON_WITNESS_FAIL"
DOT_GROUP = "htp_hvx_dot_tq1_g128_group"


def run_guest(qemu, image, timeout, trace_options=()):
    command = [
        qemu, "-M", "virt", "-cpu", "v73", "-accel", "tcg", "-m", "32M", "-smp", "1",
        "-display", "none", "-monitor", "none", "-serial", "stdio", "-nic", "none",
        "-no-reboot", "-kernel", image, *trace_options,
    ]
    log = image.with_suffix(".serial.log")
    with log.open("wb") as writer, log.open("rb") as reader:
        guest = subprocess.Popen(command, stdout=writer, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                offset = reader.tell()
                line = reader.readline()
                if line.endswith(b"\n"):
                    if time.monotonic() >= deadline:
                        break
                    print(line.decode(errors="replace").rstrip(), flush=True)
                    if line.strip() == PASS:
                        return
                    if line.strip() == FAIL:
                        raise RuntimeError(f"{image.name}: guest arithmetic failed")
                    continue
                if guest.poll() is not None:
                    raise RuntimeError(f"{image.name}: QEMU exited {guest.returncode} without a guest verdict; see {log}")
                # Leave partial UART lines in the file until QEMU finishes writing them.
                reader.seek(offset)
                time.sleep(0.01)
            raise RuntimeError(f"{image.name}: no guest verdict after {timeout:g}s; see {log}")
        finally:
            # virt has no guest shutdown hook here. The UART verdict is the test status.
            guest.kill()
            guest.wait(timeout=5)


def check_hvx(qemu, nm, image, timeout):
    # Only trace translated blocks in the actual patched dot helper, not vectorized fixture code.
    symbols = subprocess.check_output([nm, "-S", "--defined-only", image], text=True)
    dot = re.search(rf"^([0-9a-f]+) ([0-9a-f]+) [tT] {DOT_GROUP}$", symbols, re.MULTILINE)
    if not dot or int(dot[2], 16) == 0:
        raise RuntimeError(f"{image.name}: cannot locate {DOT_GROUP}")
    trace = image.with_suffix(".hvx.log")
    run_guest(qemu, image, timeout, ("-d", "in_asm", "-D", trace, "-dfilter", f"0x{dot[1]}+0x{dot[2]}"))
    instructions = trace.read_text(encoding="utf-8")
    if not re.search(r"\bvmemu?\(", instructions) or not re.search(r"\bvmpy\w*\(", instructions):
        raise RuntimeError(f"{image.name}: no HVX load and multiply found in {DOT_GROUP}; see {trace}")
    print(f"{image.name}: traced HVX load and multiply in {DOT_GROUP}", flush=True)


def prepare_ggml(repo, work):
    # Use the production staging function without configuring the SDK-dependent backend.
    script = work / "prepare-ggml.cmake"
    script.write_text(
        'cmake_minimum_required(VERSION 3.19)\n'
        'set(CMAKE_CURRENT_SOURCE_DIR "${CRISPASR_SOURCE}")\n'
        'set(CRISPASR_COMPACT_REDUX_HEXAGON ON)\n'
        'include("${CRISPASR_SOURCE}/cmake/CrispasrCompactRedux.cmake")\n'
        'crispasr_prepare_compact_ggml(patched)\n'
        'file(WRITE "ggml-path.txt" "${patched}")\n',
        encoding="utf-8",
    )
    subprocess.run(["cmake", f"-DCRISPASR_SOURCE={repo.as_posix()}", "-P", script], cwd=work, check=True)
    return Path((work / "ggml-path.txt").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ggml", type=Path, help="use an already patched ggml export instead of staging the pinned sources")
    parser.add_argument("--clang", type=Path, required=True, help="Clang with Hexagon frontend")
    parser.add_argument("--lld", type=Path, required=True, help="GNU-flavor LLD or rust-lld with Hexagon code generation")
    parser.add_argument("--llvm-nm", type=Path, required=True, help="LLVM nm for locating the packed function in each ELF")
    parser.add_argument("--qemu", type=Path, required=True, help="qemu-system-hexagon with the virt machine and v73 CPU")
    parser.add_argument("--output-dir", type=Path, required=True, help="new scratch directory for test bitcode and ELFs")
    parser.add_argument("--timeout", type=float, default=30, help="maximum time per guest in seconds")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")

    tests = Path(__file__).resolve().parent
    work = args.output_dir.resolve()
    work.mkdir(parents=True)
    ggml = args.ggml.resolve() if args.ggml else prepare_ggml(tests.parent, work)
    if args.ggml:
        print(f"Using externally supplied ggml export; pin and patches are unverified: {ggml}", flush=True)
    if not (ggml / "src/ggml-hexagon/htp/htp-tq1-g128-matmul.h").is_file():
        parser.error(f"packed Hexagon patches were not found in {ggml}")
    qemu = args.qemu.absolute()
    subprocess.run([qemu, "--version"], check=True)
    # The same oracle sources also build on a C host with the standard library.
    (work / "stdio.h").write_text(
        "#define HEXAGON_STRING_INNER(x) #x\n"
        "#define HEXAGON_STRING(x) HEXAGON_STRING_INNER(x)\n"
        '#define fprintf(stream, format, ...) puts(__FILE_NAME__ ":" HEXAGON_STRING(__LINE__) ": " format)\n'
        "int puts(const char *);\n",
        encoding="utf-8",
    )
    (work / "string.h").write_text("#include <stddef.h>\nvoid *memset(void *, int, size_t);\n", encoding="utf-8")
    # Keep a symbol for the packed dot group without disabling inlining elsewhere in the guest.
    dot_header = work / "hexagon-dot-witness.h"
    dot_header.write_text(
        "#include <stdint.h>\n"
        "#if __HEXAGON_ARCH__ != 73 || __HVX_LENGTH__ != 128\n"
        '#error "The packed witness requires v73 and 128-byte HVX"\n'
        "#endif\n"
        f"static inline __attribute__((noinline)) int32_t {DOT_GROUP}(const uint8_t *, const uint8_t *, const int8_t *);\n",
        encoding="utf-8",
    )
    clang = [
        args.clang.absolute(), "--target=hexagon-unknown-elf", "-mv73", "-mhvx", "-mhvx-length=128b",
        "-ffreestanding", "-fno-pic", "-fno-stack-protector", "-O2", "-std=c11", "-I", work, "-I", ggml / "src",
        "-emit-llvm", "-c",
    ]
    # Do not resolve the ld.lld symlink: its invocation name selects the GNU driver.
    lld = [args.lld.absolute()]
    if args.lld.stem in ("lld", "rust-lld"):
        lld += ["-flavor", "gnu"]
    # The bare-metal startup does not set a global pointer; LTO must emit regular addresses.
    lld += ["-mllvm", "-hexagon-small-data-threshold=0", "-static", "-Ttext=0x10000", "-e", "_start", "-u", "hexagon_witness"]
    startup = work / "hexagon-qemu-guest.bc"
    subprocess.run([*clang, tests / "hexagon-qemu-guest.c", "-o", startup], check=True)
    for name in TESTS:
        print(f"Running {name} on emulated Hexagon v73", flush=True)
        bitcode, image = work / f"{name}.bc", work / f"{name}.elf"
        subprocess.run([*clang, "-include", dot_header, "-Dmain=hexagon_test_main", tests / f"{name}.c", "-o", bitcode], check=True)
        subprocess.run([*lld, startup, bitcode, "-o", image], check=True)
        print(f"{image.name} SHA-256 {hashlib.sha256(image.read_bytes()).hexdigest()}", flush=True)
        check_hvx(qemu, args.llvm_nm.absolute(), image, args.timeout)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc)) from exc
