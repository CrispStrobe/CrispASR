#!/usr/bin/env python3
"""Check each redistributable x86 CMake configure command, including development.

#374 covered release.yml; #767 escaped through build.yml's Windows CUDA matrix.
Comments, a flag in a different step, and an earlier overridden -D are not proof.
This static guard complements the actual cache + PE DLL check at packaging time.
No models, compiler, network, or new hosted CI job are needed.
"""
from __future__ import annotations

import argparse
import re
import shlex
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEED = "cmake/redistributable-avx2.cmake"
WORKFLOWS = ("release.yml", "build.yml", "win-cuda-smoke.yml", "win-cuda13-verify.yml")
# Required even when their job-level condition is false on a particular event.
DEVELOPMENT_JOBS = {"windows", "windows-blas", "windows-cublas"}
HIGH_ISA = ("AVX_VNNI", "AVX512", "AVX512_VBMI", "AVX512_VNNI", "AVX512_BF16",
            "AMX_TILE", "AMX_INT8", "AMX_BF16")
EXEMPT_ARCH = ("arm64", "aarch64", "android", "wasm", "macos", "xcframework")


def configure_commands(script: str):
    # YAML has already folded > blocks. Join bash, cmd, and PowerShell continuations.
    script = re.sub(r"[\\^`]\s*\n", " ", script)
    script = re.sub(r"\$\{\{.*?\}\}", "MATRIX_VALUE", script)
    for line in script.splitlines():
        if line.lstrip().startswith(("#", "REM ", "rem ")):
            continue
        # Tokenize before splitting shell operators: CUDA arch lists contain
        # quoted semicolons. Do not treat those as command boundaries.
        if not re.match(r"^\s*cmake\s", line):
            continue
        lexer = shlex.shlex(line, posix=True, punctuation_chars="&|;")
        lexer.whitespace_split = True
        args = []
        for token in [*lexer, ";"]:
            if token in ("&&", "||", ";", "|"):
                if args and args[0] == "cmake" and not any(
                    x in args for x in ("--build", "--install", "--version", "-E", "-P")
                ):
                    yield args
                args = []
            else:
                args.append(token)


def settings(args: list[str]) -> dict[str, str]:
    result = {}
    i = 1
    while i < len(args):
        arg = args[i]
        if arg == "-C" and i + 1 < len(args):
            i += 1
            if args[i].removeprefix("./") == SEED:
                result.update({"GGML_" + k: "OFF" for k in (*HIGH_ISA, "NATIVE", "CPU_ALL_VARIANTS")})
                result.update({"GGML_" + k: "ON" for k in ("SSE42", "AVX", "AVX2", "BMI2", "FMA", "F16C")})
        else:
            if arg == "-D" and i + 1 < len(args):
                i += 1
                arg += args[i]
            match = re.fullmatch(r"-D([^:=]+)(?::[^=]+)?=(.*)", arg)
            if match:
                result[match[1]] = match[2].upper()
        i += 1
    return result


def command_errors(args: list[str], name: str) -> list[str]:
    opts = settings(args)
    portable = opts.get("CRISPASR_PORTABLE_CPU") in ("ON", "TRUE", "1")
    errors = []
    if not portable and opts.get("GGML_NATIVE") not in ("OFF", "FALSE", "0"):
        errors.append("configure must disable GGML_NATIVE (use -C " + SEED + ")")
    variants = opts.get("GGML_CPU_ALL_VARIANTS") == "ON"
    if variants and opts.get("GGML_BACKEND_DL") != "ON":
        errors.append("CPU_ALL_VARIANTS requires BACKEND_DL and packaged baseline modules")
    if portable and variants:
        errors.append("generic legacy and ALL_VARIANTS are different artifact contracts")
    if "avx512" not in name.lower() and not variants:
        for key in HIGH_ISA:
            if not portable and opts.get("GGML_" + key) in ("ON", "TRUE", "1"):
                errors.append("undeclared baseline GGML_" + key)
    for key, value in opts.items():
        if "FLAGS" in key and re.search(r"(?:-MARCH=|-MCPU=|/ARCH:)(?:[^\s]+)|-MAVX(?:512|VNNI|10)|-MAMX", value):
            errors.append("uncontrolled compiler ISA flag in " + key)
    return errors


def audit(path: Path) -> tuple[int, list[str]]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    jobs = doc.get("jobs", {})
    errors = []
    checked = 0
    if path.name == "build.yml":
        for name in sorted(DEVELOPMENT_JOBS - jobs.keys()):
            errors.append(f"{path.name}: missing protected job {name}")
    for name, job in jobs.items():
        if any(arch in name.lower() for arch in EXEMPT_ARCH) or "macos" in str(job.get("runs-on", "")):
            continue
        steps = job.get("steps", [])
        if path.name == "build.yml" and name not in DEVELOPMENT_JOBS:
            # Also catch newly added native artifact producers in this workflow.
            if not any("upload-artifact@" in s.get("uses", "") and
                       re.search(r"(?:bin/|\.dll|\.exe|\.zip|\.tar)", str(s.get("with", {}).get("path", "")))
                       for s in steps):
                continue
        count = 0
        for step in steps:
            for args in configure_commands(str(step.get("run", ""))):
                count += 1
                checked += 1
                label = f"{path.name}/{name}/{step.get('name', 'run')} configure {count}"
                errors.extend(f"{label}: {error}" for error in command_errors(args, name))
        if name in DEVELOPMENT_JOBS and path.name == "build.yml" and not count:
            errors.append(f"{path.name}/{name}: no auditable configure command")
    return checked, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflows", nargs="*", type=Path)
    args = parser.parse_args()
    count, errors = 0, []
    for path in args.workflows or [ROOT / ".github/workflows" / w for w in WORKFLOWS]:
        n, problems = audit(path)
        count += n
        errors.extend(problems)
    if errors:
        print("RESULT: FAIL\n" + "\n".join(errors))
        return 1
    print(f"RESULT: PASS — {count} redistributable configure commands pin the CPU baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
