#!/usr/bin/env python3
"""clang-tidy with stored results, for CMAKE_<LANG>_CLANG_TIDY.

Usage: cached_clang_tidy.py CLANG_TIDY [options] SOURCE -- COMPILER ARGS...

A file gets the stored report when nothing clang-tidy looks at has changed: the
preprocessed source with its comments (NOLINT) and macros, the effective
settings, the options and the clang-tidy version. Only runs that end with exit
code 0 are stored. Without CLANG_TIDY_CACHE_DIR this is plain clang-tidy.
"""

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def output(command):
    return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout


def preprocess_command(compile_command):
    command, skip = [], False
    for arg in compile_command:
        if skip:
            skip = False
        elif arg in ("-o", "-MF", "-MT", "-MQ"):
            skip = True
        elif arg not in ("-c", "-MD", "-MMD"):
            command.append(arg)
    return command + ["-E", "-CC", "-dD"]


def key(tidy, options, compile_command):
    source = next(o for o in reversed(options) if not o.startswith("-"))
    digest = hashlib.sha256()
    for part in (
        output([tidy, "--version"]),
        output([tidy, "--dump-config", source, "--"]),
        "\0".join(options + ["--"] + compile_command).encode(),
        output(preprocess_command(compile_command)),
    ):
        digest.update(b"%d:" % len(part))
        digest.update(part)
    return digest.hexdigest()


def main():
    command = sys.argv[1:]
    cache = os.environ.get("CLANG_TIDY_CACHE_DIR")
    entry = None
    if cache and "--" in command:
        split = command.index("--")
        try:
            entry = Path(cache) / key(command[0], command[1:split], command[split + 1 :])
        except (OSError, StopIteration, subprocess.CalledProcessError):
            pass  # clang-tidy reports what is wrong
    if entry and entry.is_file():
        os.utime(entry)  # the job deletes entries that no run used
        sys.stdout.buffer.write(entry.read_bytes())
        return 0
    result = subprocess.run(command, stdout=subprocess.PIPE)
    sys.stdout.buffer.write(result.stdout)
    if entry and result.returncode == 0:
        entry.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=entry.parent, delete=False) as f:
            f.write(result.stdout)
        os.replace(f.name, entry)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
