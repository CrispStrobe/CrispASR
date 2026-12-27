"""tools/ci-ccache.sh must ask the compiler about the CPU for "native" files, and only for them.

Without the question an object from a newer CPU stops with an illegal instruction on an older one.
With the question for every file no runner can use the cache of another CPU type.
"""

import os
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAIN = "%compiler% --version"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        fake = os.path.join(tmp, "ccache")
        with open(fake, "w") as f:
            f.write('#!/bin/sh\nprintf "%s\\n" "$CCACHE_COMPILERCHECK" "$@"\nexit 7\n')
        os.chmod(fake, 0o755)
        env = dict(os.environ, CRISPASR_CCACHE=fake, CCACHE_COMPILERCHECK=PLAIN)
        for flags, want in [
            (["-O2", "-DNAME=a native word"], PLAIN),
            (["-mavx2"], PLAIN),
            (["-DX=native", "-Inative"], PLAIN),
            (["-O3", "-march=native"], "%compiler% -march=native -### -E -x c /dev/null"),
            (["-mcpu=native+dotprod"], "%compiler% -mcpu=native+dotprod -### -E -x c /dev/null"),
        ]:
            args = ["g++", *flags, "-c", "a b.cpp"]
            p = subprocess.run([os.path.join(ROOT, "tools", "ci-ccache.sh"), *args], env=env, capture_output=True, text=True)
            assert p.returncode == 7, f"exit status lost: {p}"
            got = p.stdout.splitlines()
            assert got == [want, *args], f"{flags}: {got}"
    print("ok")


if __name__ == "__main__":
    main()
