#!/bin/sh
# Stands in front of ccache on the Linux runners (.github/actions/ccache).
#
# "-march=native" means something else on each CPU, but ccache hashes only the
# words. An object from a newer CPU would be reused on an older one and stop with
# an illegal instruction. So the compiler's answer to that flag has to be part of
# the key, for the few files that are compiled with it. Asked for all files, it
# made a cache worthless on every runner with another CPU than the one it came from.
for arg; do
    case $arg in
        -m*=native*)
            CCACHE_COMPILERCHECK="%compiler% $arg -### -E -x c /dev/null"
            export CCACHE_COMPILERCHECK
            break
            ;;
    esac
done
exec "${CRISPASR_CCACHE:-/usr/bin/ccache}" "$@"
