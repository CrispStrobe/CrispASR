#!/usr/bin/env bash
# Gives the Emscripten SDK of setup-emsdk the same path in every run.
#
# The action unpacks it below a random directory. The headers are named with their
# full path in the preprocessed source, so ccache never found an object again.
set -euo pipefail
from=${EMSDK:?run setup-emsdk first}
to=${1:?usage: ci-emsdk-path.sh TARGET_DIRECTORY}
[ "$from" != "$to" ] || exit 0
[ -x "$from/upstream/emscripten/emcc" ] || { echo "no emcc below $from" >&2; exit 1; }
[ ! -e "$to" ] || { echo "$to exists" >&2; exit 1; }
mkdir -p "$(dirname "$to")"
mv "$from" "$to"
{
    echo "EMSDK=$to"
    [ -z "${EMSDK_NODE:-}" ] || echo "EMSDK_NODE=${EMSDK_NODE/#"$from"/$to}"
} >> "$GITHUB_ENV"
{
    echo "$to"
    echo "$to/upstream/emscripten" # the last line comes first in PATH
} >> "$GITHUB_PATH"
