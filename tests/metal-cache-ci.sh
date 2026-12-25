#!/usr/bin/env bash
# One configuration of .github/workflows/metal-cache-test.yml:
#   tests/metal-cache-ci.sh ON|OFF      (BUILD_SHARED_LIBS)
set -euo pipefail
shared=$1
build=build-$shared
git rev-parse HEAD HEAD:ggml
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS="$shared" -DGGML_METAL=ON \
    -DCRISPASR_BUILD_TESTS=ON -DCRISPASR_BUILD_SERVER=OFF
cmake --build "$build" --target test-metal-pipeline-cache -j 3
# The lifecycle checks skip explicitly on a runner without a GPU.
# Catch 3.7.1 discovery splits semicolon-valued PROPERTIES: only
# the first label survives. Select this suite by its actual names.
ctest --test-dir "$build" -R '^metal pipeline cache:' --show-only=json-v1 >"$build/metal-cache-discovery.json"
python3 - "$build/metal-cache-discovery.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    tests = json.load(f)['tests']
assert len(tests) == 2, [t['name'] for t in tests]
print('METAL_CACHE_DISCOVERY_PASS:', [t['name'] for t in tests])
PY
ctest --test-dir "$build" -R '^metal pipeline cache:' --no-tests=error \
    --output-on-failure --timeout 60 --output-junit metal-cache.xml
