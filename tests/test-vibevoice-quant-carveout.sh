#!/usr/bin/env bash
# Regression guard for the VibeVoice quantization carve-out (issue #171).
#
# The realtime/1.5b/7b VibeVoice TTS models generate audio with a diffusion
# prediction head (pred.*) that runs under classifier-free guidance over 20
# solver steps. Quantizing that head lets a tiny error compound into a
# hallucinated non-speech "music"/hum onset before the voice. crispasr-quantize
# therefore keeps the trajectory/control stack (pred.*, at_conn.*, se_conn.*,
# tts_eos.*, tts_types.*) at source precision for any `vibevoice-*` arch, while
# the LM backbone (lm.*, tts_lm.*) and the deterministic VAE decoder (at_dec.*)
# are quantized normally. This test asserts that split so the carve-out can't be
# silently dropped.
#
# Two floors of Q8_0 apply below 8 bits: the language models of a width that no
# K-quant tiles (896 in Realtime 0.5B; Q4_0 there garbles the end of the
# speech), and the small stages 1 to 6 of the VAE decoder.
set -euo pipefail

QUANT="${1:-}"
FIXTURE="${2:-}"
# Fall back to conventional locations when run outside ctest.
if [ -z "$QUANT" ]; then
    for c in build/bin/crispasr-quantize ./crispasr-quantize; do
        [ -x "$c" ] && QUANT="$c" && break
    done
fi
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -z "$FIXTURE" ] && FIXTURE="$SCRIPT_DIR/fixtures/vibevoice-quant-carveout.gguf"

if [ -z "$QUANT" ] || [ ! -x "$QUANT" ]; then
    echo "SKIP: crispasr-quantize binary not found (pass as \$1)"; exit 0
fi
if [ ! -f "$FIXTURE" ]; then
    echo "SKIP: fixture GGUF not found at $FIXTURE"; exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

fail() { echo "FAIL: $1"; exit 1; }

# assert_decision <logfile> <tensor-prefix> copying|quantizing
assert_decision() {
    local log="$1" prefix="$2" want="$3" line
    line="$(grep -E "[0-9]+\] +${prefix}" "$log" | head -1 || true)"
    [ -n "$line" ] || fail "no line for tensor '$prefix' in quantize output"
    case "$want" in
        copying)    echo "$line" | grep -q "copying"    || fail "$prefix should be kept (copying), got: $line" ;;
        quantizing) echo "$line" | grep -q "quantizing" || fail "$prefix should be quantized, got: $line" ;;
    esac
}

for q in q8_0 q4_k; do
    LOG="$TMP/$q.log"
    "$QUANT" "$FIXTURE" "$TMP/out-$q.gguf" "$q" >"$LOG" 2>&1 || fail "quantize $q exited non-zero"
    # Trajectory/control stack must be kept at source precision.
    for p in "pred\." "at_conn\." "se_conn\." "tts_eos\." "tts_types\."; do
        assert_decision "$LOG" "$p" copying
    done
    # Backbone + deterministic VAE decoder must be quantized.
    for p in "lm\." "tts_lm\." "at_dec\."; do
        assert_decision "$LOG" "$p" quantizing
    done
    echo "OK: $q — diffusion head protected, backbone quantized"
done

# The escape hatch must quantize everything, including pred.*.
LOG="$TMP/all.log"
CRISPASR_VIBEVOICE_QUANT_ALL=1 "$QUANT" "$FIXTURE" "$TMP/out-all.gguf" q8_0 >"$LOG" 2>&1 \
    || fail "quantize with QUANT_ALL exited non-zero"
assert_decision "$LOG" "pred\." quantizing
echo "OK: CRISPASR_VIBEVOICE_QUANT_ALL=1 quantizes pred.*"

# Floors: narrow language models (64 values in the fixture) ...
assert_type() {
    local log="$1" name="$2" want="$3"
    grep -F "$name" "$log" | grep -qi "quantizing to $want" || fail "$name should become $want, got: $(grep -F "$name" "$log")"
}
assert_type "$TMP/q4_k.log" "] lm.layers.0.ffn.up.weight" q8_0
assert_type "$TMP/q4_k.log" "] tts_lm.layers.0.ffn.up.weight" q8_0

# ... and the later decoder stages, but neither stage 0 nor a language model that q4_k tiles.
python3 - "$TMP/wide.gguf" <<'PY'
import struct
import sys

names = ("lm.layers.0.ffn.up.weight", "tts_lm.layers.0.ffn.up.weight", "at_dec.s.0.0.ffn.up.weight", "at_dec.s.1.0.ffn.up.weight")


def string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


with open(sys.argv[1], "wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", 3, len(names), 1))
    f.write(string("general.architecture") + struct.pack("<I", 8) + string("vibevoice-tts"))
    for index, name in enumerate(names):
        f.write(string(name) + struct.pack("<IQQIQ", 2, 256, 32, 0, index * 32 * 256 * 4))
    f.write(b"\0" * ((-f.tell()) % 32))
    f.write(b"".join(struct.pack("<f", i / 128.0 - 1.0) for i in range(256)) * 32 * len(names))
PY
LOG="$TMP/wide.log"
"$QUANT" "$TMP/wide.gguf" "$TMP/out-wide.gguf" q4_k >"$LOG" 2>&1 || fail "quantize of 256-wide rows exited non-zero"
assert_type "$LOG" "tts_lm.layers.0.ffn.up.weight" q4_k
assert_type "$LOG" "at_dec.s.0.0.ffn.up.weight" q4_k
assert_type "$LOG" "at_dec.s.1.0.ffn.up.weight" q8_0
echo "OK: q8_0 floors of narrow language models and the later decoder stages"

echo "PASS: vibevoice quant carve-out"
