#!/usr/bin/env bash
# Compare lfmolith (CPU VNNI & --fp16) vs llama.cpp (Intel oneAPI SYCL) on:
#   1. Prompt processing (pp) & token generation (tg) throughput at depths 0 and 2048
#   2. Greedy (temp=0) generation accuracy & end-to-end tok/s on identical prompts
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LFMOLITH_BIN="${LFMOLITH_BIN:-$ROOT_DIR/bin/lfmolith}"
MODEL="${MODEL:-$(readlink -f "$ROOT_DIR/model/LFM3-VL-2B-QAD-Q4_0.gguf")}"

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-/home/aziis98/Develop/Repos/llama.cpp-main}"
LLAMA_BIN_DIR="$LLAMA_CPP_DIR/build-sycl-full/bin"
ONEAPI_SETVARS="${ONEAPI_SETVARS:-/opt/intel/oneapi/setvars.sh}"

if [[ ! -x "$LFMOLITH_BIN" ]]; then
    echo "error: $LFMOLITH_BIN not found (run 'make' first)" >&2
    exit 1
fi
if [[ ! -f "$MODEL" ]]; then
    echo "error: model file $MODEL not found" >&2
    exit 1
fi
if [[ -f "$ONEAPI_SETVARS" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "$ONEAPI_SETVARS" --force > /dev/null 2>&1
    set -u
fi
export LD_LIBRARY_PATH="$LLAMA_BIN_DIR:${LD_LIBRARY_PATH:-}"

echo "========================================================================"
echo "1. Throughput Benchmark: pp128 / pp512 & tg64 at depth 0 and 2048"
echo "========================================================================"
echo
echo "--- [lfmolith bench (vnni)] ---"
"$LFMOLITH_BIN" bench "$MODEL" --pp 128 --tg 64 --depth 0,2048 --reps 3
"$LFMOLITH_BIN" bench "$MODEL" --pp 512 --tg 0  --depth 0,2048 --reps 3

echo
echo "--- [lfmolith bench (--fp16)] ---"
"$LFMOLITH_BIN" bench "$MODEL" --fp16 --pp 128 --tg 64 --depth 0,2048 --reps 3

echo
echo "--- [llama.cpp SYCL llama-bench] ---"
"$LLAMA_BIN_DIR/llama-bench" \
    -m "$MODEL" \
    -p 128,512 \
    -n 64 \
    -d 0,2048 \
    -r 3

echo
echo "========================================================================"
echo "2. Greedy (temp=0) Accuracy & End-to-End Speed Comparison"
echo "========================================================================"

USER_PROMPTS=(
    "Explain the difference between stack and heap memory in C in three concise bullet points."
    "Compute the derivative of f(x) = x^3 * ln(x) step by step."
)

for idx in "${!USER_PROMPTS[@]}"; do
    UPROMPT="${USER_PROMPTS[$idx]}"
    CHATML_PROMPT="$(printf '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>' "$UPROMPT")"

    echo
    echo "------------------------------------------------------------------------"
    echo "Prompt #$((idx + 1)): $UPROMPT"
    echo "------------------------------------------------------------------------"

    echo "[lfmolith run (vnni) --temp 0 -n 128]"
    "$LFMOLITH_BIN" run "$MODEL" -p "$CHATML_PROMPT" --temp 0 -n 128
    echo

    echo "[lfmolith run (--fp16) --temp 0 -n 128]"
    "$LFMOLITH_BIN" run "$MODEL" --fp16 -p "$CHATML_PROMPT" --temp 0 -n 128
    echo

    echo "[llama.cpp SYCL llama-cli --single-turn --temp 0 -n 128]"
    "$LLAMA_BIN_DIR/llama-cli" \
        -m "$MODEL" \
        -p "$UPROMPT" \
        -n 128 \
        --single-turn \
        --temp 0.0 --top-k 1 --top-p 1.0 --min-p 0.0 --repeat-penalty 1.0 \
        2>/dev/null | sed -n '/^\[Start thinking\]/,/^Exiting\.\.\./p'
done
