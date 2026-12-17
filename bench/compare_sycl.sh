#!/usr/bin/env bash
# Compare xellm vs llama.cpp (Intel oneAPI SYCL) on:
#   1. Prompt processing (pp) & token generation (tg) throughput at depths 0 and 2048
#   2. Greedy (temp=0) generation accuracy & end-to-end tok/s on identical prompts
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
XELLM_BIN="${XELLM_BIN:-$ROOT_DIR/bin/xellm}"
MODEL="${MODEL:-}"
LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-}"
ONEAPI_SETVARS="${ONEAPI_SETVARS:-/opt/intel/oneapi/setvars.sh}"

usage() {
    cat <<'EOF'
Usage: bench/compare_sycl.sh [options] <MODEL.gguf> <LLAMA_BIN_DIR>

Compare xellm against llama.cpp (SYCL) on prefill/decode throughput and
greedy generation accuracy.

Arguments / Options:
  -m, --model PATH          Path to GGUF model file (or 1st positional arg)
  -l, --llama-bin-dir DIR   Directory containing llama-bench and llama-cli (or 2nd positional arg)
      --xellm-bin PATH   Path to xellm binary (default: ./bin/xellm)
      --oneapi-setvars PATH Path to Intel oneAPI setvars.sh (default: /opt/intel/oneapi/setvars.sh)
  -h, --help                Show this help message
EOF
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        -m|--model)
            MODEL="${2:-}"
            shift 2
            ;;
        --model=*)
            MODEL="${1#*=}"
            shift
            ;;
        -l|--llama-bin-dir)
            LLAMA_BIN_DIR="${2:-}"
            shift 2
            ;;
        --llama-bin-dir=*)
            LLAMA_BIN_DIR="${1#*=}"
            shift
            ;;
        --xellm-bin)
            XELLM_BIN="${2:-}"
            shift 2
            ;;
        --xellm-bin=*)
            XELLM_BIN="${1#*=}"
            shift
            ;;
        --oneapi-setvars)
            ONEAPI_SETVARS="${2:-}"
            shift 2
            ;;
        --oneapi-setvars=*)
            ONEAPI_SETVARS="${1#*=}"
            shift
            ;;
        -*)
            echo "error: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

if [[ -z "$MODEL" && ${#POSITIONAL[@]} -ge 1 ]]; then
    MODEL="${POSITIONAL[0]}"
fi
if [[ -z "$LLAMA_BIN_DIR" && ${#POSITIONAL[@]} -ge 2 ]]; then
    LLAMA_BIN_DIR="${POSITIONAL[1]}"
fi

if [[ -z "$MODEL" || -z "$LLAMA_BIN_DIR" ]]; then
    echo "error: missing required <MODEL.gguf> and/or <LLAMA_BIN_DIR> arguments" >&2
    echo >&2
    usage >&2
    exit 2
fi

if [[ ! -x "$LLAMA_BIN_DIR/llama-bench" && -x "$LLAMA_BIN_DIR/bin/llama-bench" ]]; then
    LLAMA_BIN_DIR="$LLAMA_BIN_DIR/bin"
elif [[ ! -x "$LLAMA_BIN_DIR/llama-bench" && -x "$LLAMA_BIN_DIR/build-sycl-full/bin/llama-bench" ]]; then
    LLAMA_BIN_DIR="$LLAMA_BIN_DIR/build-sycl-full/bin"
fi

if [[ ! -x "$XELLM_BIN" ]]; then
    echo "error: $XELLM_BIN not found (run 'make' first)" >&2
    exit 1
fi
if [[ ! -f "$MODEL" ]]; then
    echo "error: model file '$MODEL' not found" >&2
    exit 1
fi
if [[ ! -x "$LLAMA_BIN_DIR/llama-bench" ]]; then
    echo "error: '$LLAMA_BIN_DIR/llama-bench' not found or not executable" >&2
    exit 1
fi

if [[ -n "$ONEAPI_SETVARS" && -f "$ONEAPI_SETVARS" ]]; then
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
echo "--- [xellm bench (vnni+xmx)] ---"
"$XELLM_BIN" bench "$MODEL" --pp 128 --tg 64 --depth 0,2048 --reps 3
"$XELLM_BIN" bench "$MODEL" --pp 512 --tg 0  --depth 0,2048 --reps 3

echo
echo "--- [xellm bench (--fp16)] ---"
"$XELLM_BIN" bench "$MODEL" --fp16 --pp 128 --tg 64 --depth 0,2048 --reps 3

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

    echo "[xellm run (vnni+xmx) --temp 0 -n 128]"
    "$XELLM_BIN" run "$MODEL" -p "$CHATML_PROMPT" --temp 0 -n 128
    echo

    echo "[xellm run (--fp16) --temp 0 -n 128]"
    "$XELLM_BIN" run "$MODEL" --fp16 -p "$CHATML_PROMPT" --temp 0 -n 128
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
