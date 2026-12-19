#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# > 0 )) && [[ $# != 2 || $1 != --smoke || ! ${2:-} =~ ^(deepseek|qwen)$ ]]; then
    echo "Usage: bash scripts/setup_mac.sh [--smoke deepseek|qwen]" >&2
    exit 2
fi
if ! command -v uv >/dev/null || ! command -v git >/dev/null; then
    echo "Install uv and Git before running setup_mac.sh" >&2
    exit 1
fi
if [[ ! -x .venv-mac/bin/python ]]; then
    uv venv --python 3.12 .venv-mac
fi
python=.venv-mac/bin/python
uv pip install --python "$python" -r scripts/mac-requirements.txt
"$python" -m nltk.downloader -q -e punkt punkt_tab stopwords averaged_perceptron_tagger_eng
"$python" benchmarks/mac_bench.py check --suite core,svg
if (( $# )); then
    case "$2" in
        deepseek) endpoint=(--url http://127.0.0.1:8080/v1) ;;
        qwen) endpoint=(--url http://127.0.0.1:8895/v1 --model qwen4-35b-a3b) ;;
    esac
    output="results/mac/smoke-$2-$(date +%Y%m%d-%H%M%S)"
    "$python" benchmarks/mac_bench.py run --suite smoke "${endpoint[@]}" \
        --pack "$2 connectivity check" --engine unverified --base-revision unverified \
        --settings unverified --out "$output"
    echo "Open with: open $output/report/index.html"
fi
echo "Ready. See docs/mac-studio.md for the first run."
