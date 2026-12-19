#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v uv >/dev/null; then
    echo "Install uv and Git before running setup_mac.sh" >&2
    exit 1
fi
if [[ ! -x .venv-mac/bin/python ]]; then
    uv venv --python 3.12 .venv-mac
fi
python=.venv-mac/bin/python
uv pip install --python "$python" -r scripts/mac-requirements.txt
"$python" -m nltk.downloader -q -e punkt punkt_tab stopwords averaged_perceptron_tagger_eng
"$python" benchmarks/mac_bench.py prepare --suite core,svg
echo "Ready. See docs/mac-studio.md for the first run."
