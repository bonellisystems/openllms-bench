#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python --no-deps "git+https://github.com/MattFisher/LiveBench.git@py311-compat"
else
  python3.12 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
  .venv/bin/pip install --no-deps "git+https://github.com/MattFisher/LiveBench.git@py311-compat"
fi

echo "Setup complete. Activate with: source .venv/bin/activate"
