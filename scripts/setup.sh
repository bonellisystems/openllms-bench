#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v git >/dev/null 2>&1; then
  echo "ERROR: git is required to install pinned LiveBench dependencies." >&2
  exit 1
fi

LIVEBENCH_SPEC="git+https://github.com/MattFisher/LiveBench.git@5af0134fb2e358bc4f2f9bc7f1a2a1efae741d52" # py311-compat

if command -v uv >/dev/null 2>&1; then
  uv venv --allow-existing --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python --no-deps "$LIVEBENCH_SPEC"
else
  PY_BIN=""
  if command -v python3.12 >/dev/null 2>&1; then
    PY_BIN="python3.12"
  elif command -v python3 >/dev/null 2>&1; then
    if python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'; then
      PY_BIN="python3"
    fi
  fi
  if [ -z "$PY_BIN" ]; then
    echo "ERROR: Python 3.12+ is required." >&2
    exit 1
  fi
  "$PY_BIN" -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
  .venv/bin/pip install --no-deps "$LIVEBENCH_SPEC"
fi

# Best-effort pre-download of NLTK tokenizers required by IFEval / LiveBench.
.venv/bin/python -c 'import nltk; [nltk.download(p, quiet=True) for p in ("punkt", "punkt_tab")]' || true

# On macOS, default multiprocessing to 'fork' inside the venv so LiveBench's
# AMPS_Hard `run_with_timeout.<locals>.wrapper` never fails to pickle under 'spawn'
# (including when `inspect eval` is invoked directly without benchmarks/iq_standard.py).
if [[ "$(uname -s)" == "Darwin" ]]; then
  SITE_PKGS="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
  cat > "${SITE_PKGS}/_openllms_macos_fork.py" <<'EOF'
import multiprocessing
import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
    try:
        if multiprocessing.get_start_method(allow_none=True) != "fork":
            multiprocessing.set_start_method("fork", force=True)
    except RuntimeError:
        pass
EOF
  printf 'import _openllms_macos_fork\n' > "${SITE_PKGS}/_openllms_macos_fork.pth"
  echo "Installed macOS fork .pth hook at ${SITE_PKGS}/_openllms_macos_fork.pth"
fi

echo "Setup complete. Activate with: source .venv/bin/activate"
