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

# On macOS, default multiprocessing to 'fork' inside the venv so LiveBench's
# AMPS_Hard `run_with_timeout.<locals>.wrapper` never fails to pickle under 'spawn'
# (including when `inspect eval` is invoked directly without benchmarks/iq_standard.py).
if [[ "$(uname -s)" == "Darwin" ]]; then
  SITE_PKGS="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
  cat > "${SITE_PKGS}/_openllms_macos_fork.pth" <<'EOF'
import multiprocessing as _mp, os as _os, sys as _sys; _sys.platform == "darwin" and (_os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES"), _mp.set_start_method("fork", force=True))
EOF
  echo "Installed macOS fork .pth hook at ${SITE_PKGS}/_openllms_macos_fork.pth"
fi

echo "Setup complete. Activate with: source .venv/bin/activate"
