#!/usr/bin/env bash
# Read-only Apple Silicon GPU thermal-cap runner (no sudo, changes nothing).
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
DURATION="${1:-600}"
OUT_JSONL="${2:-$DIR/last_run.jsonl}"
OUT_SUMMARY="${3:-}"

if [ ! -x "$DIR/sensors" ] || [ "$DIR/sensors.c" -nt "$DIR/sensors" ]; then
    clang -O2 -Wall -Wextra -o "$DIR/sensors" "$DIR/sensors.c" \
        -framework CoreFoundation -framework IOKit -lIOReport
fi

SENSORS_PID=""
cleanup() {
    if [ -n "$SENSORS_PID" ] && kill -0 "$SENSORS_PID" 2>/dev/null; then
        kill -INT "$SENSORS_PID" 2>/dev/null || true
        wait "$SENSORS_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

FIFO="$(mktemp -u /tmp/thermal_check_fifo.XXXXXX)"
mkfifo "$FIFO"
trap 'rm -f "$FIFO"; cleanup' EXIT

"$DIR/sensors" > "$FIFO" &
SENSORS_PID=$!

EXTRA_ARGS=()
if [ -n "$OUT_SUMMARY" ]; then
    EXTRA_ARGS=(--summary-json "$OUT_SUMMARY")
fi

# Ignore SIGINT in parent shell so python handles Ctrl-C cleanly and still prints the report
trap '' INT
python3 "$DIR/report.py" --live --duration "$DURATION" --jsonl "$OUT_JSONL" "${EXTRA_ARGS[@]}" < "$FIFO" || true
