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
TMPDIR_RUN=""
cleanup() {
    if [ -n "$SENSORS_PID" ] && kill -0 "$SENSORS_PID" 2>/dev/null; then
        kill -TERM "$SENSORS_PID" 2>/dev/null || true
        for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
            kill -0 "$SENSORS_PID" 2>/dev/null || break
            sleep 0.1
        done
        if kill -0 "$SENSORS_PID" 2>/dev/null; then
            kill -KILL "$SENSORS_PID" 2>/dev/null || true
        fi
        wait "$SENSORS_PID" 2>/dev/null || true
    fi
    if [ -n "$TMPDIR_RUN" ]; then
        rm -rf "$TMPDIR_RUN"
    fi
}
trap cleanup EXIT

TMPDIR_RUN="$(mktemp -d /tmp/thermal_check.XXXXXX)"
FIFO="$TMPDIR_RUN/fifo"
mkfifo "$FIFO"

"$DIR/sensors" > "$FIFO" &
SENSORS_PID=$!

EXTRA_ARGS=()
if [ -n "$OUT_SUMMARY" ]; then
    EXTRA_ARGS=(--summary-json "$OUT_SUMMARY")
fi

# Ignore SIGINT in parent shell so python handles Ctrl-C cleanly and still prints the report
trap '' INT
set +e
python3 "$DIR/report.py" --live --duration "$DURATION" --jsonl "$OUT_JSONL" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} < "$FIFO"
RC=$?
set -e
exit "$RC"
