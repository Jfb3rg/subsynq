#!/bin/sh
# Optional start path inside the engine's own container. The engine replaces this shell, keeping its PID, signals and
# exit status. The collector is best effort: nothing it does can delay, stop or fail the engine.
[ "$#" -gt 0 ] || { echo 'engine-pressure: no engine command' >&2; exit 64; }
here=${0%/*}
if command -v perl >/dev/null 2>&1; then
    # The subshell ends at once, so the container's init (or the engine as PID 1) adopts the collector.
    ( perl "$here/collector.pl" "${SUBSYNQ_PRESSURE_DIR:-/run/subsynq-pressure}" "$$" </dev/null >/dev/null & )
else
    echo 'engine-pressure: no_perl, engine starts without measurements' >&2
fi
exec "$@"
