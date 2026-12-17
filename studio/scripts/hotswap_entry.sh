#!/usr/bin/env bash
set -euo pipefail

BASE_BUNDLE="${STUDIO_BASE_BUNDLE:?STUDIO_BASE_BUNDLE is required (set by serve_hotswap.sh)}"
BASE_COMMIT="${STUDIO_BASE_COMMIT:?STUDIO_BASE_COMMIT is required (set by serve_hotswap.sh)}"

git clone -q "$BASE_BUNDLE" /task/starter/runtime
cd /task/starter/runtime
git checkout -q --detach "$BASE_COMMIT"

extra=()
if [[ "${STUDIO_STOP_AT_EOS:-1}" == "1" ]]; then
    if ! grep -q "limit_commit_at_eos" engine/tail.py; then
        git apply /zoo/artifacts/patches/device-eos.patch
    fi
    extra=(--stop-at-eos)
fi

# Reduce file-queue inbox poll interval from 200 ms to 2 ms and treat --idle-timeout <= 0 as disabled
POLL_S="${STUDIO_INBOX_POLL_S:-0.002}"
"$NMB_PY" - "$POLL_S" <<'PY'
import pathlib, sys
p = pathlib.Path("engine/server.py")
txt = p.read_text(encoding="utf-8")
poll = float(sys.argv[1])
if "time.sleep(0.2)" in txt:
    txt = txt.replace("time.sleep(0.2)", f"time.sleep({poll})")
if "if time.time() - last > args.idle_timeout else" in txt:
    txt = txt.replace(
        "if time.time() - last > args.idle_timeout else",
        "if args.idle_timeout > 0 and time.time() - last > args.idle_timeout else",
    )
p.write_text(txt, encoding="utf-8")
PY

source ./env.sh
export STUDIO_HOTSWAP=1
export STUDIO_ZOO_ROOT="${STUDIO_BUNDLES_DIR:-/zoo}"
export STUDIO_ARTIFACTS_DIR=/task/artifacts
export STUDIO_EXT_CACHE_DIR=/task/cache/extensions
export STUDIO_INITIAL_ARTIFACT="${STUDIO_INITIAL_ARTIFACT:-starter}"
export TORCH_EXTENSIONS_DIR="$STUDIO_EXT_CACHE_DIR/base"
mkdir -p "$STUDIO_ARTIFACTS_DIR" "$TORCH_EXTENSIONS_DIR"

IDLE_TIMEOUT="${STUDIO_IDLE_TIMEOUT:-0}"
WARM_LENGTHS="${STUDIO_WARM_LENGTHS:-16}"

"$NMB_PY" /demo/serving_hotswap.py "${extra[@]}" \
    --run-dir /tmp/engine \
    --traces '' \
    --warm-lengths "$WARM_LENGTHS" \
    --idle-timeout "$IDLE_TIMEOUT" &
engine=$!

trap 'kill "$engine" "${http:-}" 2>/dev/null || true' EXIT

while [[ ! -f /tmp/engine/READY ]]; do
    kill -0 "$engine" || exit 4
    sleep 2
done

"$NMB_PY" /demo/server.py &
http=$!
wait -n "$engine" "$http"
