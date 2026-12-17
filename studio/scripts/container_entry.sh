#!/usr/bin/env bash
set -euo pipefail

: "${STUDIO_LABEL:?STUDIO_LABEL is required}"

if [[ -n "${STUDIO_RUNTIME_MOUNT:-}" ]]; then
    if [[ ! -d "$STUDIO_RUNTIME_MOUNT" ]]; then
        echo "Mounted runtime directory not found inside container: $STUDIO_RUNTIME_MOUNT" >&2
        exit 2
    fi
    mkdir -p /task/starter/runtime
    "$NMB_PY" - "$STUDIO_RUNTIME_MOUNT" /task/starter/runtime <<'PY'
import shutil, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
skip = {".git", "__pycache__", "build"}
for item in src.iterdir():
    if item.name in skip:
        continue
    target = dst / item.name
    if item.is_dir():
        shutil.copytree(item, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so", "build"), symlinks=True)
    else:
        shutil.copy2(item, target)
PY
    cd /task/starter/runtime
else
    : "${STUDIO_RUNTIME_COMMIT:?STUDIO_RUNTIME_COMMIT is required for bundle mode}"
    BUNDLE="${STUDIO_BUNDLE_PATH:-/zoo/artifacts/bundles/${STUDIO_LABEL}.bundle}"
    if [[ ! -f "$BUNDLE" ]]; then
        echo "Bundle not found inside container: $BUNDLE" >&2
        exit 2
    fi
    git clone -q "$BUNDLE" /task/starter/runtime
    cd /task/starter/runtime
    git checkout -q --detach "$STUDIO_RUNTIME_COMMIT"
fi

has_device_eos=0
if grep -q "limit_commit_at_eos" engine/tail.py; then
    has_device_eos=1
fi

stop_mode="${STUDIO_STOP_AT_EOS:-1}"
entry=/demo/serving_raw.py
extra=()
if [[ "$stop_mode" == "1" ]] || { [[ "$stop_mode" == "auto" ]] && [[ "$has_device_eos" == "1" ]]; }; then
    if [[ "$has_device_eos" == "0" ]]; then
        if [[ -d .git ]]; then
            git apply /zoo/artifacts/patches/device-eos.patch
        else
            git init -q && git apply /zoo/artifacts/patches/device-eos.patch
        fi
    fi
    entry=/demo/serving_engine.py
    extra=(--stop-at-eos)
fi

# Reduce file-queue inbox poll interval from 200 ms to 2 ms and treat --idle-timeout <= 0 as disabled
POLL_S="${STUDIO_INBOX_POLL_S:-0.002}"
"$NMB_PY" - "$POLL_S" <<'PY'
import pathlib, sys
p = pathlib.Path("engine/server.py")
txt = p.read_text(encoding="utf-8")
poll = float(sys.argv[1])
if "time.sleep(0.2)" in txt and poll != 0.2:
    txt = txt.replace("time.sleep(0.2)", f"time.sleep({poll})")
if "if time.time() - last > args.idle_timeout else" in txt:
    txt = txt.replace(
        "if time.time() - last > args.idle_timeout else",
        "if args.idle_timeout > 0 and time.time() - last > args.idle_timeout else",
    )
p.write_text(txt, encoding="utf-8")
PY

source ./env.sh
export TORCH_EXTENSIONS_DIR="/task/cache/extensions/${STUDIO_LABEL}"
mkdir -p "$TORCH_EXTENSIONS_DIR"

IDLE_TIMEOUT="${STUDIO_IDLE_TIMEOUT:-0}"
WARM_LENGTHS="${STUDIO_WARM_LENGTHS:-16}"

"$NMB_PY" "$entry" "${extra[@]}" \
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
