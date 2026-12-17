#!/usr/bin/env bash
# Launch your own Ultrafast-Bench runtime behind the Ultrafast-Bench Studio web UI
# and multimodal-enabled OpenAI/Anthropic HTTP APIs (/v1/responses, /v1/chat/completions, /v1/messages).
#
# Mode 1 — Direct Ultrafast-Bench Harbor trial or runtime dir (zero bundling):
#   bash studio/scripts/serve_demo.sh \
#     --ufb-trial /path/to/ultrafast-bench/runs/run1/dpsk-v41f-single-stream-decode__xxxx \
#     --ufb-site /path/to/ultrafast-bench/configs/sites/my-host.toml \
#     --gpus 0,1,2,3 --port 18843
#
#   # Or directly from <ultrafast-bench>/starter/runtime with --ufb-data-dir:
#   bash studio/scripts/serve_demo.sh \
#     --runtime-dir /path/to/ultrafast-bench/starter/runtime \
#     --ufb-data-dir /data/ufb \
#     --gpus 0,1,2,3 --port 18843
#
# Mode 2 — Local packed bundle (created via studio/scripts/pack_engine.py):
#   bash studio/scripts/serve_demo.sh \
#     --bundles-dir ./my_engines \
#     --artifact my-engine \
#     --ufb-site /path/to/ultrafast-bench/configs/sites/my-host.toml \
#     --gpus 0,1,2,3 --port 18843
set -euo pipefail

ZOO_ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"

RUNTIME_DIR="${STUDIO_RUNTIME_DIR:-}"
UFB_TRIAL="${STUDIO_UFB_TRIAL:-}"
BUNDLES_DIR="${STUDIO_BUNDLES_DIR:-}"
UFB_SITE="${STUDIO_UFB_SITE:-}"
UFB_DATA_DIR="${STUDIO_UFB_DATA_DIR:-}"
ARTIFACT=""
LABEL=""
GPUS="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
HOST="${STUDIO_HOST:-127.0.0.1}"
PORT="${STUDIO_PORT:-18843}"
IMAGE="${STUDIO_IMAGE:-ghcr.io/a-suozhang/ultraspeed-bench-modal@sha256:e07716c8dfc04bcb29fec2d6688c61fd1d94030d9f238a9eba799cd479af8982}"
CKPT_DIR="${STUDIO_CKPT_DIR:-}"
WEIGHTS_CACHE="${STUDIO_WEIGHTS_CACHE:-}"
WEIGHTS_CACHE_MODE="ro"
SOURCE_WEIGHTS="${STUDIO_SOURCE_WEIGHTS:-}"
REF_DIR="${STUDIO_REF_DIR:-}"
CUBIN_DIR="${STUDIO_CUBIN_DIR:-}"
CACHE_DIR="${STUDIO_CACHE_DIR:-/tmp/ultrafast-zoo-studio-cache}"
CONTAINER_NAME="${STUDIO_CONTAINER_NAME:-ultrafast-zoo-studio}"
STOP_AT_EOS="${STUDIO_STOP_AT_EOS:-1}"
PREFIX_CACHE="${STUDIO_PREFIX_CACHE:-1}"
PREFILL_GRAPH="${STUDIO_PREFILL_GRAPH:-1}"
INBOX_POLL_S="${STUDIO_INBOX_POLL_S:-0.002}"
IDLE_TIMEOUT="${STUDIO_IDLE_TIMEOUT:-0}"
WARM_LENGTHS="${STUDIO_WARM_LENGTHS:-16}"
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Launch a TP4 DeepSeek-V4.1-Flash runtime produced by Ultrafast-Bench behind
Ultrafast-Bench Studio and OpenAI/Anthropic HTTP APIs.

Engine source (provide ONE of):
  --ufb-trial <path>        Ultrafast-Bench Harbor trial dir (runs/<job>/<trial>; auto-mounts artifacts/task/)
  --runtime-dir <path>      Direct Ultrafast-Bench runtime dir (or repo root / trial dir; auto-resolves starter/runtime or artifacts/task)
  --bundles-dir <path>      Local bundles directory created by studio/scripts/pack_engine.py (use with --artifact)
  --artifact <slug|sha>     Artifact slug or commit hash inside --bundles-dir/catalog.json
  --label <name>            Short model label suffix for direct mode (default: basename or git short SHA)

Ultrafast-Bench data paths (use --ufb-site OR --ufb-data-dir OR explicit flags):
  --ufb-site <toml>         Site profile written by `ufb setup --site <host>` (reads [mounts.dsv41f] USB_HOST_*)
  --ufb-data-dir <path>     Data dir passed to `ufb setup --data-dir <path>` (ckpt, weights_cache, reference_data, flashinfer_cubins)
  --ckpt-dir <path>         Path to DeepSeek-V4.1-Flash checkpoint (or USB_HOST_CKPT)
  --weights-cache <path>    Path to preprocessed TP4 weights cache (or USB_HOST_WCACHE)
  --writable-weights-cache  Mount --weights-cache read-write (for first-time cache build on a new checkpoint)
  --source-weights <path>   Optional extra mount if weights-cache uses symlinks (or USB_HOST_WCACHE_TARGETS)
  --ref-dir <path>          Path to Ultrafast-Bench reference_data directory (or USB_HOST_REF)
  --cubin-dir <path>        Path to FlashInfer cubin cache directory (or USB_HOST_CUBINS)

Options:
  --gpus <id0,id1,id2,id3>  4 GPU indices or UUIDs (default: \$CUDA_VISIBLE_DEVICES or 0,1,2,3)
  --host <addr>             HTTP bind address (default: 127.0.0.1)
  --port <port>             HTTP port (default: 18843)
  --image <docker-image>    Runtime container image (default: $IMAGE)
  --cache-dir <path>        Host cache for compiled extensions (default: $CACHE_DIR)
  --name <container-name>   Docker container name (default: $CONTAINER_NAME)
  --device-eos              Enable device-side --stop-at-eos (default; auto-applies device-eos.patch)
  --no-device-eos           Disable device-side EOS (use unmodified 64-round host-batched serving_raw.py)
  --stop-at-eos <1|0|auto>  Explicit device-side EOS mode (default: 1)
  --prefix-cache <1|0>      Enable single-stream prefix KV cache reuse (default: 1)
  --no-prefix-cache         Disable prefix KV cache reuse
  --prefill-graph <1|0>     Enable SGLang BreakableCUDAGraph prefill (default: 1)
  --no-prefill-graph        Disable SGLang BreakableCUDAGraph prefill (use eager prefill)
  --inbox-poll <sec>        File-queue inbox poll interval in seconds (default: 0.002)
  --idle-timeout <sec>      Engine idle shutdown timeout in seconds (0 = never stop, default: 0)
  --warm-lengths <csv>      Allocator warmup lengths (default: 16)
  --dry-run                 Print resolved docker command without executing
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ufb-trial) UFB_TRIAL="$2"; shift 2 ;;
        --runtime-dir) RUNTIME_DIR="$2"; shift 2 ;;
        --bundles-dir) BUNDLES_DIR="$2"; shift 2 ;;
        --ufb-site) UFB_SITE="$2"; shift 2 ;;
        --ufb-data-dir) UFB_DATA_DIR="$2"; shift 2 ;;
        --artifact) ARTIFACT="$2"; shift 2 ;;
        --label) LABEL="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --image) IMAGE="$2"; shift 2 ;;
        --ckpt-dir) CKPT_DIR="$2"; shift 2 ;;
        --weights-cache) WEIGHTS_CACHE="$2"; shift 2 ;;
        --writable-weights-cache) WEIGHTS_CACHE_MODE="rw"; shift ;;
        --source-weights) SOURCE_WEIGHTS="$2"; shift 2 ;;
        --ref-dir) REF_DIR="$2"; shift 2 ;;
        --cubin-dir) CUBIN_DIR="$2"; shift 2 ;;
        --cache-dir) CACHE_DIR="$2"; shift 2 ;;
        --name) CONTAINER_NAME="$2"; shift 2 ;;
        --device-eos) STOP_AT_EOS="1"; shift ;;
        --no-device-eos) STOP_AT_EOS="0"; shift ;;
        --stop-at-eos) STOP_AT_EOS="$2"; shift 2 ;;
        --prefix-cache) PREFIX_CACHE="$2"; shift 2 ;;
        --no-prefix-cache) PREFIX_CACHE="0"; shift ;;
        --prefill-graph) PREFILL_GRAPH="$2"; shift 2 ;;
        --no-prefill-graph) PREFILL_GRAPH="0"; shift ;;
        --inbox-poll) INBOX_POLL_S="$2"; shift 2 ;;
        --idle-timeout) IDLE_TIMEOUT="$2"; shift 2 ;;
        --warm-lengths) WARM_LENGTHS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

# Resolve --ufb-site / --ufb-data-dir / USB_HOST_* env vars (explicit flags always win)
eval "$(python3 "$ZOO_ROOT/studio/scripts/ufb_paths.py" \
    --ufb-site "$UFB_SITE" \
    --ufb-data-dir "$UFB_DATA_DIR" \
    --ckpt-dir "$CKPT_DIR" \
    --weights-cache "$WEIGHTS_CACHE" \
    --ref-dir "$REF_DIR" \
    --cubin-dir "$CUBIN_DIR" \
    --source-weights "$SOURCE_WEIGHTS")"

if [[ -n "$UFB_TRIAL" ]]; then
    RUNTIME_DIR="$UFB_TRIAL"
fi

STUDIO_LABEL=""
STUDIO_RUNTIME_COMMIT=""
ARTIFACT_SLUG=""
BUNDLE_REL=""

if [[ -n "$RUNTIME_DIR" ]]; then
    if [[ "$DRY_RUN" == "0" && ! -d "$RUNTIME_DIR" ]]; then
        echo "Runtime directory does not exist: $RUNTIME_DIR" >&2
        exit 2
    fi
    if [[ -d "$RUNTIME_DIR" ]]; then
        RUNTIME_DIR="$(cd "$RUNTIME_DIR" && pwd -P)"
        # Auto-resolve Ultrafast-Bench Harbor trial (`artifacts/task/`) or repo root (`starter/runtime/`)
        if [[ ! -f "$RUNTIME_DIR/engine/blocks.py" ]]; then
            if [[ -f "$RUNTIME_DIR/artifacts/task/engine/blocks.py" ]]; then
                [[ -z "$LABEL" ]] && LABEL="$(basename "$RUNTIME_DIR" | tr -cd 'A-Za-z0-9._-' | cut -c1-48)"
                RUNTIME_DIR="$RUNTIME_DIR/artifacts/task"
            elif [[ -f "$RUNTIME_DIR/starter/runtime/engine/blocks.py" ]]; then
                [[ -z "$LABEL" ]] && LABEL="starter"
                RUNTIME_DIR="$RUNTIME_DIR/starter/runtime"
            fi
        fi
    fi
    if [[ -n "$LABEL" ]]; then
        STUDIO_LABEL="$LABEL"
    elif [[ -d "$RUNTIME_DIR/.git" ]] && git -C "$RUNTIME_DIR" rev-parse --short=8 HEAD >/dev/null 2>&1; then
        STUDIO_LABEL="$(git -C "$RUNTIME_DIR" rev-parse --short=8 HEAD)"
        STUDIO_RUNTIME_COMMIT="$(git -C "$RUNTIME_DIR" rev-parse HEAD)"
    else
        STUDIO_LABEL="$(basename "$RUNTIME_DIR" | tr -cd 'A-Za-z0-9._-')"
        STUDIO_LABEL="${STUDIO_LABEL:-local}"
    fi
    ARTIFACT_SLUG="$STUDIO_LABEL"
    STUDIO_RUNTIME_COMMIT="${STUDIO_RUNTIME_COMMIT:-local}"
elif [[ -n "$BUNDLES_DIR" ]]; then
    if [[ -z "$ARTIFACT" ]]; then
        echo "Provide --artifact <slug|sha> when using --bundles-dir" >&2
        exit 2
    fi
    if [[ ! -f "$BUNDLES_DIR/catalog.json" ]]; then
        echo "Missing catalog.json in --bundles-dir ($BUNDLES_DIR). Pack your engine first with studio/scripts/pack_engine.py" >&2
        exit 2
    fi
    BUNDLES_DIR="$(cd "$BUNDLES_DIR" && pwd -P)"
    read -r STUDIO_LABEL STUDIO_RUNTIME_COMMIT ARTIFACT_SLUG BUNDLE_REL < <(
        python3 - "$BUNDLES_DIR/catalog.json" "$ARTIFACT" <<'PY'
import json, sys
catalog = json.loads(open(sys.argv[1]).read())["artifacts"]
q = sys.argv[2].strip().lower()
matches = [
    a for a in catalog
    if a["slug"].lower() == q or a["commit"].lower().startswith(q) or a["short_commit"].lower() == q
]
if len(matches) != 1:
    sys.stderr.write(f"Could not uniquely resolve artifact '{sys.argv[2]}' in {sys.argv[1]} ({len(matches)} matches)\n")
    sys.exit(2)
m = matches[0]
print(m["short_commit"], m["commit"], m["slug"], m["bundle"])
PY
    )
else
    echo "Error: No engine specified. This public repo does not ship prebuilt runtime bundles." >&2
    echo "Pass either:" >&2
    echo "  --runtime-dir /path/to/your/ultrafast-bench/runtime" >&2
    echo "or pack your engine(s) with studio/scripts/pack_engine.py and pass:" >&2
    echo "  --bundles-dir ./my_engines --artifact <slug>" >&2
    exit 2
fi

for var_name in CKPT_DIR WEIGHTS_CACHE REF_DIR CUBIN_DIR; do
    val="${!var_name}"
    if [[ -z "$val" ]]; then
        echo "Missing required path: --$(echo "$var_name" | tr '[:upper:]_' '[:lower:]-')" >&2
        exit 2
    fi
    if [[ "$DRY_RUN" == "0" && ! -e "$val" ]]; then
        echo "Path does not exist: $val ($var_name)" >&2
        exit 2
    fi
done

mkdir -p "$CACHE_DIR"

cmd=(
    docker run --rm --init
    --name "$CONTAINER_NAME"
    --network host
    --tmpfs /task:exec
    --shm-size 64g
    --gpus "\"device=$GPUS\""
    --ulimit memlock=-1
    --ulimit stack=67108864
    -e GLOO_SOCKET_IFNAME=lo
    -e MASTER_ADDR=127.0.0.1
    -e NMB_PY=/opt/nmb/venv/bin/python
    -e NMB_CKPT=/data/ckpt
    -e NMB_WCACHE=/data/weights_cache
    -e NMB_REF=/data/reference_data
    -e FLASHINFER_CUBIN_DIR=/data/flashinfer_cubins
    -e USB_FLASHINFER_AOT=1
    -e PYTHONDONTWRITEBYTECODE=1
    -e TOKENIZERS_PARALLELISM=false
    -e STUDIO_LABEL="$STUDIO_LABEL"
    -e STUDIO_RUNTIME_COMMIT="$STUDIO_RUNTIME_COMMIT"
    -e STUDIO_HOST="$HOST"
    -e STUDIO_PORT="$PORT"
    -e STUDIO_STOP_AT_EOS="$STOP_AT_EOS"
    -e STUDIO_PREFIX_CACHE="$PREFIX_CACHE"
    -e STUDIO_PREFILL_GRAPH="$PREFILL_GRAPH"
    -e STUDIO_INBOX_POLL_S="$INBOX_POLL_S"
    -e STUDIO_IDLE_TIMEOUT="$IDLE_TIMEOUT"
    -e STUDIO_WARM_LENGTHS="$WARM_LENGTHS"
    -v "$ZOO_ROOT:/zoo:ro"
    -v "$ZOO_ROOT/studio/adapter:/demo:ro"
    -v "$CACHE_DIR:/task/cache"
    -v "$WEIGHTS_CACHE:/data/weights_cache:$WEIGHTS_CACHE_MODE"
    -v "$CKPT_DIR:/data/ckpt:ro"
    -v "$REF_DIR:/data/reference_data:ro"
    -v "$CUBIN_DIR:/data/flashinfer_cubins:ro"
)

if [[ -n "$RUNTIME_DIR" ]]; then
    cmd+=(-e STUDIO_RUNTIME_MOUNT=/user_runtime -v "$RUNTIME_DIR:/user_runtime:ro")
else
    cmd+=(-e STUDIO_BUNDLE_PATH="/user_bundles/$BUNDLE_REL" -v "$BUNDLES_DIR:/user_bundles:ro")
fi

if [[ -n "$SOURCE_WEIGHTS" ]]; then
    cmd+=(-v "$SOURCE_WEIGHTS:$SOURCE_WEIGHTS:ro")
fi

cmd+=(--entrypoint /bin/bash "$IMAGE" /zoo/studio/scripts/container_entry.sh)

echo "Engine   : $ARTIFACT_SLUG ($STUDIO_RUNTIME_COMMIT)"
echo "Endpoint : http://${HOST}:${PORT}/"
if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${cmd[@]}"
    echo
    exit 0
fi

exec "${cmd[@]}"
