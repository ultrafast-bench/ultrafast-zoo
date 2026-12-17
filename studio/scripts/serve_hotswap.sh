#!/usr/bin/env bash
# Launch a single resident TP4 server (Option A) that loads DeepSeek-V4.1-Flash weights ONCE
# and lets you hot-swap between your own packed Ultrafast-Bench engines via POST /v1/runtime/switch.
#
# First pack 1+ engines with studio/scripts/pack_engine.py:
#   python3 studio/scripts/pack_engine.py pack --runtime-dir /path/to/starter/runtime --slug starter --out-dir ./my_engines
#   python3 studio/scripts/pack_engine.py pack --runtime-dir /path/to/my/runtime      --slug my-opt  --out-dir ./my_engines
#
# Then launch hot-swap Studio:
#   bash studio/scripts/serve_hotswap.sh \
#     --bundles-dir ./my_engines \
#     --initial-artifact my-opt \
#     --gpus 0,1,2,3 --port 18843 \
#     --ckpt-dir /path/to/DeepSeek-V4.1-Flash \
#     --weights-cache /data/ufb/weights_cache \
#     --ref-dir /data/ufb/reference_data \
#     --cubin-dir /data/ufb/flashinfer_cubins
set -euo pipefail

ZOO_ROOT="$(cd "$(dirname "$0")/../.." && pwd -P)"

BUNDLES_DIR="${STUDIO_BUNDLES_DIR:-}"
UFB_SITE="${STUDIO_UFB_SITE:-}"
UFB_DATA_DIR="${STUDIO_UFB_DATA_DIR:-}"
INITIAL_ARTIFACT=""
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
CONTAINER_NAME="${STUDIO_CONTAINER_NAME:-ultrafast-zoo-hotswap}"
STOP_AT_EOS="${STUDIO_STOP_AT_EOS:-1}"
PREFIX_CACHE="${STUDIO_PREFIX_CACHE:-1}"
PREFILL_GRAPH="${STUDIO_PREFILL_GRAPH:-1}"
IDLE_TIMEOUT="${STUDIO_IDLE_TIMEOUT:-0}"
WARM_LENGTHS="${STUDIO_WARM_LENGTHS:-16}"
LOCK_RUNTIME="${STUDIO_LOCK_RUNTIME:-0}"
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Launch a single resident TP4 DeepSeek-V4.1-Flash server (Option A hot-swap).
Weights are loaded once; hot-swap between any engines packed in --bundles-dir via POST /v1/runtime/switch.

Options:
  --bundles-dir <path>          Local engines directory created by studio/scripts/pack_engine.py (required)
  --initial-artifact <slug|sha> Initial engine slug or commit hash to activate (default: first entry in catalog.json)
  --gpus <id0,id1,id2,id3>      4 GPU indices or UUIDs (default: \$CUDA_VISIBLE_DEVICES or 0,1,2,3)
  --host <addr>                 HTTP bind address (default: 127.0.0.1)
  --port <port>                 HTTP port (default: 18843)
  --image <docker-image>        Runtime container image (default: $IMAGE)
  --ufb-site <toml>             Site profile written by `ufb setup --site <host>` (reads [mounts.dsv41f] USB_HOST_*)
  --ufb-data-dir <path>         Data dir passed to `ufb setup --data-dir <path>` (ckpt, weights_cache, reference_data, flashinfer_cubins)
  --ckpt-dir <path>             Path to DeepSeek-V4.1-Flash checkpoint (or USB_HOST_CKPT)
  --weights-cache <path>        Path to preprocessed TP4 weights cache (or USB_HOST_WCACHE)
  --writable-weights-cache      Mount --weights-cache read-write (for first-time cache build on a new checkpoint)
  --source-weights <path>       Optional extra mount if weights-cache symlinks to source weights (or USB_HOST_WCACHE_TARGETS)
  --ref-dir <path>              Path to Ultrafast-Bench reference_data directory (or USB_HOST_REF)
  --cubin-dir <path>            Path to FlashInfer cubin cache directory (or USB_HOST_CUBINS)
  --cache-dir <path>            Host cache for compiled extensions (default: $CACHE_DIR)
  --name <container-name>       Docker container name (default: $CONTAINER_NAME)
  --stop-at-eos <1|0>           Apply device-eos.patch to base runtime (default: 1)
  --prefix-cache <1|0>          Enable single-stream prefix KV cache reuse (default: 1)
  --no-prefix-cache             Disable prefix KV cache reuse
  --prefill-graph <1|0>         Enable SGLang BreakableCUDAGraph prefill (default: 1)
  --no-prefill-graph            Disable SGLang BreakableCUDAGraph prefill (use eager prefill)
  --idle-timeout <sec>          Engine idle shutdown timeout in seconds (0 = never stop, default: 0)
  --warm-lengths <csv>          Allocator warmup lengths (default: 16)
  --lock-runtime                Lock server and Studio UI to the initial artifact (disable switching)
  --dry-run                     Print resolved docker command without executing
  -h, --help                    Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bundles-dir) BUNDLES_DIR="$2"; shift 2 ;;
        --ufb-site) UFB_SITE="$2"; shift 2 ;;
        --ufb-data-dir) UFB_DATA_DIR="$2"; shift 2 ;;
        --initial-artifact) INITIAL_ARTIFACT="$2"; shift 2 ;;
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
        --stop-at-eos) STOP_AT_EOS="$2"; shift 2 ;;
        --prefix-cache) PREFIX_CACHE="$2"; shift 2 ;;
        --no-prefix-cache) PREFIX_CACHE="0"; shift ;;
        --prefill-graph) PREFILL_GRAPH="$2"; shift 2 ;;
        --no-prefill-graph) PREFILL_GRAPH="0"; shift ;;
        --idle-timeout) IDLE_TIMEOUT="$2"; shift 2 ;;
        --warm-lengths) WARM_LENGTHS="$2"; shift 2 ;;
        --lock-runtime) LOCK_RUNTIME="1"; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

if [[ -z "$BUNDLES_DIR" ]]; then
    echo "Error: --bundles-dir <path> is required (pack your Ultrafast-Bench engines first via studio/scripts/pack_engine.py)." >&2
    exit 2
fi
if [[ ! -f "$BUNDLES_DIR/catalog.json" ]]; then
    echo "Missing catalog.json in --bundles-dir ($BUNDLES_DIR)." >&2
    exit 2
fi
BUNDLES_DIR="$(cd "$BUNDLES_DIR" && pwd -P)"

# Validate initial artifact & resolve base runtime bundle from --bundles-dir/catalog.json
read -r INIT_SLUG INIT_SHORT INIT_COMMIT BASE_BUNDLE_REL BASE_COMMIT < <(
    python3 - "$BUNDLES_DIR/catalog.json" "$INITIAL_ARTIFACT" <<'PY'
import json, sys
catalog = json.loads(open(sys.argv[1]).read())["artifacts"]
if not catalog:
    sys.stderr.write(f"No artifacts listed in {sys.argv[1]}\n")
    sys.exit(2)
q = sys.argv[2].strip().lower()
if not q:
    m = catalog[0]
else:
    matches = [
        a for a in catalog
        if a["slug"].lower() == q or a["commit"].lower().startswith(q) or a["short_commit"].lower() == q
    ]
    if len(matches) != 1:
        sys.stderr.write(f"Could not uniquely resolve initial artifact '{sys.argv[2]}' ({len(matches)} matches)\n")
        sys.exit(2)
    m = matches[0]
# Prefer a 'starter' bundle for frozen host files if present; otherwise use the initial artifact's frozen host files.
starter = next((a for a in catalog if a["slug"].lower() == "starter"), m)
print(m["slug"], m["short_commit"], m["commit"], starter["bundle"], starter["commit"])
PY
)

# Resolve --ufb-site / --ufb-data-dir / USB_HOST_* env vars (explicit flags always win)
eval "$(python3 "$ZOO_ROOT/studio/scripts/ufb_paths.py" \
    --ufb-site "$UFB_SITE" \
    --ufb-data-dir "$UFB_DATA_DIR" \
    --ckpt-dir "$CKPT_DIR" \
    --weights-cache "$WEIGHTS_CACHE" \
    --ref-dir "$REF_DIR" \
    --cubin-dir "$CUBIN_DIR" \
    --source-weights "$SOURCE_WEIGHTS")"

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

mkdir -p "$CACHE_DIR/extensions"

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
    -e STUDIO_HOTSWAP=1
    -e STUDIO_BUNDLES_DIR=/user_bundles
    -e STUDIO_BASE_BUNDLE="/user_bundles/$BASE_BUNDLE_REL"
    -e STUDIO_BASE_COMMIT="$BASE_COMMIT"
    -e STUDIO_INITIAL_ARTIFACT="$INIT_SLUG"
    -e STUDIO_LABEL="$INIT_SHORT"
    -e STUDIO_RUNTIME_COMMIT="$INIT_COMMIT"
    -e STUDIO_HOST="$HOST"
    -e STUDIO_PORT="$PORT"
    -e STUDIO_STOP_AT_EOS="$STOP_AT_EOS"
    -e STUDIO_PREFIX_CACHE="$PREFIX_CACHE"
    -e STUDIO_PREFILL_GRAPH="$PREFILL_GRAPH"
    -e STUDIO_IDLE_TIMEOUT="$IDLE_TIMEOUT"
    -e STUDIO_WARM_LENGTHS="$WARM_LENGTHS"
    -e STUDIO_LOCK_RUNTIME="$LOCK_RUNTIME"
    -v "$ZOO_ROOT:/zoo:ro"
    -v "$ZOO_ROOT/studio/adapter:/demo:ro"
    -v "$BUNDLES_DIR:/user_bundles:ro"
    -v "$CACHE_DIR:/task/cache"
    -v "$WEIGHTS_CACHE:/data/weights_cache:$WEIGHTS_CACHE_MODE"
    -v "$CKPT_DIR:/data/ckpt:ro"
    -v "$REF_DIR:/data/reference_data:ro"
    -v "$CUBIN_DIR:/data/flashinfer_cubins:ro"
)

if [[ -n "$SOURCE_WEIGHTS" ]]; then
    cmd+=(-v "$SOURCE_WEIGHTS:$SOURCE_WEIGHTS:ro")
fi

cmd+=(--entrypoint /bin/bash "$IMAGE" /zoo/studio/scripts/hotswap_entry.sh)

echo "Hot-Swap Resident Server (Option A)"
echo "Bundles  : $BUNDLES_DIR"
echo "Initial  : $INIT_SLUG ($INIT_COMMIT)"
echo "Endpoint : http://${HOST}:${PORT}/"
echo "Switch   : POST http://${HOST}:${PORT}/v1/runtime/switch  {\"artifact\": \"<slug|sha>\"}"
if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "${cmd[@]}"
    echo
    exit 0
fi

exec "${cmd[@]}"
