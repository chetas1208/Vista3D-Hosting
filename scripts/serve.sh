#!/usr/bin/env bash
# One-command launcher for the VISTA-3D stack (API + 2 GPU workers + frontend).
#
# Usage:
#   bash scripts/serve.sh start     # start everything
#   bash scripts/serve.sh stop      # stop everything we started
#   bash scripts/serve.sh status    # show health + processes
#   bash scripts/serve.sh restart   # stop then start
#
# Env is set explicitly here so it never inherits stale shell exports.
set -u

cd "$(dirname "$0")/.." || exit 1
REPO="$(pwd)"

# ---- config --------------------------------------------------------------
# NOTE: we deliberately read overrides from V3D_* vars (not STORAGE_ROOT etc.)
# so a stray/leftover STORAGE_ROOT/PUBLIC_BASE_URL in your shell can never
# silently redirect the stack. Override like:  V3D_STORAGE_ROOT=/data bash serve.sh
export APP_HOST="${V3D_APP_HOST:-0.0.0.0}"
export APP_PORT="${V3D_APP_PORT:-8000}"
# Worded LAN hostname used in returned status/result/metadata/callback URLs.
# Clients must resolve this name (e.g. /etc/hosts: "<server-ip>  $API_HOSTNAME").
API_HOSTNAME="${V3D_API_HOSTNAME:-vista3d-api}"
export STORAGE_ROOT="${V3D_STORAGE_ROOT:-$HOME/vista3d-data}"
export DATABASE_URL="${V3D_DATABASE_URL:-sqlite:///$STORAGE_ROOT/vista3d.db}"
export MODEL_ROOT="${V3D_MODEL_ROOT:-$REPO/models/vista3d}"
export PUBLIC_BASE_URL="${V3D_PUBLIC_BASE_URL:-http://$API_HOSTNAME:$APP_PORT}"
export CORS_ORIGINS="${V3D_CORS_ORIGINS:-*}"
export GENERATE_PREVIEWS="${V3D_GENERATE_PREVIEWS:-true}"
export ENABLE_CALLBACKS="${V3D_ENABLE_CALLBACKS:-true}"
# Runtime mode: direct_python | monai_bundle | monai_bundle_mgpu_batch
export VISTA_RUNTIME="${V3D_VISTA_RUNTIME:-direct_python}"
export VISTA_BUNDLE_ROOT="${V3D_VISTA_BUNDLE_ROOT:-}"
export VISTA_ENABLE_MGPU_BATCH="${V3D_VISTA_ENABLE_MGPU_BATCH:-true}"
export VISTA_MGPU_NPROC="${V3D_VISTA_MGPU_NPROC:-2}"
export VISTA_BATCH_MAX_SIZE="${V3D_VISTA_BATCH_MAX_SIZE:-4}"
export VISTA_BATCH_WAIT_SECONDS="${V3D_VISTA_BATCH_WAIT_SECONDS:-10}"
FRONTEND_PORT="${V3D_FRONTEND_PORT:-5173}"
START_FRONTEND="${V3D_START_FRONTEND:-1}"

mkdir -p "$STORAGE_ROOT"
PIDDIR="$STORAGE_ROOT/pids"
mkdir -p "$PIDDIR"

# Ensure/read the capability-URL secret BEFORE launching, so the frontend and
# status checks know the full unique URL. (Reused across restarts; never
# regenerated automatically.)
endpoint_url() {
  python -m backend.admin show-endpoint 2>/dev/null | tail -n 1
}

start() {
  echo "STORAGE_ROOT=$STORAGE_ROOT"
  echo "PUBLIC_BASE_URL=$PUBLIC_BASE_URL"
  echo "MODEL_ROOT=$MODEL_ROOT"

  BASE_URL="$(endpoint_url)"
  echo "Unique API base URL: $BASE_URL"

  nohup uvicorn backend.main:app --host "$APP_HOST" --port "$APP_PORT" \
    > "$STORAGE_ROOT/logs/api.log" 2>&1 &
  echo $! > "$PIDDIR/api.pid"; echo "API pid $(cat "$PIDDIR/api.pid")"

  CUDA_VISIBLE_DEVICES=0 nohup python -m backend.worker --gpu 0 \
    > "$STORAGE_ROOT/worker_gpu0.out" 2>&1 &
  echo $! > "$PIDDIR/worker0.pid"; echo "worker0 pid $(cat "$PIDDIR/worker0.pid")"

  CUDA_VISIBLE_DEVICES=1 nohup python -m backend.worker --gpu 1 \
    > "$STORAGE_ROOT/worker_gpu1.out" 2>&1 &
  echo $! > "$PIDDIR/worker1.pid"; echo "worker1 pid $(cat "$PIDDIR/worker1.pid")"

  if [ "$START_FRONTEND" = "1" ] && [ -d frontend/node_modules ]; then
    VITE_API_BASE="$BASE_URL" nohup npm --prefix frontend run dev -- \
      --host 0.0.0.0 --port "$FRONTEND_PORT" > "$STORAGE_ROOT/frontend.out" 2>&1 &
    echo $! > "$PIDDIR/frontend.pid"; echo "frontend pid $(cat "$PIDDIR/frontend.pid")"
  fi

  echo "Waiting for API + models..."
  sleep 18
  status
}

stop() {
  for name in api worker0 worker1 frontend; do
    f="$PIDDIR/$name.pid"
    if [ -f "$f" ]; then
      pid="$(cat "$f")"
      kill "$pid" 2>/dev/null && echo "stopped $name ($pid)"
      rm -f "$f"
    fi
  done
}

status() {
  echo "--- processes ---"
  for name in api worker0 worker1 frontend; do
    f="$PIDDIR/$name.pid"
    [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null \
      && echo "$name: running ($(cat "$f"))" || echo "$name: not running"
  done
  local base; base="$(endpoint_url)"
  echo "--- unique API base URL ---"
  echo "$base"
  echo "--- health ---"
  # Derive the local health URL: replace the scheme+host with localhost, keep /x/<secret>.
  local secret_path; secret_path="$(printf '%s' "$base" | sed -E 's#^https?://[^/]+##')"
  curl -s "http://localhost:$APP_PORT${secret_path}/health" \
    | python3 -c "import sys,json;d=json.load(sys.stdin);print('status:',d['status'],'model_loaded:',d['model_loaded'],'workers:',len(d['workers']))" \
    2>/dev/null || echo "API not responding yet"
}

case "${1:-start}" in
  start)   start ;;
  stop)    stop ;;
  restart) stop; sleep 2; start ;;
  status)  status ;;
  *) echo "usage: $0 {start|stop|status|restart}"; exit 1 ;;
esac
