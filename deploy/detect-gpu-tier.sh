#!/usr/bin/env bash
# Auto-detects NVIDIA GPU compute capability and generates a ready-to-run .env file
# for the Dockerized aiupscale-worker (selecting :latest vs :legacy automatically).
set -euo pipefail

PORT="${AIUPSCALE_PORT:-7865}"
REMOTE_MODE=0
OUT_ENV=".env"

for arg in "$@"; do
  case "$arg" in
    --remote)
      REMOTE_MODE=1
      ;;
    *)
      OUT_ENV="$arg"
      ;;
  esac
done

if [ "$PORT" -lt 1000 ] || [ "$PORT" -gt 7999 ]; then
  echo "Error: AIUPSCALE_PORT must be between 1000 and 7999 (got ${PORT})." >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "Error: nvidia-smi not found. Install NVIDIA drivers and nvidia-container-toolkit first." >&2
  exit 1
fi

GPU_INFO="$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -n 1)"
GPU_NAME="$(echo "$GPU_INFO" | cut -d',' -f1 | xargs)"
COMPUTE_CAP="$(echo "$GPU_INFO" | cut -d',' -f2 | xargs)"
MAJOR="$(echo "$COMPUTE_CAP" | cut -d'.' -f1)"
MINOR="$(echo "$COMPUTE_CAP" | cut -d'.' -f2)"

if [ "$MAJOR" -gt 7 ] || { [ "$MAJOR" -eq 7 ] && [ "$MINOR" -ge 5 ]; }; then
  TAG="latest"
  DOCKERFILE_TIER="modern"
elif [ "$MAJOR" -ge 6 ]; then
  TAG="legacy"
  DOCKERFILE_TIER="legacy"
else
  echo "Error: Detected GPU '${GPU_NAME}' (SM ${COMPUTE_CAP}) is older than Pascal (SM 6.0) and unsupported." >&2
  exit 1
fi

API_KEY="${AIUPSCALE_API_KEY:-$(openssl rand -hex 24 2>/dev/null || python3 -c 'import secrets; print(secrets.token_hex(24))')}"
HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
HOST_IP="${HOST_IP:-0.0.0.0}"

cat > "$OUT_ENV" <<EOF
# Auto-generated for GPU: ${GPU_NAME} (SM ${COMPUTE_CAP})
AIUPSCALE_IMAGE_TAG=${TAG}
AIUPSCALE_DOCKERFILE_TIER=${DOCKERFILE_TIER}
AIUPSCALE_PORT=${PORT}
AIUPSCALE_API_KEY=${API_KEY}
AIUPSCALE_BIND_IP=${AIUPSCALE_BIND_IP:-0.0.0.0}
AIUPSCALE_ALLOWED_MEDIA_ROOTS=/media
MEDIA_DIR=./media
MEDIA_MOUNT_PATH=/media
NVIDIA_VISIBLE_DEVICES=all
EOF

echo "Detected GPU: ${GPU_NAME} (SM ${COMPUTE_CAP})"
echo "Selected worker Docker tier: ${DOCKERFILE_TIER} (image tag :${TAG})"
echo "Wrote configuration to ${OUT_ENV} (port ${PORT})."
echo ""
if [ "$REMOTE_MODE" -eq 1 ]; then
  echo "Next step (Remote GPU Host):"
  echo "  1. Edit MEDIA_DIR in ${OUT_ENV} to point to your shared NFS/SMB media mount."
  echo "  2. Start the standalone remote worker:"
  echo "     docker compose -f deploy/docker-compose.remote-worker.yml --env-file ${OUT_ENV} up -d"
  echo ""
  echo "In Jellyfin Dashboard -> Plugins -> AI Upscale -> Connection -> Multi-Worker GPU Pool:"
  echo "  Click '+ Add Worker Host' with:"
  echo "    Worker URL:     http://${HOST_IP}:${PORT}"
  echo "    Worker API Key: ${API_KEY}"
else
  echo "Next step:"
  echo "  docker compose -f deploy/docker-compose.example.yml --env-file ${OUT_ENV} up -d"
  echo ""
  echo "In Jellyfin Dashboard -> Plugins -> AI Upscale:"
  echo "  Worker URL:     http://aiupscale-worker:${PORT}"
  echo "  Worker API Key: ${API_KEY}"
fi
