#!/usr/bin/env bash
# On-pod hard TTL self-destruct backstop for RunPod containers.
#
# Why this exists:
# 1. Over SSH subshells, $RUNPOD_POD_ID and $RUNPOD_API_KEY are often unset ->
#    read them from /proc/1/environ so the pod can always authenticate.
# 2. Cloudflare blocks curl's default User-Agent with HTTP 403 -> always send a
#    standard browser User-Agent.
# 3. Never fire once and swallow status (`>/dev/null 2>&1 || true`), and never
#    rely on `kill 1` (stopping PID 1 does NOT stop RunPod billing).
#
# Usage inside pod start script:
#   bash scripts/pod_selfttl.sh probe
#   nohup bash scripts/pod_selfttl.sh arm 360 >> /workspace/selfttl.log 2>&1 &

set -u

UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
API_BASE="https://rest.runpod.io/v1"

load_pod_env() {
  if [[ -z "${RUNPOD_POD_ID:-}" || -z "${RUNPOD_API_KEY:-}" ]] && [[ -r /proc/1/environ ]]; then
    while IFS='=' read -r -d '' k v; do
      case "$k" in
        RUNPOD_POD_ID)  export RUNPOD_POD_ID="${RUNPOD_POD_ID:-$v}" ;;
        RUNPOD_API_KEY) export RUNPOD_API_KEY="${RUNPOD_API_KEY:-$v}" ;;
      esac
    done < /proc/1/environ
  fi
}

ttl_probe() {
  load_pod_env
  if [[ -z "${RUNPOD_POD_ID:-}" || -z "${RUNPOD_API_KEY:-}" ]]; then
    echo "[self-ttl] PROBE FAIL: RUNPOD_POD_ID or RUNPOD_API_KEY missing (even in /proc/1/environ)"
    return 1
  fi
  code=$(curl -sS -o /dev/null -w "%{http_code}" --max-time 15 \
    -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
    -H "User-Agent: ${UA}" \
    "${API_BASE}/pods/${RUNPOD_POD_ID}" || echo "000")
  if [[ "$code" == "200" ]]; then
    echo "[self-ttl] PROBE OK: pod=${RUNPOD_POD_ID} http=${code}"
    return 0
  fi
  echo "[self-ttl] PROBE WARN: pod=${RUNPOD_POD_ID} GET returned http=${code}"
  return 1
}

ttl_arm() {
  local minutes="${1:?Usage: pod_selfttl.sh arm <minutes>}"
  load_pod_env
  if [[ -z "${RUNPOD_POD_ID:-}" || -z "${RUNPOD_API_KEY:-}" ]]; then
    echo "[self-ttl] ABORT: refusing to arm blind without RUNPOD_POD_ID and RUNPOD_API_KEY"
    return 2
  fi
  echo "[self-ttl] ARMED for ${minutes} min on pod ${RUNPOD_POD_ID}"
  sleep "$(( minutes * 60 ))"
  echo "[self-ttl] TTL EXPIRED (${minutes} min) - deleting pod ${RUNPOD_POD_ID}"
  for attempt in $(seq 1 60); do
    code=$(curl -sS -o /tmp/selfttl_resp.txt -w "%{http_code}" --max-time 15 \
      -X DELETE \
      -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
      -H "User-Agent: ${UA}" \
      "${API_BASE}/pods/${RUNPOD_POD_ID}" || echo "000")
    echo "[self-ttl] attempt ${attempt}/60 -> http=${code} $(head -c 160 /tmp/selfttl_resp.txt 2>/dev/null || true)"
    if [[ "$code" == "200" || "$code" == "204" || "$code" == "404" ]]; then
      echo "[self-ttl] DELETE accepted (http=${code})"
      return 0
    fi
    sleep 60
  done
  echo "[self-ttl] ERROR: 60 delete attempts exhausted"
  return 1
}

case "${1:-}" in
  probe) ttl_probe ;;
  arm)   ttl_arm "${2:-}" ;;
  *)
    echo "Usage: $0 {probe|arm <minutes>}"
    exit 2
    ;;
esac
