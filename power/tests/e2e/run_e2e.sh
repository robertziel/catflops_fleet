#!/bin/bash
# The dry-run end-to-end proof, on an isolated (--internal) docker network; nothing here touches a gateway (the
# panel's static files are mounted read-only, /lb/status is this test's own fixture) or any real box.
#   button (Chromium) → nginx front (the edge's locations) → power service (DRY RUN) → ssh → fake box
#   (built by the REAL host-setup.sh) → forced command `sudo -n -l …` → audit log.
# It runs once per status in tests/e2e/status/ (one server; several servers, one off): which boxes must be held is
# derived from the status served, and both the held and the not-held boxes are asserted.
# Run from power/:  FP_E2E_NET_PREFIX=<a free /24, e.g. 10.231.199> bash tests/e2e/run_e2e.sh <out-dir> [case …]
set -euo pipefail
OUT="$(realpath "${1:?out dir}")"; mkdir -p "$OUT"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
POWER="$REPO/power"
KEYS="${FLEET_POWER_KEYS:-$HOME/.config/fleet-power/keys}"
W="$(mktemp -d)"; chmod 755 "$W"
NET=fp-e2e
# THE TEST NETWORK'S /24, as its first three octets (e.g. 10.231.199): required, because which private range is free
# is the host's to say — a fixed one collided with a network already on the host.
P="${FP_E2E_NET_PREFIX:?set FP_E2E_NET_PREFIX to the first three octets of a free /24 for the isolated test network, e.g. 10.231.199}"
CASES=("${@:2}"); [ ${#CASES[@]} -gt 0 ] || CASES=(one-server several-servers)
for c in "${CASES[@]}"; do [ -f "$POWER/tests/e2e/status/$c.json" ] || { echo "no status tests/e2e/status/$c.json" >&2; exit 2; }; done
containers() { docker rm -f fp-box fp-panel fp-power fp-front >/dev/null 2>&1 || true; }
# ON EVERY EXIT — pass, fail or interrupt — the containers and the network this run made are removed: a network left
# behind holds its /24 on the host.
# THE IMAGES ARE THIS RUN'S OWN (`…:e2e-<run id>`), removed on exit with the rest: a shared tag is another session's
# to rebuild or prune in the middle of a run.
RUN="${FP_E2E_RUN_ID:-$$-$(date +%s)}"
IMG="fleet-power:e2e-$RUN"
BOX_IMG="fleet-power-fakebox:e2e-$RUN"
cleanup() { containers; [ -z "${NETS:-}" ] || docker network rm $NETS >/dev/null 2>&1 || true; docker rmi -f "$IMG" "$BOX_IMG" >/dev/null 2>&1 || true; }
trap cleanup EXIT
containers

docker build -q -t "$IMG" "$POWER" >/dev/null
docker build -q -t "$BOX_IMG" -f "$POWER/tests/e2e/fakebox/Dockerfile" "$POWER" >/dev/null
# An isolated test network `$1` on the /24 `$2`.0: created when absent; one left from another run on another range
# is refused naming it (its fixed addresses would not exist there), never silently reused.
# A network this run made, or found on its own range, is THIS TEST'S (`NETS`) and is removed on exit; the refused one is
# somebody else's and is left alone.
NETS=""
test_net() {
  local have; have="$(docker network inspect -f '{{(index .IPAM.Config 0).Subnet}}' "$1" 2>/dev/null || true)"
  if [ -z "$have" ]; then docker network create --internal --subnet "$2.0/24" "$1" >/dev/null
  elif [ "$have" != "$2.0/24" ]; then echo "network $1 exists on $have, not $2.0/24: docker network rm $1" >&2; exit 2; fi
  NETS="$NETS $1"
}
test_net "$NET" "$P"

echo 'proxy_set_header X-Power-Gate "e2e-gate-secret-0123456789";' > "$W/gate.conf"
echo -n 'e2e-gate-secret-0123456789' > "$W/gate_secret"
python3 -c 'import hashlib,base64;print("operator:{SHA}"+base64.b64encode(hashlib.sha1(b"e2e-pass").digest()).decode())' > "$W/htpasswd"
mkdir -p "$W/audit"; chmod 777 "$W/audit"; chmod 644 "$W"/*.conf "$W/htpasswd"; chmod 644 "$W/gate_secret"

# The fake box installs the REAL host-setup.sh from PUBLIC keys only (copied here) and the test network's source.
mkdir -p "$W/fpkeys"; cp "$KEYS"/*.pub "$W/fpkeys/"; echo "${P}.0/24" > "$W/fpkeys/from-box-b"
chmod 755 "$W/fpkeys"; chmod 644 "$W/fpkeys"/*
all=0
run_case() {
  CASE="$1"; mkdir -p "$OUT/$CASE"; : > "$W/audit/audit.jsonl"
  echo; echo "#### status: $CASE"
  docker run -d --name fp-box --network $NET --ip ${P}.10 -v "$W/fpkeys":/fp-keys:ro "$BOX_IMG" >/dev/null
  docker run -d --name fp-panel --network $NET --network-alias panel -v "$REPO/lb/vllm_lb/static":/static:ro \
    -v "$POWER/tests/e2e":/e2e:ro python:3.12-slim \
    python3 /e2e/panel_fixture.py /static "/e2e/status/$CASE.json" >/dev/null
  sleep 1
  docker run --rm --network $NET "$IMG" sh -c "ssh-keyscan -t ed25519 ${P}.10 2>/dev/null" > "$W/known_hosts"
  chmod 644 "$W/known_hosts"
  docker run -d --name fp-power --network $NET --network-alias power --user 1000:1000 --read-only \
    --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp \
    -v "$KEYS":/keys:ro -v "$W/known_hosts":/e2e/known_hosts:ro -v "$W/gate_secret":/run/secrets/gate:ro \
    -v "$W/audit":/audit -v "$POWER/tests/e2e/run_power.py":/app/run_power.py:ro \
    -e POWER_BIND=0.0.0.0:8016 -e POWER_ALLOWED_HOSTS=front -e POWER_ORIGINS=http://front:8080 -e POWER_DRY_RUN=1 \
    -e POWER_KNOWN_HOSTS=/e2e/known_hosts -e POWER_LB_STATUS=http://panel:8000/lb/status -e POWER_LB_EVENTS=none \
    -e E2E_HOSTS=box-a=${P}.12,box-b=${P}.10,box-c=${P}.10 \
    "$IMG" python /app/run_power.py >/dev/null
  docker run -d --name fp-front --network $NET --network-alias front \
    -v "$POWER/tests/e2e/nginx.conf":/etc/nginx/conf.d/default.conf:ro \
    -v "$W/htpasswd":/etc/nginx/htpasswd:ro -v "$W/gate.conf":/etc/nginx/fleet-power-gate.conf:ro nginx:alpine >/dev/null
  sleep 2

  set +e
  docker run --rm --network $NET -v "$REPO":/src:ro -v "$OUT/$CASE":/out chat-audit:1.55.0 \
    python3 /src/power/tests/e2e/browser.py --base http://front:8080 --out /out
  rc=$?
  # every container's own words, kept before anything below can stop the script: a front that never answered is
  # explained by one of them
  docker logs fp-power > "$OUT/$CASE/power.log" 2>&1 || true
  for c in fp-box fp-panel fp-front; do docker logs --tail 40 "$c" > "$OUT/$CASE/$c.log" 2>&1 || true; done
  set -e
  echo; echo "## audit log written by the service:"; cat "$W/audit/audit.jsonl" | tee "$OUT/$CASE/audit.jsonl"
  if grep -q mallory "$W/audit/audit.jsonl"; then echo "FAIL a client-sent X-Power-User reached the audit log"; rc=1; else echo "PASS no client-sent user name in the audit log"; fi
  echo; echo "## the fake box's stub systemctl (must be EMPTY: the dry-run key only asks sudo):"
  docker exec fp-box sh -c 'cat /tmp/systemctl.log 2>/dev/null || echo "(no calls)"'
  echo "## control POSTs the panel fixture received (must be none):"; docker logs fp-panel 2>&1 | grep -c PANEL-CONTROL-POST || true
  containers
  return $rc
}
for CASE in "${CASES[@]}"; do run_case "$CASE" || all=1; done
exit $all
