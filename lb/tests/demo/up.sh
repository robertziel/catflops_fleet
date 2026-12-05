#!/usr/bin/env bash
# THE DEMO HARNESS: the gateway on a local docker network with three synthetic boxes, two stand-in engines,
# an alert receiver that refuses every alert, and seeded history — for UX audits (audit.sh) and for looking at the
# panel's box-health, findings, alerts, /metrics, daily, Activity, Check and History views without a fleet.
#
#   lb/tests/demo/up.sh          build the image from this checkout, seed, start; prints the URL
#   lb/tests/demo/down.sh        stop and remove every demo container, the network and the state and fleet volumes
#
# Wiring (env, all optional): DEMO_PORT (loopback port the panel is published on; default 28676), DEMO_ID (the
# instance; default p<DEMO_PORT>), DEMO_IMAGE (default fleet-lb:demo), DEMO_ENGINE_DOWN_AFTER_S (box-c's classic server
# stops after this; default 45), DEMO_FLEET (the fleet file beside this script; default fleet.demo.yml —
# fleet.load.demo.yml has an ssh-controlled pair, for the cluster card's load controls). See demo-env.sh.
# DEMO_STAND=boxes: SIMULATED BOXES — the gateway's ssh plays a one-box recipe server's pass (ssh-stand-in with stand.py)
# and engine.py serves every node it starts, streamed at an engine's pace: Start, Scale and Stop work end to end, no host
# reached (deploy/readme-images/build: the README's pictures). DEMO_SENDER (default audit: sender.py's boxes with faults
# to find; readme: the readme fleet's boxes, healthy, busy with what the stand serves). DEMO_TRAFFIC=<n>: n client
# requests kept in flight through the gateway (traffic.py). DEMO_SEED (default audit; readme: the readme fleet's history,
# seed.py).
# DEMO_HUB=1 (with DEMO_FLEET=fleet.fetch.demo.yml): PROVISIONING — a loopback stand-in for the Hugging Face hub
# (fake_hub.py) serving DEMO_HUB_MODEL's weights (a library id; default glm-5.3-flash-nvfp4, a recipe whose image pin is whole) as a few
# small files, MODELS_DIR in the state volume, and every matrix image recorded in each box's inventory, so a recipe of
# that model dropped on the pair is downloaded, copied into box-a's store and checked from box-b — no network.
# NO HOST IS REACHED: the gateway's `ssh` is ssh-stand-in (mounted over the image's), which answers `status` as an idle
# box and refuses every other verb — an ssh-controlled cluster in a demo fleet is observed "off", and a Start fails.
# SIDE BY SIDE: every container (demo-<role>-<id>), the state volume and the labels carry the instance's id, so two
# instances on two ports run at once; the instance's fleet file is its own volume's (demo-env.sh `fvol`), written by
# the gateway as production writes lb/fleet/fleet.yml; down.sh (same DEMO_PORT / DEMO_ID) removes only its own, nothing is left behind.
#
# ONE NETWORK NAMESPACE, NO DOCKER NETWORK. The sidecars join demo-lb's namespace (--network container:demo-lb), so
# the gateway reaches its engines, its alert receiver and the sender on loopback and the demo creates no docker network
# (a host whose address pools are spent cannot create one). Ports inside: 8010 gateway, 48291/udp telemetry, 8100 and
# 8001 engines, 8080 alert receiver. The audit joins the same namespace and opens http://127.0.0.1:8010/.
# (demo-lb is demo-lb-<id> and so on: demo-env.sh.)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
lb="$(cd "$here/../.." && pwd)"
image="${DEMO_IMAGE:-fleet-lb:demo}"
. "$here/demo-env.sh"
fleet="${DEMO_FLEET:-fleet.demo.yml}"
case "$fleet" in (*/*|'') echo "DEMO_FLEET=$fleet: a file name beside up.sh" >&2; exit 2;; esac
[ -f "$here/$fleet" ] || { echo "DEMO_FLEET=$fleet: no such file in $here" >&2; exit 2; }

"$here/down.sh" >/dev/null
docker build -q -t "$image" --build-context pins="$lb/../deploy/images" --build-context standalone="$lb/../deploy/standalone" "$lb" >/dev/null
docker volume create --label "$label" --label "$ilabel" "$vol" >/dev/null
docker volume create --label "$label" --label "$ilabel" "$fvol" >/dev/null

# THE TELEMETRY KEY: the gateway verifies every datagram's HMAC under LB_HW_SECRET (fleet_telemetry/signing.py), and the
# demo sender signs with the same value. A fresh random one per up: nothing to keep, nothing committed.
hw_secret="$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
run() { docker run -d --label "$label" --label "$ilabel" "$@" >/dev/null; }
side="--network container:$lbname"
code="-v $here:/demo:ro"

docker run --rm --label "$label" --label "$ilabel" -v "$vol":/data -e DEMO_SEED="${DEMO_SEED:-audit}" $code "$image" \
  python -I /demo/seed.py /data
# The demo fleet, copied into the instance's own fleet directory: a drag in the panel writes and backs up there, like
# production — the committed file beside this script is never written.
docker run --rm --label "$label" --label "$ilabel" -v "$fvol":/fleet $code "$image" cp "/demo/$fleet" /fleet/fleet.yml
hub_env=()
stand_env=()
stand="${DEMO_STAND:-}"
case "$stand" in ('') ;; (boxes)
  # SIMULATED BOXES: the gateway's ssh plays a recipe node's pass on them (ssh-stand-in, stand.py: every image asked
  # for is held) and engine.py serves what they start.
  stand_env=(-e DEMO_BOXES_DIR=/data/demo-boxes);;
(*) echo "DEMO_STAND=$stand: boxes, or unset" >&2; exit 2;;
esac
if [ "${DEMO_HUB:-}" = 1 ]; then
  model="${DEMO_HUB_MODEL:-glm-5.3-flash-nvfp4}"
  read -r hub_repo hub_rev < <(docker run --rm "$image" python -I -c "import sys; sys.path.insert(0, '/app')
from vllm_lb.catalog import library_sources
s = library_sources()['$model'].weights; print(s.repo, s.revision)")
  docker run --rm --label "$label" --label "$ilabel" -v "$vol":/data "$image" python -I -c "import json, os, sys
sys.path.insert(0, '/app')
from vllm_lb.images import images
tags = {e.image: {'id': 'sha256:' + 'd' * 64, 'bytes': 21000000000} for m in images().values() for e in m.entries}
os.makedirs('/data/inventory', exist_ok=True); os.makedirs('/data/download', exist_ok=True)
for box in ('box-a', 'box-b'):
    json.dump({'box': box, 'images': tags}, open(f'/data/inventory/{box}.json', 'w'))"
  hub_env=(-e MODELS_DIR=/data/download -e HF_ENDPOINT=http://127.0.0.1:8200)
fi
run --name "$lbname" -p "127.0.0.1:$port:8010" -v "$vol":/data -v "$fvol":/etc/vllm-lb "${hub_env[@]}" "${stand_env[@]}" $code \
  -e LB_FLEET=/etc/vllm-lb/fleet.yml -e LB_RECIPES_ROOT=/app/vllm_lb/library/recipes -e LB_FLEET_BACKUPS_KEEP=20 -e MODELS_SEARCH_DIRS=/mnt/models -e LB_ALLOWED_HOSTS="127.0.0.1:$port,localhost:$port" -e LB_LISTEN=0.0.0.0:8010 -e LB_ENDPOINT_PORTS=8020-8029 -e LB_ENDPOINT_BIND=127.0.0.1 -e LB_ENDPOINT_URLS=loopback=http://127.0.0.1 -e LB_METRICS=1 -e LB_SEARCH_URL= \
  -v "$here/ssh-stand-in":/usr/local/bin/ssh:ro \
  -e LB_ALERT_WEBHOOK_URL=http://127.0.0.1:8080/hook -e LB_HW_TIERS_FILE=/data/hw-tiers.json -e LB_HW_SECRET="$hw_secret" \
  "$image"
# THE SENDER FIRST: box setup checks each box's telemetry at the gateway's boot and again only minutes later (box_setup
# recheck_s), so the boxes' datagrams must already be arriving when it does.
run --name "demo-sender-$id" $side -v "$vol":/data -e DEMO_LB_HOST=127.0.0.1 -e DEMO_LB_HW_PORT=48291 \
  -e DEMO_INPUTS=/data/inputs.json -e DEMO_HW_SECRET="$hw_secret" "${stand_env[@]}" -e DEMO_SENDER="${DEMO_SENDER:-audit}" -e DEMO_FLEET_FILE="/demo/$fleet" \
  $code "$image" python -I /demo/sender.py
run --name "demo-alerts-$id" $side -e DEMO_ALERTS="$([ "$stand" = boxes ] && echo accept || echo refuse)" $code "$image" \
  python -I /demo/alert_sink.py
[ "${DEMO_HUB:-}" = 1 ] && run --name "demo-hub-$id" $side $code "$image" python -I /demo/fake_hub.py 8200 "$hub_repo" "$hub_rev"
run --name "demo-engine-$id" $side -v "$vol":/data "${stand_env[@]}" -e DEMO_ENGINE_DOWN_AFTER_S="${DEMO_ENGINE_DOWN_AFTER_S:-45}" $code "$image" \
  python -I /demo/engine.py
# CLIENTS: DEMO_TRAFFIC=<n> keeps n requests in flight through the gateway (traffic.py), streamed by the stand's engines.
[ -n "${DEMO_TRAFFIC:-}" ] && run --name "demo-traffic-$id" $side -e DEMO_TRAFFIC="$DEMO_TRAFFIC" $code "$image" \
  python -I /demo/traffic.py

for _ in $(seq 60); do
  if curl -fsS "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; then
    # One power.action through the real route, as fleet-power posts it (power/fleet_power/app.py `_notify`).
    curl -fsS -X POST -H 'Content-Type: application/json' "http://127.0.0.1:$port/lb/events" \
      -d '{"kind":"power.action","subject":"box-d","summary":"clock box-d: ok by admin","action":"clock","result":"ok","user":"admin","dry_run":false,"rc":0}' >/dev/null
    echo "demo $id up: http://127.0.0.1:$port/ · volume $vol"
    exit 0
  fi
  sleep 1
done
echo "$lbname did not answer /healthz in 60 s:" >&2
docker logs --tail 40 "$lbname" >&2
exit 1
