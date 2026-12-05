#!/usr/bin/env bash
# THE FLEET BOARD'S UX AUDIT: Playwright (pinned 1.65.0, in its own image) against the running demo, joined to demo-lb's
# network namespace. The demo must run the board's fleet (an ssh pair, two nodes on one box, two load balancers):
#
#   DEMO_FLEET=fleet.board.demo.yml lb/tests/demo/up.sh && lb/tests/demo/board_audit.sh <screenshot dir> ; lb/tests/demo/down.sh
#
# Same DEMO_PORT / DEMO_ID as up.sh (demo-env.sh). The playwright package is installed once into the instance's labelled
# volume fleet-demo-pw-<id> (down.sh removes it with the rest). Exits with board_audit.mjs's status: 1 when any row fails.
# It WRITES to the demo (a Remove undone, two boxes' folders): run it on a fresh up.sh.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:?usage: board_audit.sh <screenshot dir>}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
img=mcr.microsoft.com/playwright:v1.65.0-noble
. "$here/demo-env.sh"
docker volume create --label "$label" --label "$ilabel" "$pwvol" >/dev/null
docker run --rm --label "$label" --label "$ilabel" -v "$pwvol":/pw -w /pw "$img" \
  sh -c '[ -d node_modules/playwright ] || { npm init -y >/dev/null && npm install --no-audit --no-fund playwright@1.65.0 >/dev/null; }'
docker run --rm --label "$label" --label "$ilabel" --network "container:$lbname" -v "$pwvol":/pw:ro \
  -v "$here":/demo:ro -v "$out":/out "$img" node /demo/board_audit.mjs /out
