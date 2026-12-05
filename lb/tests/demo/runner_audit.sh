#!/usr/bin/env bash
# THE RECIPE RUNNER'S UX AUDIT: Playwright (pinned 1.65.0, in its own image) against the running demo, joined to demo-lb's
# network namespace (AUDIT_URL: the LB's own port inside it, as up.sh publishes it), at 390 and 1440 px, light and dark. The demo runs the runner's fleet (the board's, plus recipe servers and a broker lane):
#
#   DEMO_FLEET=fleet.runner.demo.yml lb/tests/demo/up.sh && AUDIT_URL=http://127.0.0.1:8010/ lb/tests/demo/runner_audit.sh <screenshot dir> ; lb/tests/demo/down.sh
#
# Same DEMO_PORT / DEMO_ID as up.sh (demo-env.sh). The playwright package is installed once into the instance's labelled
# volume (down.sh removes it with the rest). Exits with runner_audit.mjs's status: 1 when any row fails. It WRITES to the
# demo (a refused Start, nothing kept): run it on a fresh up.sh.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:?usage: runner_audit.sh <screenshot dir>}"
: "${AUDIT_URL:?set AUDIT_URL — the gateway as the browser in the demo-lb network namespace reaches it (the LB port there, as up.sh publishes it: http://127.0.0.1:8010/)}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
img=mcr.microsoft.com/playwright:v1.65.0-noble
. "$here/demo-env.sh"
docker volume create --label "$label" --label "$ilabel" "$pwvol" >/dev/null
docker run --rm --label "$label" --label "$ilabel" -v "$pwvol":/pw -w /pw "$img" \
  sh -c '[ -d node_modules/playwright ] || { npm init -y >/dev/null && npm install --no-audit --no-fund playwright@1.65.0 >/dev/null; }'
docker run --rm --label "$label" --label "$ilabel" --network "container:$lbname" -v "$pwvol":/pw:ro \
  -v "$here":/demo:ro -v "$out":/out -e AUDIT_URL "$img" node /demo/runner_audit.mjs /out
