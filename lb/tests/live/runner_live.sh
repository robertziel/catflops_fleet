#!/usr/bin/env bash
# THE RECIPE RUNNER ON A REAL GATEWAY: runner_live.mjs (Playwright, pinned 1.65.0, in its own image) on this host's network
# against a running gateway and real boxes. It STARTS AND DELETES SERVERS: run it with the boxes idle and a supervisor.
#
#   RUNNER_URL=… RUNNER_LB=… RUNNER_RECIPE=… RUNNER_BOX_1=… RUNNER_BOX_2=… RUNNER_MODEL=… lb/tests/live/runner_live.sh <screenshot dir>
#
# A deployment that keeps its second box image-free (the operator's decision of 2026-12-04: one-box recipes only) runs
# it with RUNNER_BOX_2_HOLD="operator 2026-12-04: keep the second box image-free; one-box recipes only": A6/A7 then print
# NOT RUN with that reason, and "+" stays covered by tests/demo/runner_audit.sh.
#
# Every RUNNER_* is required (runner_live.mjs says what each is) but RUNNER_BOX_2_HOLD, the operator's reason to leave
# BOX_2 out (A6/A7 then print NOT RUN), and RUNNER_ALLOW_DOWNLOAD=yes (a checkpoint download step may run); a missing
# required one is refused here by name. Exits with the
# script's status: 0 all pass, 1 any failure, 2 the preflight refused (a build or download step, work in flight). The
# playwright package is installed once into the volume fleet-runner-live-pw (`docker volume rm` it when done).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:?usage: runner_live.sh <screenshot dir>}"
: "${RUNNER_URL:?set RUNNER_URL — the gateway, as this host reaches it}"
: "${RUNNER_LB:?set RUNNER_LB — the load balancer the servers answer on}"
: "${RUNNER_RECIPE:?set RUNNER_RECIPE — a recipe id with a one-box target that fits on both boxes}"
: "${RUNNER_BOX_1:?set RUNNER_BOX_1 — the box + Run recipe starts on}"
: "${RUNNER_BOX_2:?set RUNNER_BOX_2 — the box + adds}"
: "${RUNNER_MODEL:?set RUNNER_MODEL — the model name a client sends for the recipe}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
img=mcr.microsoft.com/playwright:v1.65.0-noble
vol=fleet-runner-live-pw
docker volume create "$vol" >/dev/null
docker run --rm -v "$vol":/pw -w /pw "$img" \
  sh -c '[ -d node_modules/playwright ] || { npm init -y >/dev/null && npm install --no-audit --no-fund playwright@1.65.0 >/dev/null; }'
exec docker run --rm --network host -v "$vol":/pw:ro -v "$here":/live:ro -v "$out":/out \
  -e RUNNER_URL -e RUNNER_LB -e RUNNER_RECIPE -e RUNNER_BOX_1 -e RUNNER_BOX_2 -e RUNNER_MODEL -e RUNNER_BOX_2_HOLD -e RUNNER_ALLOW_DOWNLOAD \
  "$img" node /live/runner_live.mjs /out
