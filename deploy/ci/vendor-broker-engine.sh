#!/bin/bash
# deploy/ci/vendor-broker-engine.sh <broker_parrot checkout> <commit>
#
# WHY: the lb suite's LB_BROKER_ENABLED=1 tests import broker_parrot's engine (`queue_workflows`) from
# /opt/broker_parrot. CI runs them against THIS checked-in copy (lb/tests/vendor/broker_parrot), so the gate needs no
# network fetch and the repository names no remote (operator 2026-12-05: hardcode the engine, never fetch it in CI).
# Copies only what the lb imports — the engine modules and both migration folders — at one commit, and records the
# commit in lb/tests/vendor/VENDOR.md. Never edit the copy: change broker_parrot and re-run this.
set -euo pipefail
src="${1:?usage: deploy/ci/vendor-broker-engine.sh <broker_parrot checkout> <commit>}"
sha="${2:?usage: deploy/ci/vendor-broker-engine.sh <broker_parrot checkout> <commit>}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
dst="${root}/lb/tests/vendor/broker_parrot"
full="$(git -C "${src}" rev-parse --verify "${sha}^{commit}")"
modules=(__init__ config db dialect envcompat model_catalog node_queue refs run_store worker_control)
paths=()
for m in "${modules[@]}"; do paths+=("queue_workflows/${m}.py"); done
paths+=(queue_workflows/migrations queue_workflows/migrations_sqlite)
rm -rf "${dst}"
mkdir -p "${dst}"
git -C "${src}" archive "${full}" -- "${paths[@]}" | tar -x -C "${dst}"
git -C "${src}" show "${full}:LICENSE" > "${dst}/LICENSE"
sed -i -E "s/^(\| \`queue_workflows\` \|.*\| \`)[0-9a-f]{40}(\` \|)$/\1${full}\2/" "${root}/lb/tests/vendor/VENDOR.md"
grep -q "${full}" "${root}/lb/tests/vendor/VENDOR.md" || { echo "vendor-broker-parrot: VENDOR.md names no pin row" >&2; exit 1; }
echo "vendored queue_workflows at ${full} into ${dst}"
