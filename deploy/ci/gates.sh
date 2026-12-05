#!/usr/bin/env bash
# The CI gates: every suite CLAUDE.md lists, each in its own throwaway container, runnable anywhere Docker is.
#
#   deploy/ci/gates.sh <gate>      gate = lb | lb-broker | power | usage-mcp | deploy | browser
#   deploy/ci/gates.sh all         every gate, in order; exits non-zero when any one fails
#
# WHY no bind mount: a CI agent that drives the host's Docker daemon through its socket (a Jenkins container
# with /var/run/docker.sock) sees a workspace path the daemon cannot see, so `-v "$PWD":/app` would mount an
# empty directory. Each suite gets its files as a tar on stdin instead — the files git tracks plus new ones it
# does not ignore, so a developer's gitignored .env or fleet.yml never leaves the checkout. A service suite runs
# in that service's image (its toolchain) with the service directory unpacked over /app, which is what the
# documented `-v "$PWD":/app` run sees. Nothing here writes the checkout.
#
# CI_CPUS caps each test container (a CI box usually serves something else too); unset = no cap.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TAG="${CI_TAG:-ci-$$}"
CPUS=()
[[ -n "${CI_CPUS:-}" ]] && CPUS=(--cpus "${CI_CPUS}")

die() { echo "gates.sh: $*" >&2; exit 2; }

# THE BROKER ENGINE — a checked-in copy, never fetched (operator 2026-12-05): lb/tests/vendor/broker_parrot holds
# broker_parrot's engine (`queue_workflows`) at the commit lb/tests/vendor/VENDOR.md pins. The lb suite's
# LB_BROKER_ENABLED=1 tests import it from /opt/broker_parrot and skip without it, so this gate mounts the copy there.
# To bump: deploy/ci/vendor-broker-engine.sh <broker_parrot checkout> <commit>, run `deploy/ci/gates.sh lb-broker`, and
# commit the bump on its own (`ci: bump broker_parrot engine to <sha7>`).
BROKER_ENGINE="lb/tests/vendor/broker_parrot"

# <path>: a tar of the path's files, relative to it — tracked plus untracked-but-not-ignored.
pack() {
  git -C "${ROOT}/$1" ls-files -z --cached --others --exclude-standard \
    | tar -C "${ROOT}/$1" -c --null -T -
}

# <image>: build the lb image as lb/docker-compose.yml does — with the `pins` build context (deploy/images), which the
# Dockerfile copies to /deploy/images for recipes.unlit, and `standalone` (deploy/standalone), copied to
# /deploy/standalone for node_remote (a one-box recipe server's files). A build without either fails, so every lb build
# goes through here.
lb_build() {
  docker build -q -t "$1" --build-context pins="${ROOT}/deploy/images" --build-context standalone="${ROOT}/deploy/standalone" "${ROOT}/lb" >/dev/null
}

# <service dir> <image name>: build the service image, run its pytest over the unpacked directory, remove the image.
service_gate() {
  local dir="$1" image="$2:${TAG}" rc=0
  if [[ ${dir} == lb ]]; then lb_build "${image}"; else docker build -q -t "${image}" "${ROOT}/${dir}" >/dev/null; fi
  pack "${dir}" | docker run --rm -i "${CPUS[@]}" --user 0 -w /app "${image}" \
    sh -c 'tar -x && python -m pytest -p no:cacheprovider -rfE' || rc=$?
  docker rmi -f "${image}" >/dev/null || true
  return "${rc}"
}

# The lb suite WITH broker_parrot's engine at /opt/broker_parrot, read-only — the run CLAUDE.md documents with
# `-v /path/to/broker_parrot:/opt/broker_parrot:ro`. The plain lb gate runs the suite without it (the opt-in world,
# tests/test_broker_off.py), where every broker test skips; this gate is the one that runs them.
#
# The WHOLE suite, not a selection: a selection is a second list of "broker tests" that a new broker test is missing
# from; the suite is ~5 min serial, ~1 min on CI_CPUS=8, far inside the pipeline's 45 min.
#
# NO SILENT SKIP. A missing copy fails the gate. The engine must import before pytest starts, and the run fails if any
# test still skipped with conftest's NO_ENGINE reason. No bind mount (see the header): the copy goes into a throwaway
# volume, mounted :ro.
broker_gate() {
  local image="vllm-lb-broker-ci:${TAG}" volume="vllm-lb-broker-ci-${TAG}" out rc=0
  out="$(mktemp)"
  broker_run "${image}" "${volume}" "${out}" || rc=$?
  rm -f "${out}"
  docker volume rm -f "${volume}" >/dev/null 2>&1 || true
  docker rmi -f "${image}" >/dev/null 2>&1 || true
  return "${rc}"
}

# <image> <volume> <log file>: fill the volume with the engine copy, run the suite; broker_gate cleans up.
broker_run() {
  local image="$1" volume="$2" out="$3" rc=0
  [[ -f "${ROOT}/${BROKER_ENGINE}/queue_workflows/__init__.py" ]] \
    || { echo "gates.sh: lb-broker: no engine copy at ${BROKER_ENGINE} (deploy/ci/vendor-broker-engine.sh)" >&2; return 1; }
  echo "-- broker_parrot engine from ${BROKER_ENGINE} ($(grep -oE '[0-9a-f]{40}' "${ROOT}/lb/tests/vendor/VENDOR.md"))"
  lb_build "${image}"
  docker volume create "${volume}" >/dev/null
  pack "${BROKER_ENGINE}" | docker run --rm -i --user 0 -v "${volume}:/dst" --entrypoint tar "${image}" -x -C /dst
  pack lb | docker run --rm -i "${CPUS[@]}" --user 0 -w /app -v "${volume}:/opt/broker_parrot:ro" "${image}" sh -c \
    'tar -x && python -c "import queue_workflows; print(\"broker engine:\", queue_workflows.__file__)" && python -m pytest -p no:cacheprovider -rfEs' \
    | tee "${out}" || rc=$?
  if grep -q "queue_workflows) is not importable" "${out}"; then
    echo "gates.sh: lb-broker: tests skipped for want of the broker engine (conftest NO_ENGINE): this gate exists to run them" >&2
    rc=1
  fi
  return "${rc}"
}

# <image> <command>: the whole checkout unpacked to /repo, then the command.
tar_gate() {
  local image="$1" cmd="$2"
  pack . | docker run --rm -i "${CPUS[@]}" "${image}" sh -c "mkdir -p /repo && cd /repo && tar -x && ${cmd}"
}

# <image> [docker run args…]: the deploy suite over the whole checkout in <image>, with WHAT GIT TRACKS handed in — the
# checkout arrives as a tar with no .git and neither image has git, and one test asks exactly that (no real deployment
# file is tracked). The list rides in the same stream as a second archive (`tar -i` reads both) and is moved out of
# the tree before the suite runs; CI_TRACKED_FILES names it, so the test runs instead of skipping.
deploy_run() {
  local image="$1" list rc=0
  shift
  list="$(mktemp -d)"
  git -C "${ROOT}" ls-files > "${list}/.ci-tracked-files"
  { pack .; tar -C "${list}" -c .ci-tracked-files; } \
    | docker run --rm -i "${CPUS[@]}" -e CI_TRACKED_FILES=/ci-tracked-files "$@" "${image}" sh -c \
      "mkdir -p /repo && cd /repo && tar -x -i && mv .ci-tracked-files /ci-tracked-files && python -m unittest discover -s deploy/tests" \
    || rc=$?
  rm -rf "${list}"
  return "${rc}"
}

# THE STANDALONE CONTEXT LETS IN ONLY WHAT A NODE IS SENT (deploy/standalone/.dockerignore: an allowlist of
# node_remote.BUNDLE), proven on a real build of the lb image: a copy of deploy/standalone with a file of every credential
# pattern the root .gitignore keeps out, as the `standalone` context; each must be missing from /deploy/standalone in
# the image, and up.sh there. A file a deployment keeps beside the node's files never becomes a layer.
standalone_probe() {
  local image="vllm-lb-probe-ci:${TAG}" ctx rc=0 found
  local PLANTED=(id_probe secrets/probe_token vllm-mfu/sub/id_deep probe.db probe.env .env .env.edge probe.key probe.pem)
  ctx=$(mktemp -d)
  pack deploy/standalone | tar -C "${ctx}" -x
  mkdir -p "${ctx}/secrets" "${ctx}/vllm-mfu/sub"
  for f in "${PLANTED[@]}"; do echo planted >"${ctx}/${f}"; done
  docker build -q -t "${image}" --build-context pins="${ROOT}/deploy/images" --build-context standalone="${ctx}" "${ROOT}/lb" >/dev/null || rc=$?
  if [[ ${rc} -eq 0 ]]; then
    found=$(docker run --rm -w /deploy/standalone "${image}" sh -c 'test -f up.sh && echo up.sh; for f in "$@"; do test -e "$f" && echo "LEAKED $f"; done; true' _ "${PLANTED[@]}") || rc=$?
    echo "${found}" | grep LEAKED >&2 && rc=1
    [[ ${found} == up.sh* ]] || { echo "standalone_probe: no up.sh in /deploy/standalone" >&2; rc=1; }
    [[ ${rc} -eq 0 ]] && echo "standalone_probe: ${#PLANTED[@]} planted secrets, none in the image"
  fi
  docker rmi -f "${image}" >/dev/null 2>&1 || true
  rm -rf "${ctx}"
  return "${rc}"
}

# The deploy suite, TWICE: in python:3.12-slim (no PyYAML — the world the setup renderer must run in; the tests of
# the LB's own loader skip there) and in the lb image (PyYAML — those tests run; the no-PyYAML ones skip). Each run
# skips only what the other runs, so the gate as a whole skips nothing of the suite.
deploy_gate() {
  local image="vllm-lb-deploy-ci:${TAG}" rc=0
  echo "-- deploy/tests in python:3.12-slim (no PyYAML)"
  deploy_run python:3.12-slim || rc=$?
  echo "-- deploy/tests in the lb image (PyYAML)"
  lb_build "${image}"
  deploy_run "${image}" --user 0 || rc=$?
  docker rmi -f "${image}" >/dev/null || true
  standalone_probe || rc=$?
  return "${rc}"
}

gate() {
  case "$1" in
    lb)        service_gate lb vllm-lb-ci ;;
    lb-broker) broker_gate ;;
    power)     service_gate power vllm-power-ci ;;
    usage-mcp) service_gate usage-mcp vllm-usage-mcp-ci ;;
    deploy)    deploy_gate ;;
    browser)   tar_gate node:22-slim 'cd lb && fail=0; n=0; for f in tests/*.node.js; do n=$((n+1)); node "$f" >/tmp/out 2>&1 || { fail=$((fail+1)); echo "FAIL $f"; cat /tmp/out; }; done; echo "$((n-fail))/$n browser files passed"; [ "$fail" -eq 0 ]' ;;
    *)         die "unknown gate '$1' (lb | lb-broker | power | usage-mcp | deploy | browser | all)" ;;
  esac
}

[[ $# -eq 1 ]] || die "usage: gates.sh <lb | lb-broker | power | usage-mcp | deploy | browser | all>"
if [[ "$1" == all ]]; then
  failed=()
  for g in lb lb-broker power usage-mcp deploy browser; do
    echo "== ${g}"
    gate "${g}" || failed+=("${g}")
  done
  [[ ${#failed[@]} -eq 0 ]] || { echo "failed: ${failed[*]}" >&2; exit 1; }
else
  gate "$1"
fi
