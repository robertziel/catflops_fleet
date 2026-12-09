#!/bin/sh
# AGAINST A RUNNING STANDALONE of this recipe (README.md "Run it standalone"): its server answers /v1/models and lists
# the served name its target file states, and its /metrics (+ /health) give the gateway's panel every figure a server
# of its kind must give (catflops_fleet docs/design/recipes.md "Inference stats": `python -m vllm_lb.stats_check`, run
# from the gateway's image — the one parser, never a copy here). Exit 0 only when both hold.
#   RECIPE_URL      the node's base URL, http://<box>:<EDGE_NODE_PUBLISH's port>. Required.
#   RECIPE_TARGET   the target it was started with (a targets/<target>.env). Required.
#   FLEET_LB_IMAGE  the catflops_fleet gateway image whose parser reads the stats. Required.
set -eu
: "${RECIPE_URL:?set RECIPE_URL: the running node's base URL}"
: "${RECIPE_TARGET:?set RECIPE_TARGET: the target it was started with (targets/<target>.env)}"
: "${FLEET_LB_IMAGE:?set FLEET_LB_IMAGE: the catflops_fleet gateway image whose parser reads the stats}"
here=$(cd "$(dirname "$0")/.." && pwd)
file="$here/targets/$RECIPE_TARGET.env"
[ -f "$file" ] || { echo "tests/smoke.sh: no $file" >&2; exit 1; }
name=$(sed -n 's/^EDGE_NODE_SERVED_NAME=//p' "$file")
[ -n "$name" ] || { echo "tests/smoke.sh: $file states no EDGE_NODE_SERVED_NAME" >&2; exit 1; }
models=$(curl -fsS --max-time 30 "$RECIPE_URL/v1/models")
printf '%s' "$models" | grep -q "\"$name\"" || { echo "tests/smoke.sh: $RECIPE_URL/v1/models does not list $name: $models" >&2; exit 1; }
echo "tests/smoke.sh: $RECIPE_URL serves $name"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -fsS --max-time 30 "$RECIPE_URL/metrics" > "$work/metrics" \
    || { echo "tests/smoke.sh: $RECIPE_URL/metrics did not answer: the panel would get no stats from it" >&2; exit 1; }
# /health is read by the engines whose figures need it (engine_metrics.HEALTH_READERS); one that has none is no fault
set -- --metrics /work/metrics
if curl -fsS --max-time 30 "$RECIPE_URL/health" > "$work/health" 2>/dev/null; then set -- "$@" --health /work/health; fi
docker run --rm -v "$work:/work:ro" "$FLEET_LB_IMAGE" python -m vllm_lb.stats_check "$@"
