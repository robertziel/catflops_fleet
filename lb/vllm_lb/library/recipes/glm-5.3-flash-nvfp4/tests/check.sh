#!/bin/sh
# THE RECIPE'S OWN CHECK (catflops_fleet docs/design/recipes.md "A recipe directory"): the gateway's validator, run
# from the gateway's image — the one implementation, never a copy here. It reads this directory as a recipes root of
# one and refuses, naming the file: a recipe.yml the library check refuses (schema, build, image matrix, settings), a
# missing or unknown file of the standard set, or a generated file (README.md, NOTICE, Dockerfile, .env.example,
# compose/, targets/, tests/) that differs from what `python -m vllm_lb.recipe_dirs render` writes.
#   FLEET_LB_IMAGE  the catflops_fleet gateway image (fleet-lb) whose library the recipe is checked against. Required.
set -eu
: "${FLEET_LB_IMAGE:?set FLEET_LB_IMAGE: the catflops_fleet gateway image this recipe is checked against}"
here=$(cd "$(dirname "$0")/.." && pwd)
id=$(sed -n 's/^model: *//p' "$here/recipe.yml")
[ -n "$id" ] || { echo "tests/check.sh: $here/recipe.yml names no model" >&2; exit 1; }
# The id becomes a path in its own -v argument: held to the library's model-id pattern (catalog._ID,
# [a-z0-9][a-z0-9._-]{0,63}) before use — a `..`, a `:` or a space never reaches docker.
case $id in
    [!a-z0-9]* | *[!a-z0-9._-]*) bad=1 ;;
    *) bad=0 ;;
esac
[ "$bad" = 0 ] && [ "${#id}" -le 64 ] \
    || { echo "tests/check.sh: $here/recipe.yml: model '$id' is not a model id ([a-z0-9][a-z0-9._-]{0,63})" >&2; exit 1; }
exec docker run --rm -v "$here:/recipes/$id:ro" "$FLEET_LB_IMAGE" python -m vllm_lb.recipe_dirs check /recipes
