# syntax=docker/dockerfile:1.7
# THE RECIPE IMAGE (catflops_fleet docs/design/recipes.md "A recipe directory"): a thin layer FROM the engine build
# image one of this recipe's targets runs, carrying the recipe's own files and its labels — nothing else.
#   * No weights: they sit on the box's model drive (EDGE_MODELS_DIR, mounted at /models by compose/node.yml), one
#     copy every box that sees the drive shares.
#   * No engine steps: the engine is built once per engine × accelerator by catflops_fleet's deploy/images/<engine>/,
#     and this layer only names it (ENGINE_IMAGE) — never a second engine Dockerfile.
#   * COPY and LABEL only: nothing runs inside the engine image, so it builds for another CPU (an arm64 engine image
#     on an amd64 builder) with no emulation.
# Every build argument is required (`:?`): an unset one fails the build naming it, never an empty label. README.md
# "Build the image" spells the command out per target (a standalone's targets/<target>.env carries the same values).
# This file is byte-equal in every recipe that names an engine build (tests/check.sh holds it).
ARG ENGINE_IMAGE
FROM ${ENGINE_IMAGE:?}
ARG ENGINE_IMAGE
ARG RECIPE_ID
ARG RECIPE_TARGET
ARG RECIPE_BUILD
LABEL catflops.recipe.id="${RECIPE_ID:?}" \
      catflops.recipe.target="${RECIPE_TARGET:?}" \
      catflops.recipe.build="${RECIPE_BUILD:?}" \
      catflops.recipe.engine_image="${ENGINE_IMAGE:?}" \
      org.opencontainers.image.title="${RECIPE_ID:?}" \
      org.opencontainers.image.base.name="${ENGINE_IMAGE:?}"
COPY recipe.yml README.md NOTICE LICENSE CHANGELOG.md /recipe/
