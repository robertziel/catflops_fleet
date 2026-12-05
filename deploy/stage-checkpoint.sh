#!/usr/bin/env bash
# Fetch a library model's pinned checkpoint and stage it into a box's store BY HAND — the same fetcher, the same folder
# and the same checks the gateway uses when a dropped recipe's model is on no box (lb/vllm_lb/provision.py). ONE script
# for every checkpoint: WHICH checkpoint is the model's own source in lb/vllm_lb/library/models.json (`sources.<role>`:
# repo, 40-hex revision, gated), never a pin restated in a wrapper (operator 2026-10-20: "keep code DRY").
#
#   deploy/stage-checkpoint.sh fetch <model-id> <role>                 download into MODELS_DIR, verified file by file
#   deploy/stage-checkpoint.sh stage <model-id> <role> <ssh> <store>   send it over ssh into a box's store, verified again
#   deploy/stage-checkpoint.sh check <model-id> <role> <ssh> <store>   is it whole there (sizes only; changes nothing)
#
#   <role>   weights | draft | variants.<name> — the row's `sources` key
#   <ssh>    how this host reaches the box (user@host); <store> that box's boxes.<b>.storage.models, as IT sees it
#
# WHERE IT GOES — the STANDARD LAYOUT, `<root>/hub/models--<org>--<name>/snapshots/<rev>`, under MODELS_DIR (lb/.env:
# the download disk; deploy/models-env.sh) and under the box's store. A box whose store is the same drive as another's
# sees the copy already. `stage` streams the download's BYTES to the box over ssh (fetch-checkpoint push → receive):
# no box mounts the download disk. `stage` runs python3 >= 3.8 on THIS host (fetch-checkpoint push) and on the box.
# THE TOKEN — a gated source needs HF_TOKEN_FILE set to a file holding a Hugging Face read token (read, never printed).
# lb/cluster/fetch-checkpoint does the work: a .partial renamed only once every file matched the revision's manifest,
# a cut download resumed, the copy onto a box streamed over ssh and checked file by file there.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$HERE/.." && pwd)
FETCH="$REPO_ROOT/lb/cluster/fetch-checkpoint"
MODELS_JSON="$REPO_ROOT/lb/vllm_lb/library/models.json"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=8)
#: The one hub a library source may name today, and its address (lb/vllm_lb/provision.py HUB_URLS).
HUB_URL=${HF_ENDPOINT:-https://huggingface.co}

usage() { sed -n '2,13p' "$0"; exit 2; }
verb=${1:-}; model=${2:-}; role=${3:-}
[[ $verb =~ ^(fetch|stage|check)$ && -n $model && -n $role ]] || usage
[[ $model =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "<model-id> must be a library id, not '$model'" >&2; exit 2; }
[[ $role =~ ^(weights|draft|variants\.[a-z]+)$ ]] || { echo "<role> must be weights, draft or variants.<name>, not '$role'" >&2; exit 2; }

# The row's source for <role>: "<repo> <revision> <gated> <hub path>", or a refusal naming the row and the role.
read -r REPO REV GATED REL < <(python3 -I - "$MODELS_JSON" "$model" "$role" <<'PY'
import json, re, sys
path, mid, role = sys.argv[1:]
rows = {m.get("id"): m for m in json.load(open(path, encoding="utf-8"))["models"]}
if mid not in rows:
    sys.exit(f"no model {mid!r} in library/models.json")
src = rows[mid].get("sources") or {}
for part in role.split("."):
    src = (src or {}).get(part)
if not isinstance(src, dict):
    note = (rows[mid].get("sources") or {}).get("notes", {}).get(role, "")
    sys.exit(f"library/models.json: {mid}: sources.{role} names no source" + (f" ({note})" if note else ""))
if not re.fullmatch(r"[0-9a-f]{40}", src.get("revision", "")):
    sys.exit(f"library/models.json: {mid}: sources.{role}.revision is not a 40-hex commit")
org, name = src["repo"].split("/")
print(src["repo"], src["revision"], "1" if src.get("gated") else "0", f"hub/models--{org}--{name}/snapshots/{src['revision']}")
PY
) || exit 2

case $verb in
  fetch)
    # shellcheck source=/dev/null
    . "$HERE/models-env.sh"
    args=(fetch --repo "$REPO" --revision "$REV" --dest "$MODELS_DIR/$REL" --endpoint "$HUB_URL")
    [[ $GATED == 1 ]] && args+=(--gated)
    exec python3 -I "$FETCH" "${args[@]}" ;;
  stage|check)
    box=${4:-}; store=${5:-}
    [[ -n $box && -n $store ]] || usage
    q() { [[ $1 == "~/"* ]] && printf '"$HOME"%q' "${1#\~}" || printf '%q' "$1"; }
    if [[ $verb == stage ]]; then
      # shellcheck source=/dev/null
      . "$HERE/models-env.sh"
      # push dials "${SSH[@]}" -- <box> itself and adds the box's command (its own ~ left for the box to expand)
      exec python3 -I "$FETCH" push --src "$MODELS_DIR/$REL" --dest "$store/$REL" --repo "$REPO" --revision "$REV" \
        -- "${SSH[@]}" -- "$box"
    fi
    # shellcheck disable=SC2029
    exec "${SSH[@]}" "$box" "python3 -I - verify $(q "$store/$REL") --sizes" < "$FETCH" ;;
esac
