#!/bin/sh
# `tensorfold` in the qwen4nv12 image: `tensorfold serve <checkpoint> ...` serves the checkpoint with its
# tokenizer-compat/ folder laid over its root; every other command goes to the engine unchanged.
#
# WHY: Qwen4's checkpoints ship their tokenizer as Python (tokenization_qwen4.py over tiktoken.model) and put the
# Hugging Face tokenizer.json, merges and Jinja chat template in tokenizer-compat/ "for backward compatibility"
# (README-tokenizer.md). The engine reads a tokenizer.json at the folder's root, so the recipe this build comes from
# serves an overlay folder (its oneshot.sh). The checkpoint stays mounted read-only and byte-for-byte its source: the
# overlay is links in the container's own /tmp, made on every start. A checkpoint with no tokenizer-compat/ is refused.
set -eu
[ "${1:-}" = serve ] || exec tensorfold-native "$@"
src=${2:?serve needs the checkpoint folder}
shift 2
[ -d "$src/tokenizer-compat" ] || {
  echo "qwen4nv12: $src has no tokenizer-compat/ folder: this image serves Qwen4 checkpoints, which ship one" >&2
  exit 1
}
dir=/tmp/tensorfold-serve
rm -rf "$dir" && mkdir "$dir"
for f in "$src"/*; do
  [ "$(basename "$f")" = tokenizer-compat ] || ln -s "$f" "$dir/$(basename "$f")"
done
for f in "$src"/tokenizer-compat/*; do ln -sf "$f" "$dir/$(basename "$f")"; done
exec tensorfold-native serve "$dir" "$@"
