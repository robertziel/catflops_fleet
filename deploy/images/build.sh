#!/usr/bin/env bash
# Build an engine's image for one cell of the image matrix — THE one build script for every engine:
#
#   deploy/images/build.sh <engine> <build> <accelerator> build            # here: docker build --platform <PLATFORM>
#   deploy/images/build.sh <engine> <build> <accelerator> remote <box> …   # on the first box, copied to the rest by id
#   deploy/images/build.sh <engine> <build> <accelerator> ship             # this host's build to BOXES (save | ssh load)
#   deploy/images/build.sh <engine> <build> <accelerator> check            # which of BOXES holds the tag, and its id
#   deploy/images/build.sh <engine> <build> <accelerator> tag              # the tag, as the image matrix names it
#   deploy/images/build.sh <engine> <build> <accelerator> pin              # the pin checked: complete | incomplete: why
#   deploy/images/build.sh <engine> <build> <accelerator> ref              # the pin's git blob id: its store dir name
#   deploy/images/build.sh <engine> <build> <accelerator> store <box> <images>  # box's build saved into its store, once
#
# THE IMAGES STORE (operator 2026-12-03): a box's
# `boxes.<b>.storage.images` in the fleet file, the dir AS THAT BOX SEES IT — two boxes naming one shared drive see one
# store. An image lives there ONCE, at its one standard path (docs/design/recipes.md):
#
#   <images>/<engine>/<build>/<ref>/image.tar    `docker save` of the tag
#   <images>/<engine>/<build>/<ref>/.verified    one JSON line, written LAST: {"kind", "tag", "ref", "id", "bytes"}
#
# where <ref> is the git blob id (40 hex) of the pin file the image is built from: the same pin always lands in the same
# dir, a changed pin in a new one, and nobody has to name it. `store` writes into a `<ref>.partial` dir and renames it
# into place only after `.verified` is written, so a dir at the standard path is always whole; a dir already there is
# left as it is (once). One store writes a dir at a time: the script holds `flock` on `<ref>.lock` for its whole run and
# reads `.verified` only once it holds it — a second job storing into a shared store waits and finds it there, never
# deleting the first one's `.partial` mid-save. A store root that is not there is refused (exit 3) — a missing root is a drive not mounted, and
# writing there would fill the box's own disk. Every box runs the image from its OWN docker (Docker runs nothing from a
# shared dir); the gateway sends each other box the stored archive into its docker (vllm_lb/provision.py `ImageStep`),
# the id held to `.verified`'s.
# BOX_SSH IS THE ssh EVERY ACTION THAT DIALS A BOX RUNS (remote, ship, check, store), the command word by word (no word
# may hold a space): the gateway passes its own (its pinned key and known_hosts, cluster_exec.ssh_argv); an operator by
# hand passes theirs, e.g. BOX_SSH="ssh -o BatchMode=yes -o ConnectTimeout=8". Unset, such an action is refused naming
# it (exit 2) before anything is dialled — never a built-in ssh line standing in for the caller's.
#
# ONE DOCKERFILE PER ENGINE (deploy/images/<engine>/Dockerfile) takes its base as `ARG BASE`; what differs per
# (build × accelerator) — the base pinned by digest, the patches or overlay, the CPU platform — is DATA in the PIN FILE
# deploy/images/<engine>/<build>.<accelerator>.env: KEY=VALUE, one a line, read here line by line and never sourced (a
# pin is not code). PLATFORM (--platform), TARGET (--target: the Dockerfile stage of this build, where the engine has one
# per build) and BASE_ID (the id a locally loaded BASE must have, checked on every box before anything is built) are
# this script's; every other key is handed to docker as a --build-arg, in file order. BASE and PLATFORM are required.
#
# THE PIN STANDARD (deploy/tests/test_image_pins.py drives it on every pin), checked before any action:
#   - every <X>_REPO has an <X>_REF, and every *_REF is a full commit id, 40 lowercase hex (a branch, tag or short sha
#     moves or collides; a *_TAG beside it is a label);
#   - BASE is pinned by registry digest, <name>@sha256:<64 hex> (a name with no registry host is Docker Hub's);
#   - OR the pin states BASE_DIGEST=unknown: BASE is a locally loaded name whose registry digest nobody has supplied,
#     held to BASE_ID (sha256:<64 hex>, its config digest) on every box. That pin is INCOMPLETE — `pin` prints
#     `incomplete: …`, which the LB's recipe check reads as "not available to install yet". The operator can still
#     build it (BASE_ID fixes the exact bits it builds on); nothing places it by itself. The statement beside a digest
#     BASE is refused, and so is a local-name BASE without it: one way to say "unknown", never a silent gap.
#
# NO FALLBACKS: a cell with no pin file has no known base and is refused naming the file it looked for — never the
# nearest accelerator's base. The tag is the LB's image matrix's (lb/vllm_lb/library/images/<engine>.yml, read by
# deploy/images/image-tag.sh with the pin's PLATFORM), so a build lands under exactly the name a Start launches, and a cell
# the matrix lacks is refused before anything runs.
#
# WHERE IT BUILDS: an image whose Dockerfile only COPYs and sets ENV over its base (the vLLM pair stages) builds `here`
# for any platform — no instruction runs. One that RUNs (patches applied, a build gate, a compile) builds `remote`, on a
# box of its platform: the context is streamed over ssh (nothing is staged on the boxes), built ONCE on the first box
# and copied to every other box by `docker save | docker load`, each copy's id checked — a TP pair runs the same bits on
# each rank, and two builds of one tree are not byte-identical. Boxes are ssh aliases, never defaulted.
set -euo pipefail
usage() { echo "usage: $0 <engine> <build> <accelerator> build|remote <box> [<box> ...]|ship|check|tag|pin|ref|store <box> <images>" >&2; sed -n '2,12p' "$0" >&2; exit 2; }
(( $# >= 4 )) || usage
engine=$1 build=$2 accelerator=$3 action=$4
shift 4
case $action in build|remote|ship|check|tag|pin|ref|store) ;; *) usage ;; esac
if [[ $action == remote ]]; then (( $# >= 1 )) || usage; fi
# store: the box and its images dir as THE BOX sees it — absolute, or ~/… under its own home (expanded there).
if [[ $action == store ]]; then
  (( $# == 2 )) && [[ $2 == /* || $2 == '~/'* ]] || usage
fi

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
dir="$here/$engine"
pin_rel="deploy/images/$engine/$build.$accelerator.env"
die() { echo "$*" >&2; exit 1; }
[[ -f $dir/Dockerfile ]] || die "no image recipe for engine $engine (deploy/images/$engine/Dockerfile)"
[[ -f $repo/$pin_rel ]] || die "no pin for $engine build $build on $accelerator: $pin_rel is missing — its base is not known here; add the file (BASE pinned by digest, PLATFORM, the build's patches)"

# THE PIN: plain KEY=VALUE, a value always present, each key once. Anything else (an `export`, a quote-wrapped shell
# line, an empty value) is refused naming the line: a pin that does not read as data is not guessed at.
declare -A pin=() at=()
keys=()
n=0
while IFS= read -r line || [[ -n $line ]]; do
  n=$((n + 1))
  [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
  [[ $line =~ ^([A-Z][A-Z0-9_]*)=([^[:space:]].*)$ ]] || die "$pin_rel line $n is not KEY=VALUE with a value: $line"
  key=${BASH_REMATCH[1]}
  [[ -z ${pin[$key]+set} ]] || die "$pin_rel gives $key twice (line $n)"
  pin[$key]=${BASH_REMATCH[2]}
  at[$key]=$n
  keys+=("$key")
done <"$repo/$pin_rel"
for key in BASE PLATFORM; do
  [[ -n ${pin[$key]+set} ]] || die "$pin_rel has no $key"
done

# The pin standard (the header says why). Each refusal names the line it is about.
bad() { die "$pin_rel line ${at[$1]} $2"; }
HEX64='[0-9a-f]{64}'
for key in "${keys[@]}"; do
  if [[ $key == *_REPO ]]; then
    ref=${key%_REPO}_REF
    [[ -n ${pin[$ref]+set} ]] || bad "$key" "names a tree with no $ref: pin it to a 40-hex commit"
  fi
  if [[ $key == *_REF ]]; then
    [[ ${pin[$key]} =~ ^[0-9a-f]{40}$ ]] || bad "$key" "$key=${pin[$key]} is not a 40-hex commit id"
  fi
done
complete=1
if [[ -n ${pin[BASE_DIGEST]+set} ]]; then
  [[ ${pin[BASE_DIGEST]} == unknown ]] || bad BASE_DIGEST "BASE_DIGEST=${pin[BASE_DIGEST]}: it says only \`unknown\`; a known digest goes in BASE (<name>@sha256:<64 hex>)"
  [[ ! ${pin[BASE]} =~ @sha256: ]] || bad BASE_DIGEST "BASE_DIGEST=unknown beside a digest BASE: drop the statement"
  [[ -n ${pin[BASE_ID]+set} ]] || bad BASE_DIGEST "BASE_DIGEST=unknown needs BASE_ID, the local copy's config digest (sha256:<64 hex>)"
  [[ ${pin[BASE_ID]} =~ ^sha256:$HEX64$ ]] || bad BASE_ID "BASE_ID=${pin[BASE_ID]} is not sha256:<64 hex>"
  complete=0
else
  name=${pin[BASE]%@*}   # a tag is a ':' in the LAST path part; one in the first is a registry port
  [[ ${pin[BASE]} =~ ^[a-z0-9][a-z0-9._:/-]*@sha256:$HEX64$ && ${name##*/} != *:* ]] \
    || bad BASE "BASE=${pin[BASE]} is not pinned by registry digest (<name>@sha256:<64 hex>, no tag); a base with no registry digest yet is stated with BASE_DIGEST=unknown and held to BASE_ID"
fi
# The pin's git blob id (`git hash-object`: sha1 over "blob <size>\0" and the bytes) — the store dir an image built
# from this exact pin lives in. Computed here, so a box needs no git and the gateway no checkout.
REF=$({ printf 'blob %d\0' "$(wc -c <"$repo/$pin_rel")"; cat "$repo/$pin_rel"; } | sha1sum | cut -c1-40)
if [[ $action == ref ]]; then echo "$REF"; exit 0; fi
if [[ $action == pin ]]; then
  if (( complete )); then echo complete; else echo "incomplete: BASE registry digest unknown (BASE_DIGEST=unknown): ${pin[BASE]} is held to BASE_ID only"; fi
  exit 0
fi

TAG=$("$here/image-tag.sh" "$engine" "$build" "$accelerator" "${pin[PLATFORM]}")

# docker build's arguments after `build`, the context last but not included: the pin's platform and target, and
# every other key as a build-arg.
args=(--platform "${pin[PLATFORM]}" -t "$TAG")
[[ -z ${pin[TARGET]+set} ]] || args+=(--target "${pin[TARGET]}")
for key in "${keys[@]}"; do
  case $key in PLATFORM|TARGET|BASE_ID|BASE_DIGEST) ;; *) args+=(--build-arg "$key=${pin[$key]}") ;; esac
done

case $action in
  remote|ship|check|store)
    [[ -n ${BOX_SSH:-} ]] || { echo "BOX_SSH is not set: the ssh command a box is dialled with, word by word (e.g." \
      "BOX_SSH=\"ssh -o BatchMode=yes -o ConnectTimeout=8\")" >&2; exit 2; }
    read -ra SSH <<<"$BOX_SSH" ;;
esac
# q <argv…>: argv as one line for a box's shell, each word quoted for it (a build-arg with spaces stays one word).
q() {
  local cmd
  printf -v cmd '%q ' "$@"
  printf '%s' "${cmd% }"
}
# EVERY COMMAND RUN ON A BOX ENDS WITH ITS SSH. Without a pty a remote command is not signalled when its ssh goes (it is
# reparented and runs on): a docker build would build to the end, a docker load or save write on, on a box the gateway
# already let go — the docker CLI stops its daemon's work only when it is itself signalled. So the box's shell runs the
# command in the background (its stdin handed on through fd 3: a background command's stdin is otherwise /dev/null, and
# dash applies that before a plain `<&0`, so only a copy taken before the `&` survives) and a
# watcher beside it looks at the shell's own parent, the session's sshd: once the shell is no longer its child, the
# command is sent SIGTERM. Read as the shell's CURRENT parent (/proc/<shell>/stat), not `kill -0 <sshd>`: the kernel
# reparents the shell the moment its parent exits, while a dead parent not yet reaped still answers kill -0.
# The shell waits on the COMMAND, not the watcher, so its output and exit status are the command's and it returns as
# soon as the command does; the watcher, holding no stream of the session, is ended then. POSIX sh, so any login shell
# runs it. Over a SHARED connection (ControlMaster) the parent outlives the session: the gateway dials with sharing off
# (lb/vllm_lb/provision.py `_unshared`), and runs its own box commands under this same line (provision.py BOX_WATCH,
# held equal to it by the tests). Verified 2026-12-03 against a local sshd and dockerd.
WATCH='b=$!; exec 3<&-; p=$PPID; { while :; do read -r s </proc/$$/stat; s=${s##*) }; set -- $s; [ "$2" = "$p" ] || break; sleep 1; done; kill -TERM $b; } </dev/null >/dev/null 2>&1 & w=$!; wait $b; r=$?; kill $w 2>/dev/null; exit $r'
watched() {  # watched <command line>: that line as a box's shell runs it, stopped once its ssh session is gone
  printf 'exec 3<&0; %s <&3 3<&- & %s' "$1" "$WATCH"
}
on() {  # on <box> <argv…>: run argv on the box, watched
  local box=$1
  shift
  "${SSH[@]}" -- "$box" "$(watched "$(q "$@")")"
}
# base_ok <where> <the id it has>: a locally loaded base is held to the pin's BASE_ID before anything is built on it.
base_ok() {
  [[ $2 == "${pin[BASE_ID]}" ]] || die "$1: ${pin[BASE]} is $2, expected ${pin[BASE_ID]} ($pin_rel BASE_ID)"
}
boxes() {  # the pair, as ssh names it: never a default (ship/check dial nothing without it)
  [[ -n ${BOXES:-} ]] || { echo "BOXES is not set: the pair ssh hosts, space-separated" >&2; exit 2; }
  read -ra BOXES <<<"$BOXES"
}

# THE STORE SCRIPT, run on the box by `bash -c <script> <verb> <images> <rel> <tag> <ref>`: each value an argument, never
# spliced into the script. `~/` is the box's home, expanded there. Output: the `.verified` line. Exit 3: no store root.
read -r -d '' STORE_HEAD <<'SH' || true
set -euo pipefail
images=$1 rel=$2 tag=$3 ref=$4
case $images in '~/'*) images="$HOME/${images#\~/}" ;; esac
[[ -d $images ]] || { echo "no images store at $images on $(hostname): mount or make it (nothing is created here)" >&2; exit 3; }
d="$images/$rel"
SH
read -r -d '' STORE_SH <<'SH' || true
mkdir -p "$(dirname "$d")"
exec 9>"$d.lock"
flock 9
if [[ -f "$d/.verified" ]]; then cat "$d/.verified"; exit 0; fi
id=$(docker image inspect -f '{{.Id}}' "$tag")
rm -rf "$d.partial"
mkdir -p "$d.partial"
docker save -o "$d.partial/image.tar" "$tag"
bytes=$(stat -c %s "$d.partial/image.tar")
printf '{"kind": "image", "tag": "%s", "ref": "%s", "id": "%s", "bytes": %s}\n' "$tag" "$ref" "$id" "$bytes" >"$d.partial/.verified"
mv "$d.partial" "$d"
cat "$d/.verified"
SH

case $action in
  tag) echo "$TAG" ;;
  store) on "$1" bash -c "$STORE_HEAD"$'\n'"$STORE_SH" store "$2" "$engine/$build/$REF" "$TAG" "$REF" ;;
  build)
    [[ -z ${pin[BASE_ID]+set} ]] || base_ok here "$(docker image inspect -f '{{.Id}}' "${pin[BASE]}")"
    DOCKER_BUILDKIT=1 docker build "${args[@]}" "$dir"
    docker image inspect -f '{{.Id}} {{.Architecture}}' "$TAG" ;;
  remote)
    if [[ -n ${pin[BASE_ID]+set} ]]; then
      for box in "$@"; do base_ok "$box" "$(on "$box" docker image inspect -f '{{.Id}}' "${pin[BASE]}")"; done
    fi
    builder=$1
    shift
    echo "== $builder: building $TAG" >&2
    # BuildKit forced on: it builds only the stages a --target needs, whatever the box's docker defaults to. The
    # context is the tar on stdin; the build is watched as every box command is (WATCH above).
    tar -C "$dir" -c --exclude='*.env' . | "${SSH[@]}" -- "$builder" "$(watched "DOCKER_BUILDKIT=1 $(q docker build -q "${args[@]}" -)")"
    built=$(on "$builder" docker image inspect -f '{{.Id}}' "$TAG")
    for box in "$@"; do
      echo "== $box: copying $TAG from $builder" >&2
      on "$builder" docker save "$TAG" | on "$box" docker load >/dev/null
      got=$(on "$box" docker image inspect -f '{{.Id}}' "$TAG")
      [[ $got == "$built" ]] || die "$box: $TAG is $got, $builder built $built"
    done
    echo "$TAG = $built on $builder $*" >&2 ;;
  ship)
    boxes
    docker image inspect "$TAG" >/dev/null || die "no $TAG here: build first"
    for box in "${BOXES[@]}"; do
      echo "== $box: $TAG" >&2
      docker save "$TAG" | on "$box" docker load
    done ;;
  check)
    boxes
    echo "here $(docker image inspect -f '{{.Id}}' "$TAG" 2>/dev/null || echo absent)"
    for box in "${BOXES[@]}"; do
      echo "$box $(on "$box" docker image inspect -f '{{.Id}}' "$TAG" 2>/dev/null || echo absent)"
    done ;;
esac
