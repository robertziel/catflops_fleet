# Recipes — the standard

A recipe says how one library model is launched and, for each hardware shape it runs on, which settings it runs
with and where each setting comes from. One DIRECTORY per model, ready to be its own repository:
`<recipes root>/<model-id>/recipe.yml` plus the standard files (below, "A recipe directory"). The recipes root is
`LB_RECIPES_ROOT` (required, no default; the shipped one is `lb/vllm_lb/library/recipes`, a recipes repository
mounted into the gateway is another). `lb/vllm_lb/recipes.py` reads and checks `recipe.yml`;
`lb/vllm_lb/recipe_dirs.py` renders and checks the rest. `deploy/tests/test_recipes_doc.py` holds the key tables and
the file tables below equal to the code.

- `<model-id>` is the model's `library/models.json` id, and the directory's name. Today that id also names the engine
  (`qwen3.8-flash-next-sglang`, `…-tensorfold-nvfp4`), so one checkpoint served by two engines has two recipes.
- Every key is required. A null is written out, never left to a default. An unknown key is refused, naming
  `file:line`.
- `library/recipes.json` was retired on 2026-12-03, the flat `library/recipes/<model-id>.yml` on 2026-12-04. A root
  still holding either is refused, and the message names where it goes.

## Recipe keys

| key | holds |
|---|---|
| `model` | the models.json id; must equal its directory's name |
| `name` | the stem for server names (a taken name gets `-2`, `-3`, …) |
| `version` | what the recipe's own model is called among its versions (`Original`), or null when it has one model only |
| `versions` | `<model-id>` → `{label, name}`: the other weights this recipe launches exactly as it states (an uncensored edit of the original), each a models.json row of its own with its served name, source and measurement; `{}` for one model |
| `node_engine` | the engine a one-box fleet node runs it on, or null |
| `node_draft_checkpoint` | true when a node also mounts a separate drafter checkpoint |
| `launch` | how it is launched, whatever the hardware: `launch.<mode>` (`cluster`, `classic`) gives the engine, build, parsers, drafter, `engine_args` and flags; `launch.node.build` names the build of `node_engine` a one-box target's local node runs (required by a one-box target with settings); `launch.fleet: true` says the fleet file's server entry (its image and launch block) runs this model and the recipe states no launch of its own: `true` only, beside no other launch, and its README says so. An empty `launch` is refused by `check` ("launch is empty: fill it") |
| `overrides` | `overrides.<accelerator>`: launch keys that change on one accelerator (DeepSeek-V4's B12X kernels on `nvidia-sm121`) |
| `targets` | `<boxes>x-<type>` → one hardware shape and the settings stated for it; `{}` for a model only a node or the broker launches |

### Versions of a recipe

Weights that differ only in what was trained into them (the original, an uncensored edit of it) launch alike, so they
are one recipe. The file states the launch once; `version` labels its own model, `versions` each other one. A version
has no directory, and no launch key or setting of its own. It keeps its own models.json row (served name, source,
licence) and its own measurement, because `estimated` must be true of every version. Its model id still names it
everywhere a recipe id is taken: a fleet entry, a Start, the catalog. So a request for the original never reaches
another version.

The panel shows one row per recipe and one server of it per box: a version is the same server with its model file
swapped, so the settings (seats, window, KV pool) are the same for every version. The version is chosen in the row's
head, with the weights' file name (`sources.weights.repo` without its publisher); choosing sends nothing. A stopped
server loads the chosen version at its Start; one that is up as another version shows "Switch to <version>".
`POST /lb/servers/<n>/version {model}` gives a stopped one-box server that version: its name, box, port, load balancer
and last settings stay, and nothing is started. With `restart: true` it is unloaded first (its requests in flight finish),
takes the version once it is off, and is started at the same settings: 202, the board's `switching` (`{version, step:
unload | start, waiting, error}`) until it starts. The Start's own checks (files, image, load
balancer window, room) are asked before anything is unloaded; a lack of room is the operator's call (`anyway: true`). The
server keeps its box until it is back; `switching.waiting` says what its start waits for. Asking for another version
turns the switch round, and a Start or Stop of the server ends it.

A recipe's versions are ONE MODEL to everything but a request naming one: a server of another version is refused on a
box where its recipe already runs (409 `recipe_on_box`, naming the server to switch; a second server of the SAME
version is a replica, as before), a new server is named after the recipe and joins the load balancer its recipe already
answers behind, a version switch whose files are not on the box fetches them (provision.py) once the server is
unloaded, and a load balancer's context window and default tag are kept per recipe (`load_balancers.model_key`): a tag
naming one version is answered by a server of either. A request NAMING a version reaches only that version.

## Target keys

| key | holds |
|---|---|
| `type` | a hardware type, `lb/vllm_lb/hardware/types/<type>.yml` (its accelerator, memory, links) |
| `boxes` | 1 or 2; tp-rank is two-rank, so a target of 3 boxes could never start |
| `cards_per_box` | cards used on each box |
| `link` | for 2 boxes, the links the target may run over; each one must be in both the type's `links` and the build's `links`. Null for 1 box |
| `variant` | the checkpoint variant served (a key of the model's sourced variants), or null for the base weights |
| `settings` | every knob of the target's Start: a cluster Start's (`recipes.CLUSTER_KNOBS`) for 2 boxes, a local node's (`recipes.NODE_KNOBS`: the launch keys an intent moves, and the parsers) for 1 box; a null means the engine refuses that knob and it is not sent. `settings: null` means nothing was tested on this shape |
| `source` | knob (or `"knob, knob"`) → where the value comes from: a measurement, or a stated choice marked `NOT A BENCH`. With `settings: null`, one line saying why there are no settings |
| `estimated` | false only when a measurements.json cover matches the shape (engine × accelerator × boxes·cards); true when the settings are an estimate |

## A recipe directory

`recipe.yml` and `CHANGELOG.md` are written by hand. Every other file is GENERATED by
`python -m vllm_lb.recipe_dirs render <model-id>` (`render --all` for the root) from `recipe.yml` and the gateway's
library, and committed: an extracted recipe runs without this repository, and `check` renders each file again and
refuses one that differs, naming the file and the command. `python -m vllm_lb.recipe_dirs new <model-id>` scaffolds a
directory for a library model with `launch: {}`, which `check` refuses ("launch is empty: fill it") until `recipe.yml`
states a launch. `check [<root>]` is the one validator: the library check of every `recipe.yml`, then the file set and
every render. A recipe's own `tests/check.sh` runs it from the gateway's image (`FLEET_LB_IMAGE`), so the directory
imports nothing. Without `LB_RECIPES_ROOT` the CLI refuses in one line naming it, exit 78 like the gateway.

A recipe DEPENDS ON THE GATEWAY'S LIBRARY: its model's `library/models.json` row (served name, label, task, sources
and their licences), the image matrix (`library/images/<engine>.yml`: the engine image of a build) and the hardware
types. `render` therefore runs from a gateway checkout (or its image), and `check` judges a recipe against that
gateway's library. Those facts are not copied into `recipe.yml`: a second home of the served name or a source could
disagree with the first, so the recipe names its model and the library says what the model is.

### Standard files

| file | holds |
|---|---|
| `recipe.yml` | how it launches and its targets (the keys below), by hand |
| `CHANGELOG.md` | its history, by hand: `# Changelog` and at least one `## ` entry |
| `README.md` | generated: what it serves, its targets and settings, how to run and build it, sources, checks |
| `NOTICE` | generated: every checkpoint it fetches with its licence (models.json `sources.licenses`), its engine builds. An inherited licence (`inherited_from: <org>/<name>@<revision>`, its source "not stated …") reads "the model card states no licence (<repo>@<rev>); its base model <base> is <licence>" — never as the card's own |
| `LICENSE` | generated: the recipe files' own licence, this repository's (Apache-2.0); the weights' licences are NOTICE's |
| `.gitignore` | generated (the template's): the box's `.env` |
| `tests/check.sh` | generated (the template's): `recipe_dirs check`, run from the gateway's image |

### Image files

Present exactly when the recipe NAMES AN ENGINE BUILD (`launch.cluster`, or `launch.node` for a one-box node): every
such recipe has an image, one per target that runs the build (the operator: "wrap each server to docker images called
recipes"). A recipe naming no build — a model a fleet file's launch block launches, its image named there — has none,
and its README says so; that case and no other. A recipe naming a build with no target to pick its engine image is
refused at render.

| file | holds |
|---|---|
| `Dockerfile` | the template's, byte-equal in every such recipe: `FROM ${ENGINE_IMAGE:?}` (the engine build image the target runs, built by `deploy/images`), LABELs and a COPY of the recipe's files — no weights, no engine steps, nothing run |

### Standalone files

Present exactly when the recipe has a ONE-BOX target with tested settings — a launch it can run on one box by itself.
A recipe with only two-box targets runs through the gateway's cluster control (tp-rank, which the gateway starts on
both boxes): a standalone compose for it would be a second launch path, so it has none, and its README says why.

| file | holds |
|---|---|
| `.env.example` | every per-box value the compose files read that no target file sets: the model drive (`EDGE_MODELS_DIR`), the card, the port, the network, the limits |
| `tests/smoke.sh` | the template's: a running standalone lists its served name on `/v1/models` and passes the inference-stats check ("Inference stats") |
| `compose/` | the node's compose files copied byte for byte from `deploy/standalone` (`node.yml`, `node-gpu.<runtime>.yml`, `node-mfu.<on\|off>.yml`, `node-engine.<engine>.yml`) |
| `targets/<target>.env` | one per such target: `COMPOSE_FILE`, the engine image, and the node-env lines of the target's launch — the gateway's own assembly (`fleet.recipe_launch`, `fleet.launch_lines`) |
| `targets/<target>.<version>.env` | the same for each other version of the recipe (`versions`), its label in lower case |

A standalone runs as `docker compose --env-file .env --env-file targets/<target>.env up -d node`; its checkpoints sit
on the model drive at the standard layout (`hub/models--<org>--<name>/snapshots/<revision>`), so boxes that mount one
drive share one copy.

**Some files of a repository.** A model source (`library/models.json` `sources.<role>`) may carry `files`: the paths of
the repository this model is, for a repo that publishes several checkpoints side by side (one GGUF per quant). The fetch
(`lb/cluster/fetch-checkpoint --file`) cuts the revision's manifest to them and downloads, verifies, pushes and stamps
only those; the folder's `.verified` says `"only": [...]`. It is the revision's one standard folder, so another model of the
same repo and revision with other files is refused, naming both — never taken for this one (`inventory.model_item`
expects the stamp's `only`; a whole source expects none). A source without `files` is the whole repository, as before.

### README sections

| section |
|---|
| `What it serves` |
| `Targets` |
| `Run it standalone` |
| `Build the image` |
| `Sources` |
| `Checks` |

## Inference stats

How a recipe's server reaches the panel's figures. Two paths, one per source, and nothing pushed by the engine:

| what | path | who reads it |
|---|---|---|
| the ENGINE's work: queue, prompt and generated tokens, KV fill, prefill, TTFT, spec decode, FLOP/s and GB/s where it estimates them | the gateway PULLS the server's own `GET /metrics` (Prometheus text) every probe, and its `GET /health` where an engine's figures need both (`engine_metrics.HEALTH_READERS`) | `probe.py` → `engine_metrics.parse_metrics` (one parser per vocabulary: `SCRAPE_FAMILIES` vLLM, `SGLANG_FAMILIES`, `TENSORFOLD_FAMILIES`, `TRANSCRIPTION_FAMILIES`) → the canonical keys (`engine_metrics.SCRAPE_KEYS`) |
| the BOX's hardware: CPU, RAM, GPU use, power, clocks, disks, NICs | each box's sender (`lb/hw_sender`, package `fleet_telemetry`) BROADCASTS one UDP datagram per box every 5 s to `LB_HW_PORT`, signed (`fleet_telemetry/signing.py`: HMAC-SHA256 of the canonical JSON under `HW_SENDER_SECRET` = the gateway's `LB_HW_SECRET`) | `hw.py receive`: drops a datagram that does not verify, one not newer than the box's last (`sampled_at`), one off the gateway's clock past `LB_HW_MAX_AGE_S` (said as the clock, `hw.dropped_why`) |

The rules a recipe's server is held to:

- **It speaks its engine's vocabulary.** A server whose `/metrics` carries none of the prefixes `engine_metrics.VOCABULARIES` names
  gives the panel nothing; a new engine is a new vocabulary and parser in `engine_metrics.py`, never a second list in a caller.
- **It gives the required figures** (`stats_check.REQUIRED`): a chat engine `running`, `waiting`, `prompt_tokens_total`,
  `gen_tokens_total` (a counter that moves WHILE tokens are generated, not when a request finishes) and `kv_cache_usage`;
  a transcription engine `running`, `waiting`, `requests_finished_total`, `audio_seconds_total`;
  a decision engine (a model answering `POST /v1/systemone`: no text, so no generated tokens and no KV figure) `running`,
  `waiting`, `prompt_tokens_total`. One engine can serve two tasks (vLLM: chat and decision), so the check is told which
  (`python -m vllm_lb.stats_check --task decision`) and refuses a task the engine does not serve.
- **A figure it does not give is null, with why** — the vocabulary's `*_UNAVAILABLE` words, else "this build writes no family
  the gateway reads as <key>". Never a substitute number, never another server's reading: a box's GPU reading is shown
  under a server only while that server runs there (`proxy.server_gpus`).
- **The check:** `tests/smoke.sh` (standalone files) scrapes the running server's `/metrics` and `/health` and runs
  `python -m vllm_lb.stats_check` from the gateway's image (`FLEET_LB_IMAGE`): every required figure with its value, or null
  with why; exit 1 on any null. An engine image that fails it is fixed in its build (`deploy/images/<engine>/`), not excused here.

## One home per value

- A target's `settings` hold the model's tuned launch knobs: seats, context, prefill budget, speculative depth, KV
  dtype, KV pool, PLE placement, KV offload and the long-prefill threshold.
  - measurements.json keeps covers, footprints and overheads. It has no `tuned`.
  - A recipe's `launch` does not state `kv_cache_dtype`, `kv_cache_memory`, `ple_replicate` or `tuned`.
  - Exception: SGLang's `launch.cluster.ple_replicate: false`. SGLang refuses the knob, and the memory estimate reads
    this value as how the engine places the PLE table itself.
  - Each old key is refused, and the message names its new home.
- `engine_args.roce` is refused. How two boxes are joined belongs to the fleet: the box group's `link`. tp-rank
  reads it as `CLUSTER_LINK`, and sends TensorFold `roce=1` on a `roce` group and `roce=0` otherwise.
- KV dtype `auto` is vLLM's own word: no `--kv-cache-dtype` flag is sent. Every other engine needs a dtype stated.
- Blueprints (`library/blueprints/`) are deployment choices for the setup wizard, not recipe targets. The hibrid48
  blueprint's 12 × 131,072 and the hibrid48 `2x-gb10` target's 6 × 262,144 are different values with different
  homes.

## Resolution

`recipes.target_for` matches a deployment's cluster target (accelerator × TP) to one recipe target.
`catalog.document` merges that target's settings into the cluster profile. `DesiredStore.defaults_for`,
`TunedSetup`, the launch and the estimate all read the settings from there.

When no target matches, or the matching target has `settings: null`, the profile is **unlit** and carries the
reason ("no tested settings for 1 box"). A Start of an unlit profile is refused. No settings are borrowed from
another shape.

## Library check (`recipes.check_library`; at boot and in every test run)

1. The directory's name is its `model`, and models.json has that model.
2. The build's capabilities serve the model's format, architectures and quant format.
3. The target key is `{boxes}x-{type}`, with boxes 1 or 2. One box ⇔ `link: null`. Every link is in the type's
   `links` and in the build's `links`.
4. The image matrix has the engine × build × the type's accelerator and platform. A one-box target with settings uses
   `node_engine` × `launch.node.build`; one with `settings: null` needs only some build of `node_engine` there.
5. Placeable — a runtime state, never a refusal. `recipes.unlit` returns "not available to install yet" and the
   reason when:
   - the image pin is incomplete (`deploy/images/build.sh <engine> <build> <accelerator> pin`);
   - a checkpoint role the target needs has no source.
6. The weights fit boxes × cards × the type's nameplate memory; otherwise the refusal names both GiB figures.
7. The assembled profile meets the engine's rules (`catalog._profile`: TensorFold's required args, ENGINE_REFUSES,
   the tuned caps).
8. The settings:
   - state every knob, with a null only where the engine refuses the knob (or `ple_replicate` for a model with no
     PLE table); a one-box target's node knobs are held to its node engine's own reading (`fleet.NodeEngine.reads`:
     a knob it does not read is null — TensorFold's memory fraction and parsers — and `requires`: seats, context,
     TensorFold's pinned pool, vLLM's memory fraction and a chat server's tool parser are stated);
   - `estimated: false` only with a cover for the shape;
   - seats and context within the model's limits;
   - `variant` one the model has a source for.

## One-box recipe servers

A one-box target is placed like a two-box one, as a **local node** (fleet `control: local`). Its fleet entry names
`recipe` and `target` instead of `model` and `launch`; `model`, `launch`, `protocols` and `url` beside them are
refused (each would say a second time what the library and the boxes say):

| what | from |
|---|---|
| model | the recipe's (and the target's variant) |
| launch | the target's settings (node knobs and parsers), validated as a launch block's (`fleet._recipe_launch`) |
| protocols | the node build's (`library/images/<engine>.yml builds.<build>.protocols`) |
| url | the box's `api_address` on the entry's own `port` — never the group's `api_port`, which a pair's head rank holds |
| image | the node build's tag (`recipes.image_tag`), resolved AT START to the docker id the box holds it under |

**Its port.** The box states `node_ports: {first, last}` — ports free on its `api_address`, outside its group's
`api_port` (refused when they overlap). The entry states `port`, inside that range; no other server of the fleet may be
published at that address and port (refused naming both). The board's drop writes the lowest free port of the range
(`fleet.lowest_unheld_node_port`) and is refused 409 naming `node_ports` when the box states none or every port is taken. The
port is written, not re-derived at every load, so removing one server never moves another's address.

Its box names `ssh`: the checkpoints (the drafter too, where `node_draft_checkpoint`) are fetched into its store and
the image built or loaded into its docker over it, before the first switch. That switch writes the intent with the
bare id (`sha256:<64 hex>` — docker runs an image by its bare id, never by `<repo>@<image id>`); a declared node's
intent may still not name an image. No image on the box by its last look → the Start is refused naming the tag and
the box.

**The gateway applies it, over the box's ssh** (`vllm_lb/node_remote.py`). A declared local node is applied by a
systemd applier on its host (`node_applier.py`); a recipe server has no host install, so the gateway runs the SAME
pass (`node_applier.pass_on`) itself, on the box:

| piece | how |
|---|---|
| intent, report | the same files in the server's node dir, the same cluster loop (`cluster.plan_local`) |
| node.env | `fleet.node_env` — `validate_launch`, the catalog's limits, the card's fit |
| server file | derived (`fleet.recipe_node_wiring`): project / container / network `catflops-node-<server>`, published at `<api_address>:<port>` (`EDGE_NODE_PUBLISH_PRIVATE=yes`: up.sh requires a private address), `/models` = the box's `storage.models`, and the fleet's labels |
| command | the same `deploy/standalone/up.sh node` / `node-stop`, sent with the node's files and both env files as one tar on ssh's stdin, unpacked into `~/.catflops/nodes/<server>/` on the box and run there |

The node container carries the four labels every fleet container carries (`catflops.fleet`, `catflops.box`,
`catflops.role=node`, `catflops.server`; `deploy/standalone/node-labels.yml`), so box setup's reconcile removes it once
its server leaves the fleet file; a Stop and a Remove (which stops first) run `node-stop` over the same ssh. A Start is
refused 503 `box_not_ready`, naming the box, while box setup has not passed over the box's fleet `ssh` (unreachable, a
changed identity, no docker); a pass that cannot reach the box says so in the report (`unreachable`) and the panel reads
`unknown`. A recipe server is never handed to a host applier, and a host applier refuses one. The gateway sends the
node's files its image carries: `lb/Dockerfile` copies `deploy/standalone` to `/deploy/standalone` through the named build
context `standalone` (`lb/docker-compose.yml` `additional_contexts`), as it copies the image pins (`pins`).

## The image on every box

Every box runs a recipe server's image out of its OWN docker, all with the same image id (a TP pair runs the same bits
on each rank). Docker runs an image only from its own storage: a shared dir cannot be run from directly (a registry
pull, an NFS data-root and an exported rootfs were each ruled out). So images are PER BOX, while models stay one shared
store (`boxes.<b>.storage.models`, provisioned once into the head's store and read by every box on that drive).

What a box holds of an image: its docker's id and size of the tag (by id, not by tag alone), and the image's archive at
its one standard path in its images store, `boxes.<b>.storage.images` (the dir as that box sees it):

```
<images>/<engine>/<build>/<ref>/image.tar    docker save of the image's tag
<images>/<engine>/<build>/<ref>/.verified    one JSON line, written last: {"kind": "image", "tag", "ref", "id", "bytes"}
```

`<ref>` is the git blob id (40 hex) of the pin file the image is built from
(`deploy/images/<engine>/<build>.<accelerator>.env`; `build.sh <engine> <build> <accelerator> ref` prints it). The same
pin always lands in the same dir, a changed pin in a new one. An archive is present when that dir exists and its
`.verified` line names this tag and ref. A folder anywhere else is never looked at.

A drop (`POST /lb/servers`) asks its boxes first (box-setup `stock`, read-only, over the gateway's ssh). A box that does
not answer refuses the drop 503, naming it — never read as absent. Then the steps (`placement.image_steps`), each a
named phase on the board, run by the server's provisioning job (`lb/vllm_lb/provision.py` `ImageStep`):

| when | step | phase on the board |
|---|---|---|
| neither the head's docker nor its images store holds it | `build` on the head (`build.sh … remote <head>`), only while nothing holds the head (R7); then `store` | `preparing <head> · N min` |
| the head's docker holds it, its store keeps no archive, and another box needs it | `store` (`build.sh … store <head> <images>`), once | `storing the image in <head>'s images store · N min` |
| the head's store keeps the archive, its docker lacks it | `load` (`docker load -i` on the head) | `loading the image into <head> from its images store` |
| another box's docker lacks the head's id (or holds another id under the tag) | `send` | `sending the image to <box> 12.3/19.6 GiB` |
| every docker holds the head's id | nothing — the archive is not asked about | |

`send` streams the head's archive through the gateway: `ssh <head> cat <archive>` piped into `ssh <box> docker load`,
the bytes counted for the phase. Why this and not the box reading the archive over a shared mount: one path for every
topology — it assumes nothing about which box mounts whose drive (another box's images store may be on its own disk),
and the result is checked the same way whichever drive the bytes came off: the job asks the box again and takes the
image only when its docker holds the head's id.

After each step the job asks the boxes again and takes the next step from what they answer; a step that ran and left
its box without the image fails the job naming it. A step that would write past the fleet's `health.disk_full_pct`
(the head's docker and store for a build, the store for a store, the box's docker for a load or a send) is refused
naming the box, the dir and the percent — 409 at the drop, or the job's failure when the disk filled while it ran. The
server starts once every box's docker holds the image.

**The head's disk holds the image twice:** once in its docker, once as the archive in its images store (the source
every later send and reload is made from). On the other boxes, docker's copy is the only one — unless a box's images
store is the head's drive, which holds the head's one archive.

## Guards inform, never refuse (`inform.py`)

Operator rule, 2026-12-05: a guard on a Start says what is wrong in numbers and lets the operator start anyway.

| guard | without `anyway` | with `anyway: true` |
|---|---|---|
| box held by another server; stated needs past the box's pool (`share_problem`) | 409 `server_blocked`, `overridable: true`, `warnings` | starts; `warnings` in the answer, logged |
| live MemAvailable short of the engine's start (`start_memory_problem`) | 409 `box_memory_short`, overridable | the wish is written; warning in the answer |
| a build or fetch beside a running server (`build_held`, `prepare_problem`) | 409 `box_busy`, overridable; on a job, the step fails | the step runs; warning kept on the job (`warnings`) |

The board offers those places too: a quiet "waits for the box" mark, its `warning` the hover title of the mark and of Start. No dialog (operator 2026-12-05: "just info, not alert"). A click goes at once:
- `wait: true` (operator 2026-12-05, "Start waits for unload") queues the drop: 202 `{waiting}`, kept in `lb/state/waiting_starts/`, listed on the board's `waiting`. The gateway's tick tries it again each pass and starts it once its place warns of nothing, never beside the holder. A refusal no wait can mend is kept with its `error`. `DELETE /lb/waiting-starts/<id>` drops it.
- `anyway: true` starts it now, beside what holds the box.

A drop is sent again with `wait`, a switch Start (an existing server) with `anyway`.

### The image comes from the fleet

A box lacking a recipe's image is sent it from any other box with a card of the same type that holds it (`placement.source_boxes`, `_fleet_source`). The source's images-store archive goes first; failing that, its docker copy is stored there first, then sent. Nothing is built while a box holds those bits, so a busy box receiving an image is never "needed whole". A build happens only for an image no box holds.

These still refuse, because nothing could start: a box that has not passed box setup, hardware that cannot run the target, an image no box holds, no free node port, a malformed request.

## Not here yet

- **Fleet `checkpoints.<id>` paths for a role that has a source:** they wait for the standard store layout
  (`<models>/hub/models--<org>--<repo>/snapshots/<rev>/`) and the fetch.


## A box switched off, and its return (`box_power.py`)

Operator 2026-12-05: "why we don't handle switching off correctly?"
- **Off:** the power panel's executed poweroff or reboot reaches the gateway as a `power.action` event. The box is marked off in `lb/state/boxes/power.json`, and its servers read **box off** on the board (who, when, "starts again when it boots" or "stays off"), never `failed`.
- **Boot:** every box-setup contact reports the kernel boot id. A boot id that changed, or any contact while the box is marked off, is a boot. The mark clears, and every server on the box still wished up is restarted (`servers_api.box_booted`, the switch's own restart). A server being provisioned is left to its job. A reboot nobody announced (pulled plug, crash) is caught by the boot id alone.
- **While off:** a stop or removal is retried every heartbeat until the box answers (`node_applier`: an `unreached` intent is not applied). A node that never launched settles to `off` once its host keeps refusing for 60 s.
