# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Skins and the Customize switch.** Every page's header has a Customize switch: on, a bar opens with a carousel of
  skins (each card drawn from the skin's own colours, corners and wallpaper), shown live as you pick; Done saves ONE
  revision of the gateway's Appearance (`POST /lb/appearance`, an admin's; `lb/state/appearance.json`, history kept),
  so every browser and device shows it; Cancel / Esc put the old one back; a stale save is 409 with the newest. A skin
  is a file in `lb/vllm_lb/library/skins/` (`label`, `base: light|dark`, `style: {font, radius, text, glass}`,
  `tokens`), checked at boot by `vllm_lb/skins.py` — a bad file stops the boot naming it. Shipped: Aurora (**the
  default**, with its wallpaper), Dark, Light, Terminal green, Vibe coded; plus Auto. Guide: `docs/guides/panel-skins.md`.
- **A recipe is a directory, ready to be its own repository.** `library/recipes/<model-id>/recipe.yml` (moved, content
  unchanged) beside a standard file set: CHANGELOG.md by hand; README.md, NOTICE (every checkpoint with its sourced
  licence, models.json `sources.licenses`), LICENSE (Apache-2.0), .gitignore and tests/check.sh generated; a
  COPY/LABEL Dockerfile FROM the engine build image in every recipe that names a build (an image per target) — and,
  only where a one-box target has tested settings, a standalone: deploy/standalone's compose files,
  `targets/<target>.env` rendered by the gateway's own launch assembly, `.env.example` for the box's values.
  `python -m vllm_lb.recipe_dirs render|new|check`; `check` refuses a missing, stray or hand-edited generated file,
  a symlink, and an empty `launch` (a fresh scaffold) — a model the fleet file's server entry runs states
  `launch.fleet: true`. An inherited licence names its base (`inherited_from`) and NOTICE renders the chain. usage-mcp
  reads the recipes root the gateway reads (`USAGE_MCP_RECIPES_ROOT`, required, mounted read-only).
  The gateway reads the recipes root `LB_RECIPES_ROOT` (required: a recipes repository can be mounted in its place);
  a flat `library/recipes/<model-id>.yml` is refused naming its new home. docs/design/recipes.md "A recipe directory".
- **Box setup over ssh.** A box is one fleet-file entry with its `ssh`; on first contact and every reconnect the gateway
  checks docker, the GPU runtime its cards need, its storage dirs and its telemetry, writes its box identity
  (`~/.catflops/box.json`, random once) and reports each step in `/lb/status` `box_setup`. It installs nothing. A
  changed `ssh` is recognised by that identity (another box's is refused, naming both). Ranks carry
  `catflops.fleet/box/role/server` labels;
  our fleet's unwanted labelled containers are removed on every reconnect, never an unlabelled one; a box removed
  from the fleet file is torn down over its last connection once reached. A Start waits for its boxes' setup.
  docs/design/box-setup.md.
- **Recipes: one file a model, with per-hardware targets.** `lb/vllm_lb/library/recipes/<model-id>.yml` replaces
  `library/recipes.json` (refused if left in a checkout). A recipe's `launch` is how the model is launched;
  `targets.<boxes>x-<type>` states, per hardware shape, every Start knob with its source — the ONE home of the tuned
  seats, context, budget, depth, KV dtype, KV pool and PLE placement (measurements.json keeps no `tuned`; the old
  keys are refused naming the new place). A deployment whose cards match no target, or a target with `settings: null`,
  shows the model unlit with the reason — no settings are borrowed from another shape. `engine_args.roce` is
  refused: TensorFold's RoCE gather follows the box group's `link` (roce=1 on a `roce` group, 0 otherwise). The
  standard is docs/design/recipes.md; `recipes.check_library` refuses a recipe that breaks it at boot and in tests.
- **The gateway saves the routes to the fleet file.** Attaching or detaching a server, creating, editing or deleting a
  load balancer — from the panel or the API — is written into the fleet file, not kept for the run: through the
  same loader the boot uses (a change it refuses writes nothing and answers in its words), with every comment and
  every untouched line kept, the old file kept as `lb/fleet/backups/fleet.<UTC>.yml` and the file's owner and mode
  kept. A server attached to a load balancer joins its `loose` order (back in its old place after a detach, else at
  the end). `POST /lb/load-balancers` takes `{task, name}`. The panel's "Copy YAML" and "differs from the fleet
  file", `GET /lb/load-balancers`' `yaml` and `changed`, `/lb/status`' `routes_changed` and each load balancer's
  `declared` are gone: the file is the record. A hand edit of the file's routes is read again at the next write; a
  hand edit of anything else is taken at a restart (a write before it is refused, saying so).
- **The fleet file moved to `lb/fleet/fleet.yml`**, its directory mounted read-write (a single-file mount cannot be
  replaced atomically, and hides a hand edit saved by rename). Upgrading, in the checkout:
  `mkdir -p lb/fleet && mv lb/fleet.yml lb/fleet/fleet.yml`, then redeploy the gateway. Without it `docker compose
  up` fails on the missing `lb/fleet`; the standalone `up.sh`, `install-node-applier.sh` and the node applier refuse a
  leftover `lb/fleet.yml`, naming that command.
- **Load balancers: one port, named routes.** The fleet file states `load_balancers:` — each a route of one task
  behind the gateway's one port — and every server is attached to one (`load_balancer: <name>`) or to `none`
  (started, never routed). A request still goes to the server serving the model it names; a load balancer settles the
  rest: the extra names it claims (`names`, exact or `prefix*`), the order a request naming no model walks its
  servers in (`loose`; an entry may be several servers walked as one; `refuse` = served names only), and whether it
  takes its task's unnamed requests at all (`default`). With no default load balancer of a task such a request is
  refused 400 `model_required`, naming the live models.
- **Per-server state is `lb/state/servers/<name>/`.** A fleet of several servers kept each one's switch and node
  directory under `lb/state/clusters/<name>/`; it is `servers/` now. The old directory left in place refuses the
  boot — of the gateway and of the host applier — naming the one `mv lb/state/clusters lb/state/servers`. A fleet
  of one server keeps its one state file where it is.
- **`/lb/status` says `server`.** The one server's view is `server` (it was `cluster`), every server of the run by
  name is `servers` (`clusters`), a backend row names its server in `server` (`cluster`; a classic server's name is
  there too), a blocker names the holder in `server`, a view's fleet declaration in `declared.server`, and the
  saturation totals are `server_gbps` / `server_tflops`. The old keys are gone; the document lists each with its
  replacement under `retired_keys`. The panel, the chat, the power panel, usage-mcp and the bench scripts read the
  new keys: deploy them together with the gateway. The power panel reads a status without `server` as an unknown
  state — which asks for the explicit confirmation — never as "off". `models.cluster` and `launch.cluster` (the
  serving mode) and `declared` are unchanged.
- **The panels' words say "server".** Refusals and state lines of the gateway ("server pair cannot start: …",
  "stop the server before changing…", "box … is held by server …"), the benchmarks and sessions pages, the
  activity feed's chip and row tag (`server.state`) and the power dialog ("Server: pair running", "I know the server on this box will
  drop") name the fleet's unit a server. Log lines keep their `[cluster]` tag, and the panel's Cluster section —
  the fleet's boxes — keeps its name.
- **The board's actions say what they do.** Delete on a load balancer stands apart from Save / Cancel: disabled
  with the reason written under it while servers are attached, otherwise armed by the first press and confirmed by
  the second. The ⋮ verbs are Start / Stop (the engine), "Take out of the run" (stops serving, stays in the fleet;
  the `/deactivate` route) and "Detach from <lb>" (keeps running, takes no requests via it). "Copy YAML" says
  "Copied". A row's load has its own line under the model. The Performance page writes "no range" for a span it
  cannot read. The power dialog names where the Stop is (`/confirm` adds `stop_first`, the servers holding the
  box), and at phone width its ⏻ is a 44 px target under the box's name.
- **A machine card for every box the fleet declares.** `/lb/status` names the fleet file's boxes (`boxes`, its
  order; a member reads those of the servers they are shown) and the panel draws a card for each, telemetry or
  none — a fleet of servers only, with no telemetry sender, drew no card, so the power control had nowhere to land.
- **The power dialog reads its servers off the power service.** `/power/api/confirm` answers `server_lines`: one
  short line per server (name, state, boxes — "pair unknown — on box-a, box-b"), the gateway's own words on it
  behind a disclosure (cut to 600 characters wherever it reaches a client). A classic server holds its box unless
  the gateway states it off (`parked`); a declared server outside the run whose switch is on (`declared[].holding`)
  holds its boxes too, and a status without `declared` is read as unknown, like one without `servers`. A server is placed only when every box it
  names is in the inventory; one that is not off and cannot be placed holds every `in_cluster` box, and the line
  says so. The refusal's type is `server_running` (it was `cluster_running`), in the audit log too.
  **Deploy note:** a client of the power API outside this repository that matches the 409 by its type — the phone
  app `power/README.md` names as the service's second client, a script that retries with `ack_cluster` on
  `cluster_running`, a log search or alert on `refused:cluster_running` in the audit log — must match
  `server_running` / `refused:server_running` from this version on. The panel's button (`/power/button.js`) is
  served by the service itself and needs nothing. Audit lines written before the upgrade keep the old word.
- **A refusal's `error.type` says `server`.** `cluster_observed_only`, `cluster_unknown`, `cluster_inactive`,
  `cluster_blocked`, `cluster_rejected`, `cluster_active`, `cluster_unlaunchable`, `cluster_incomplete` and
  `cluster_not_off` are `server_observed_only`, `server_unknown`, `server_inactive`, `server_blocked`,
  `server_rejected`, `server_active`, `server_unlaunchable`, `server_incomplete` and `server_not_off`. A client
  that matches a type by name matches the new one.
- **The gateway's server knobs are `LB_SERVER_<X>`.** The 18 `LB_CLUSTER_<X>` settings of how the gateway runs a
  server (its state file, ssh key and known hosts, the hold, the memory floors and margins, the start, observe and
  log timings, the reservation ceiling) are renamed `LB_SERVER_<X>`, value and default unchanged. An old name left
  in `lb/.env` refuses the boot naming the new one — rename it there before redeploying.
- **The panel shows the gateway's routes as a board.** One card per load balancer — its task, default, claimed
  names, what it routed and refused — with the servers attached to it in its `loose` order (state, model, topology,
  the protocols it answers, seats and queue), and the servers attached to none. A row's ⋮ discloses its actions
  (start, stop, attach, move, detach, activate; one that cannot be taken says why under it); a card's edit changes names, default and the order (buttons: keyboard and
  touch) or deletes it; `+ new` creates one. Changes are for this run: the board says when the routes differ from
  the fleet file and hands over the YAML to paste. `/lb/status` states each server's `task`, and each declared
  server's `model_row` (the catalog row of its model: ref, label, served name).
- **A Start of a server with no model yet says so.** `POST /lb/servers/<name>` `{"enabled": true}` for a server
  that has no stored model and no default row is refused 409 `no_model_to_start` — "<name> has no model to start
  yet: pick one for it first" — instead of the validator's `unknown model_choice None`.
- **A member's page is refused nothing it asks at load.** `GET /auth/session`, where the gateway itself answers it
  (no gate in front), is answered for a member as for anyone instead of 403.
- **A server is only sent requests of a protocol it answers.** Every build of the image matrix states the API
  families its server answers (`builds.<build>.protocols`, sourced); a request naming a model that only servers of
  another protocol serve is refused 400 `protocol_not_served`, naming each server and the path it does answer —
  where it was relayed and answered the engine's bare 404 (TensorFold's Python build has no `/v1/messages`). A
  request naming no served model skips such a server. `GET /v1/models` and `/lb/status` `clusters.<name>` carry
  `protocols`.
- **A full disk is a health finding (`DISK`).** Each disk path a box's sender reads, at or over the fleet's
  `health.disk_full_pct`, is a finding held `hold_s` like the others: on the band, alerted, and the one definition
  of the panel's red on that disk. With no `health:` block there is no threshold and the panel flags no disk.
- **The KV tile shows the prefix cache beside what requests hold.** "44% · cached 56%", one graph of the pool with
  the cache as an area stacked on the in-use one, and the engine's own `used+cached/pool · free`. With a KV tier in
  the host's RAM the axis runs past the VRAM pool by the tier's bytes: a dashed VRAM line, and the tier's fill as
  area above it, so a spill out of VRAM shows. SGLang's `kv_used_tokens` / `kv_evictable_tokens` /
  `kv_available_tokens` are scrape keys `kv_used_tokens` / `kv_cached_tokens` / `kv_free_tokens`, with a history ring
  `kv_cached_pct` and a `throughput.kv_cache` block; vLLM and TensorFold publish no such count, so there it is
  "cached —" with the engine's reason (`kv_cache.cached_why`), never an estimate.

### Removed
- **The panel styles** (`static/styles/*.css`, `styles.js`, the "Style · …" menu, `vllm_lb/panel_styles.py`) and the
  per-browser choice (`localStorage["lb.style"]`, forgotten at the first page). Vibe coded is close to the `vibe` skin (its grounds, inks, accent and engine hues; the colours the vocabulary now derives — parked, the cores, the third load balancer — follow the skin's hues); Clean →
  Light, Glass → Aurora, Terminal → Terminal green; Mono (a typeface) returns as a font section of the Customize switch. The
  fleet file's `panel: {style: …}` block is refused at boot naming the replacement — delete it; the setup wizard's
  `panel.style` question is gone.

### Fixed
- **The power panel reads every server, not one.** With several servers the gateway's one-server view names nobody,
  and the power panel read that as "off": a box could be powered off under a running model with no confirmation
  asked. It reads `servers` now — a power-off needs the tick when any server that is not off runs on the box,
  marked `in_cluster` or not; a running server whose boxes the inventory cannot place holds every `in_cluster`
  box. The dialog lists each server's state. The inventory's box names must be the gateway's.
- **usage-mcp reports each server.** `fleet_status` said "nothing is loaded" for a gateway of several servers
  while one served. It answers `servers` (state, model, configuration by name), `serving` is whether any serves,
  and `model_configuration` adds `live_servers`, `loaded_by_server` and `loaded_on`.
- **Both state directories present is said as such.** With `lb/state/clusters/` and `lb/state/servers/` both
  there, the refusal no longer names `mv clusters servers` (it would nest the old one, unread): it says to move
  each server's directory into `servers/<n>/` or remove `clusters/`.
- **The bench scripts read `LB_CLUSTER_URL` from the environment only.** `lb/bench_session.py` and
  `lb/bench_queue_runner.py` also looked in `lb/.env`, a second place the gateway refuses that name in. Unset, they
  exit naming the variable.
- **A server's misplaced state refuses the boot in one line.** A `lb/state/clusters/` directory left from before,
  or one server's switch file beside a fleet of several, stopped the gateway with a traceback and exit 1; it exits
  78 (`Restarting (78)` in `docker ps`) with the one line naming the `mv`, like every other configuration refusal.
- **The board names a running server by what it serves.** A server declared as a twin (`<id>@uncensored`) and
  running the base weights — or the other way round — was drawn as the row its fleet entry declares. The status
  states the row of the ref its head runs or is launching (`servers.<name>.serves.row`), and the board draws that;
  where the variant is not known it draws the model's own label.
- **A stacked tile head no longer squashes its label under the figure** (1.1–4.3 px in every style): its height is
  its two lines' (`--t-head-stacked: auto`), not a fixed 2.3rem.

### Changed
- **power:** every `POWER_BOXES` entry states `ssh_port` and `ssh_user` (no default 22 / fleet-power); a missing one stops the service at boot naming it.
- The first deploy restarts every server: a rank started before the catflops.* labels is no longer recognised.
- **The topology is the fleet file's, by hand: box groups, the gateway's box and each server's `boxes`.** Every box
  is in exactly one `box_groups.<group>` (head first), which states its link (`roce` | `ethernet`, held to the card
  type's sourced `links`), `iface`, `roce {hcas, gid_index}`, `ram_usable_fraction` and `api_port` once; `gateway:
  {box}` names the box the load balancers run on; a server names `boxes` (all in one group) instead of `ranks`, and
  its `kv_offload` per box; each box states its `interconnect`, `api_address` and optional `storage`. An ssh server's
  URL is its head box's `api_address` on its group's `api_port` (a `url` on one is refused); one ssh server of a group
  is in the run at a time (409 `server_address_taken`). `CLUSTER_IB_HCA` / `CLUSTER_IB_GID_INDEX` in `lb/.env` are
  refused at boot: they are the group's `roce` — `hcas` is the list `CLUSTER_IB_HCA` held (comma-separated there),
  `gid_index` the number `CLUSTER_IB_GID_INDEX` held; move both values, then delete the two env lines. A file of the old shape is refused naming the command that rewrites
  it, comments kept: `python -m vllm_lb.fleet migrate lb/fleet/fleet.yml > fleet.new.yml` (in the gateway's image;
  `python -m vllm_lb.fleet_migrate <file>` runs the same). It exits 3 while a `# REQUIRED before this file loads`
  line is left to fill — the gateway's box and the RoCE ports, which it cannot derive (docs/design/box-groups.md).
- **A named model is served as named or refused.** A request naming a model a server can run while none runs it is
  refused 503 `model_not_served` naming who can start it (`<server> can run it; start it`) — it was relayed to that
  server and answered by whatever model it ran, under the name asked. A ref names exact weights: `<id>` the base,
  `<id>@uncensored` the twin, and a server whose running variant is unknown answers to neither. Only a request
  naming no model, or a name neither the catalog nor any server knows, is walked loosely — every catalog row's id
  and served name is held to this whether or not the fleet stages its checkpoint, the classic row's tag
  (`qwen3.8:latest`) included — a live classic server answers that row's id as it answers its tag — as is `<id>@<variant>` of a
  known row (refused saying the row has no such checkpoint). A server that is down while its Start launches a
  model is that model's: a turn naming it waits through a model switch — from the moment the switch is wanted,
  while the server still answers as the old model (whose names stay its own until it stops). A client set to one profile of a server
  must name the model that server runs (or none); a name a load balancer should take regardless goes in its
  `names`.
- **A member's grant names a model, however it is named.** `X-Vllm-Models` may carry a served name or a ref
  (`<id>`, `<id>@uncensored`): it covers the names of the server running exactly those weights — in `/v1/models`
  and for a turn, and in the member's `/lb/status` — and never the other variant. With nothing running it covers
  the catalog's names of those weights; a served name the base and its twin share is covered only by a grant of
  both (403 naming the grant otherwise).
- **The control API is `/lb/servers/<name>` and `/lb/load-balancers`; `/lb/cluster`, `/lb/cluster/estimate` and
  `/lb/clusters/…` answer 410 `route_retired` naming the route that replaced them.** A server's switch, estimate,
  saved default, KV clear and activate/deactivate are under `/lb/servers/<name>[/…]` (its `/lb/status` view carries
  the route as `switch`). New: `POST /lb/servers/<name>/attach {"load_balancer": <name>}` and `/detach`,
  `GET|POST /lb/load-balancers`, `POST|DELETE /lb/load-balancers/<name>` — changes for THIS RUN only, each checked
  by the fleet loader's own invariants (409 in their words); `GET /lb/load-balancers` returns the YAML to paste into
  the fleet file to keep them. Every relayed answer carries `X-LB-Server` and `X-LB-Load-Balancer`; `/lb/status`
  gains `load_balancers[]` (each with what it routed and refused) and `routes_changed`; `/v1/models` says each
  model's `server`, `load_balancer` and `default`. A script that posted to `/lb/cluster` posts to
  `/lb/servers/<name>`.
- **The fleet file states `servers:` and `load_balancers:`; `clusters:`, `backends:` and a cluster's `default` are
  retired.** A fleet file in the old shape is refused at boot naming the replacement. Rewrite it once — the command
  prints the same deployment in the new shape, your comments and every untouched line kept, routing exactly as
  before (exit 3: printed, and the servers named on stderr must still state `protocols`, below):
  ```sh
  cd lb && docker run --rm -v "$PWD/fleet.yml":/tmp/old.yml:ro vllm-lb:latest python -m vllm_lb.fleet migrate /tmp/old.yml > fleet.new.yml
  ```
  A classic server is now a server the broker starts (`servers.<box>-classic: {load_balancer: chat, control: broker,
  url: …, ranks: [{box: <box>}]}`); which server takes a request naming no model is its load balancer's `loose`
  order, no longer a cluster's `default: true`. The setup wizard asks for the load balancers
  (`load_balancers.names`, `load_balancer.*`, `cluster.load_balancer`, `box.backend_load_balancer`) and no longer
  asks `cluster.default`: an answer sheet that still carries it is refused naming the question.
- **A one-host server states `protocols` in the fleet file.** A cluster with `control: local` or `control: none`
  runs an image the deployment names (or one the gateway never sees), so the fleet says what it answers; a fleet file
  without the key is refused at boot naming the line to add:
  ```yaml
  servers:
    <name>:
      control: local
      protocols: [anthropic_messages, openai_chat]    # a transcription server: [openai_transcriptions]
  ```
  `migrate` cannot know the value (what an image answers is a fact of that image): it marks the line under each
  such server, names them on stderr and exits 3. Add it per server, then validate the file before the restart — in the gateway's image, with its env; 0 and one line of what it declares,
  or 78 and the loader's refusal:
  ```sh
  cd lb && docker run --rm --env-file .env -v "$PWD/fleet.new.yml":/tmp/fleet.yml:ro vllm-lb:latest python -m vllm_lb.fleet check /tmp/fleet.yml
  ```
- **`health.disk_full_pct` is required in an existing `health:` block.** A fleet file whose `health:` block predates
  it is refused at boot (`<file>: health takes …; missing disk_full_pct`) until it gets the line (a percent,
  0 < x ≤ 100; 90 is the example's):
  ```yaml
  health:
    disk_full_pct: 90
  ```
- **The LB answers `GET /auth/session` itself** (`200 {"door": "lb", "auth": "none", "why"}`) where no gate in front
  answers it first, instead of a 404; a gate's own answers are unchanged.

## [1.0.0-beta.2] — 2026-10-31

### Added
- **README screenshots in the Glass style**; the hardware view full height with every container listed.
- **Layout gallery and guide.** README shows the four layout templates side by side; `docs/guides/layout-templates.md` gives the template format, the element ids and the rules for vibe coding a template with an agent.
- **Panel styles with a deployment default.** The panel's Style menu offers `vibe` (Vibe coded), `clean` (light,
  quiet), `mono` (monospace), `glass` (translucent; follows the system light / dark) and `terminal` (green-phosphor
  CRT; reduced motion stops its cursor). Every colour, font and radius is a token; a style is one scoped sheet. Each browser's pick is kept in its `localStorage` only. The fleet file sets the default for every browser
  that has not picked one: `panel: {style: <key>}`. The LB writes it onto each page's `<html>`, so it applies before
  first paint with no extra request, and the menu tags it `default`. Picking the default clears the browser's
  choice. Setup wizard: question `panel.style`. Guide: `docs/guides/panel-styles.md`.

### Changed
- **Glass is the shipped default style.** The fleet examples, the setup answer examples and the wizard's recommendation use `panel.style: glass`; a fleet file without `panel` is refused with `style: glass` as the line to add (`vibe` keeps the original look).
- **`lb/fleet.yml` requires `panel.style`.** An existing fleet file is refused at boot until it gets these lines
  (`vibe` keeps today's look):
  ```yaml
  panel:
    style: vibe
  ```
  An unknown key is refused too, and the refusal lists the keys in `lb/vllm_lb/static/styles/index.json`.

## [1.0.0-beta] — 2026-10-30

The first public release, under Apache-2.0. It is a beta: the services are in daily production use, but the
configuration surface (fleet YAML, hardware types, the model library, the per-service `.env` files) is still settling
and may change between beta releases without a deprecation period.

### Added
- **`lb/` — the gateway (`:8010`).** One always-on load balancer in front of self-hosted vLLM / SGLang /
  TensorFold servers, speaking the Anthropic `/v1/messages` and the OpenAI `/v1/chat/completions` APIs.
  Every request is routed to a live backend; with none live it waits for one and answers 503 — never a
  stand-in model. Speech-to-text (`/v1/audio/transcriptions`) is routed by task to transcription backends only.
- **A fleet is YAML, not code.** `lb/fleet.yml` (gitignored; `lb/fleet.example.yml`, `fleet.one-host.example.yml`,
  `fleet.parallel.example.yml`, `fleet.amd-node.example.yml`) names the boxes, their cards, which card serves,
  the clusters and how each is controlled. The loader refuses a missing or unknown value by name; a retired env
  name is refused at boot naming its replacement.
- **No env number stands in for a model's or the fleet's own.** The window a broker lease declares, the seats and
  context a model is offered and the prefill budget a launch falls to come from the model library and the fleet
  file; a Start the gateway cannot size is refused naming why.
- **Engines × accelerators** (docs/design/engines.md): five axes, five libraries — model
  (`lb/vllm_lb/library/models.json`, read from config.json by `python -m vllm_lb.model_facts`), engine
  (`library/engines/*.yml` + behaviour code), accelerator (`hardware/accelerators/*.yml`: nvidia-sm121, nvidia-sm120,
  nvidia-sm86, amd-gfx1151), card type (`hardware/types/*.yml`: GB10, RTX 5090, RTX 3090, Radeon 8060S, every
  figure with its source), topology (`executors.py`: one card · TP within one host · TP across hosts). Launch
  recipes (`library/recipes.json`) and measurements keyed by engine × accelerator × TP (`library/measurements.json`)
  are separate from where a deployment staged each checkpoint (the fleet file's `checkpoints.<id>`).
- **Image matrix** `library/images/<engine>.yml`: engine × build × accelerator × platform → image. Every profile is
  resolved on the fleet's cards at load, or refused naming the missing piece; the boot log prints one `[catalog]`
  line a profile; `/lb/status` carries each profile's `resolution`. One Dockerfile per engine, BASE per accelerator
  (`deploy/images/<engine>/`, `deploy/images/build.sh`, `deploy/image-tag.sh`).
- **Unmeasured combination**: refused by default; the operator may start it explicitly sized by the config.json
  estimate (`POST /lb/cluster {"estimated": true}`, the panel's checkbox), labelled "estimated".
- **A tensor-parallel cluster from a panel.** Start / Stop a two-box TP=2 cluster over SSH (`lb/cluster/tp-rank`,
  told the topology: `CLUSTER_TP_SIZE`, `CLUSTER_NNODES`, `CLUSTER_GPUS`, `CLUSTER_LINK`, `CLUSTER_MEMORY`,
  `CLUSTER_PLATFORM`), pick the model from the library, see the per-box memory estimate before starting, and watch
  the load passes. Engines: vLLM, SGLang (+ DFlash2 draft), TensorFold native; one-host nodes also run the
  transcription engines `faster-whisper` and `nemo` behind a documented transcription-server contract.
- **Hardware telemetry on the gateway page:** per-box memory, bandwidth, compute and KV-pool tiles, modeled from
  the engine's own counters where it exposes them and labelled "not exposed" where it does not; TensorFold's
  bandwidth from a routed-expert byte model, shown as a lower bound (`≥`). GPU cards on each box (the fan turns at
  the GPU's utilisation, VRAM chips lit by used/total) and a per-box flight recorder (power, temperatures, clocks,
  CPU, network, containers; an hour of charts; `GET /lb/hardware/<box>/recorder`).
- **`lb/fleet_telemetry`**: the box-side hardware sender (stdlib only): one reader per source (nvidia-smi, amdgpu
  sysfs, /proc, thermal zones, fans, net, cgroup v2 containers), one figure table shared with the gateway's
  recorder. `lb/hw_sender` runs it.
- **Requests vs engine**: the REQUESTS card shows the gateway's and the engine's counts side by side, says why they
  differ and when the engine was read; requests that just ended stay 10 s, muted.
- **Panel layout templates** (`lb/vllm_lb/static/layout.js`, `layouts/*.json`): `default`, `compact`, `wall`,
  `column`; an edit mode, export/import as JSON. Kept in the browser's localStorage only.
- **Setup wizard for coding agents** (`SETUP.md`, `deploy/setup/questions.yml`, `render.py`): every deployment
  question asked before any file is written, a confirmed answer sheet, deterministic rendering of the config files;
  a coverage test fails when a new setting has no question.
- **Reference setups (blueprints)** (docs/design/engines.md "Blueprints", `lb/vllm_lb/blueprints.py`,
  `lb/vllm_lb/library/blueprints/*.yml`): proven setups by hardware type — a model and every knob its Start takes,
  with their source — that the setup wizard proposes as answers (`render.py --prefill`). They are reference material
  for building fleet settings, not a runtime choice: the rendered fleet holds plain settings.
- **Server-side web search for Claude Code.** The gateway answers the `web_search` server tool itself through a
  bundled SearXNG, so the native `WebSearch` works through the gateway with no client configuration.
- **A benchmark runner and swarms** (`lb/bench_runner`, `/lb/swarm/*`) with an egress policy that refuses
  LAN, CGNAT and metadata addresses.
- **No chat front-end.** A web chat is a separate project (catflops_chat); any OpenAI- or Anthropic-compatible
  client works against the gateway (`/v1/chat/completions`, `/v1/messages`).
- **`power/` — a power panel (`:8016`)**: wake-on-LAN and shutdown of the fleet's boxes, dry-run by default,
  answering only the front proxy with its secret.
- **`usage-mcp/`** — the fleet's own usage data as read-only MCP tools.
- **`deploy/`** — image recipes, staging scripts for checkpoints, a standalone one-box fleet
  (`deploy/standalone/`, systemd applier), example nginx vhosts and frpc tunnels, and `deploy/tests` (the
  publishability guards).
- **Publishability guards.** Each service's tests fail on an operator host, address, domain, home path or
  session name in shipped code, compose, examples, tests or fixtures (digest-based, so the guard itself names
  none), and on a real deployment file tracked next to its `.example`.
- `docs/guides/bring-your-own-hardware.md`.

### Security
- Every service binds `127.0.0.1` only (one documented UDP exception for display-only hardware telemetry).
- The gateway has no authentication of its own and is documented as requiring an authenticating proxy.
  Its write routes take the media type `application/json` exactly (anything else is a 415), so a cross-site page
  cannot send one as a simple request.
- Nothing ships a credential, a key or a default secret; a missing one stops the service by name.
- **Host allowlist (DNS rebinding).** Every request's `Host` must be one of the listener's loopback names at its port
  or a name in the required `LB_ALLOWED_HOSTS` (comma-separated `host[:port]`, or `loopback`), else 421; a write whose
  `Origin` is not such a name is 403. The power panel applies the same rule with `POWER_ALLOWED_HOSTS`.
