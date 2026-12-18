# One port, load balancers, servers — the design

Status: PROPOSED. Nothing here is implemented. Paths are this tree's (`lb/vllm_lb`).

Operator: "Can't simply one port serve different models so chat can access any? We need to redesign architecture and
whole abstracts so we can run server connected to default port or create new one, same for load balancers inside it."

## 1. What is wrong today (verified at e1ec5c3f)

| # | fact | where |
|---|---|---|
| 1 | One port already serves every live model BY NAME; the limit is the unnamed / loose request, which goes to one cluster only | `router.serving` |
| 2 | "Default" is a boolean on a cluster; "same model elsewhere" is a second rule; "names routed exactly" is a third, defined by subtraction | `fleet.Server.default`, `router.replicas_of`, `router.exact_models` |
| 3 | Default cluster off → 503 while another server is live; the only way out is for the client to rename its model | `proxy.forward` tail (`live elsewhere: …`) |
| 4 | A loose name (`claude-…`, `qwen3.8:latest`) can reach only the default cluster; no way to say "this name → that server" | `router.serving` |
| 5 | A server whose build has no `/v1/messages` is chosen for an Anthropic request and answers the engine's 404 | no protocol fact anywhere |
| 6 | Two kinds of server, two config sections, two code paths: `clusters:` and `backends:` (`CLUSTER` / `VLLM`) | `fleet.FLEET_KEYS`, `state.Backend.kind` |
| 7 | The panel is one tab per server; no view of "what answers which name" | `static/clusters.js` |

## 2. Domain model

```
Gateway  (one listener; every path of every protocol)
  └─ LoadBalancer*  (a named ROUTE: which names it takes, which servers answer, in what order)
       └─ Server*   (one engine on a topology, answering one URL; attached to exactly one load balancer, or none)
            └─ Box* → Card*            (unchanged)
```

| term | is | identity | replaces |
|---|---|---|---|
| Gateway | the one listener (`LB_PORT`, env) and the resolver | the deployment | — |
| LoadBalancer | a route of ONE task: `names` it claims, whether it is the task's `default`, its `loose` order (an entry is one server, or several walked as one) | fleet name | `Cluster.default`, `replicas_of`, `exact_models`, `Config.default_cluster_for` |
| Server | an engine on a topology behind one URL; `control` says who starts it | fleet name | `Cluster` and `fleet.Backend` |
| Attachment | server → load balancer (or `none`: declared, started, benchmarked, never routed) | the server's key | implicit membership |
| Protocol | an API family a build answers: `anthropic_messages`, `openai_chat`, `openai_transcriptions`, `systemone` | a word | nothing (new) |
| Route | the resolver's answer for one request: load balancer, candidate servers, or a refusal | value object | `_Route`, `Eligible`, `_Refusal` wording |
| Topology | `OneCard`, `TpOneHost`, `TpAcrossHosts` | unchanged (`executors.py`) | — |

Words: a **named** request's model is served live by some attached server. A **loose** request is every other one:
no model, a name a load balancer claims, or a name nothing claims.

Invariants (loader and runtime, one validator — `load_balancers.check`):

| invariant | refusal |
|---|---|
| a server is attached to one load balancer or `none`; the key is required | load: names the server and the line to add |
| server task = its load balancer's task | load / attach 409 |
| per task: at most one `default: true`; every load balancer says `default` | load / edit 409 |
| a claimed name belongs to one load balancer of its task; a glob is `prefix*` only; two globs may not overlap | load / edit 409 |
| every `loose` entry is a server attached to that load balancer | load / edit / detach 409 naming the list |
| a load balancer that is `default` or claims names states `loose` (a list, or `refuse`) | load |

## 3. Routing — one resolver

`load_balancers.resolve(snapshot, fleet, task, protocol, model) -> Route`, pure. `router.choose` keeps its tiers
(held, depth, penalty) and takes `Route.servers` as its pool. `serving`, `eligible`, `elsewhere`, `replicas_of`,
`exact_models`, `fleet_models`, `cluster_models` are deleted.

| step | condition | result |
|---|---|---|
| 0 | path → task and protocol | candidates = attached servers of that task |
| 1 | `model` is a candidate's — a name its `/v1/models` lists, or the catalog id of a row it serves (`Candidate.serves`: the one name resolution; a classic server listing the classic row's tag is that row's id too). A REF NAMES EXACT WEIGHTS: `<id>` is the base, `<id>@uncensored` the twin, never each other; which a server runs is, in order: the one ref it declares; the launch this gateway made (model and variant); a row its `/v1/models` matches that declares a single variant — a server declaring several variants with no launch known runs an UNKNOWN variant: no hit for either ref, 503 `model_not_served` naming it | NAMED: exactly those servers, least depth. A server that is down is waited for; one that is down AND does not speak the protocol is no hit. A server that is down WITH A LAUNCH IN FLIGHT (its view's wish: `desired` mode cluster, else `effective`) is the model being launched and no other: a turn naming it — ref or served name — waits for it through a model switch; the names it listed before are nobody's. A server STILL LIVE on the model a switch is taking it off (the wish names other weights than it was launched with: the drain) keeps its own names until it stops, and a turn naming the model being launched is its own too — NAMED with `waiting`: held for the launch, never refused and never sent while it answers as the old model |
| 2 | `model` matches a load balancer's `names` | LOOSE on that load balancer (step 5) |
| 3 | `model` is a name THE CATALOG or a server of this fleet KNOWS — any LIBRARY row's id or served name, staged in this deployment or not (`ModelCatalog.library`: what a name is does not depend on `checkpoints`; a classic server needs none) (classic rows included: `qwen3.8:latest` is the classic servers' model, not a loose name), `<id>@<variant>` of a known row, a server's `model` / `choices`, a name it lists while attached to no load balancer — and no attached server serves it | 503 `model_not_served` naming what would make it answer: `<server> can run it; start it`; for a classic server (no switch on this gateway) `<server> serves it once it is up …`; `<server> serves it but is attached to no load balancer`; `no server of this fleet can run it`; `<id> has no <variant> checkpoint`. NEVER walked loose: the client named exact weights, and a server running another model answering under that name is a substitution nobody chose. An operator who wants such a name answered by a load balancer says so in its `names` (step 2) |
| 4 | no model, or a name neither the catalog nor any server knows and nothing claims (`claude-…`) | LOOSE on the task's default load balancer; none → 400 `model_required` listing live names |
| 5 | LOOSE on load balancer L | `loose: refuse` → 400 `model_required`. Else walk L's `loose` list: the FIRST live server (speaking the protocol) takes it, with every attached server of L running the same model ref (`<id>[@variant]`, as declared — today's `replicas_of`). None live → wait for one that is starting (today's hold), else 503 `no_backend` with each listed server's state |
| 6 | protocol filter on every candidate set | NAMED, a LIVE server serves it and none speaks it → 400 `protocol_not_served` naming each server, its build, what it answers and the path asked (§5). A server stating protocols per model and serving a model of none answers no protocol (no stand-in). LOOSE: a server not speaking it is skipped as not able, said in the 503 if none is left |

Step 3 has no walk: a named model is served as named or refused, on every fleet — a client naming one profile of
a server while it runs another is told who can start it. Only a request naming no model, or a name neither
the catalog nor a server knows (step 4), goes loose.

A `loose` entry may be a list — `loose: [[pair, box-a-classic], node-a]` — whose servers are walked AS ONE (both
offered while either is ready; depth decides): how a default cluster and the classic servers have always stood
beside each other.

No silent substitution: `loose` with one entry is today's behaviour exactly. A longer list is the operator's own order,
written in the fleet file; every relayed answer carries `X-LB-Server` and `X-LB-Load-Balancer` (beside the existing `X-LB-*` headers), the request row
shows both, and the body's `model` is the server's served name. Nothing is reordered by the gateway, and a server
outside the list is never used.

Unchanged: tiers and depth within the pool, `rewrite_model` for loose requests, priority, effort, the drain, leases.

## 4. Config schema

```yaml
load_balancers:                     # NEW, required key ({} = a gateway that routes nothing)
  main:
    task: chat                      # chat | transcription | decision
    default: true                   # takes a chat request naming no model, or a name nothing claims
    names: []                       # extra names it claims: exact, or `prefix*`
    loose: [pair, node-a]           # the order a loose request walks — an entry a server, or a list of
                                    # servers walked as one ([[pair, box-a-classic], node-a]); or `refuse`
  small:
    task: chat
    default: false
    names: ["claude-haiku-*", small]
    loose: [node-a, node-b]
  speech:
    task: transcription
    default: true
    names: [whisper-1]
    loose: [stt]

servers:                            # WAS clusters: and backends:
  pair:
    load_balancer: main             # NEW, required: a load balancer's name, or `none`
    control: ssh                    # ssh | local | none | broker
    …                               # every other key as clusters.<name> today, minus `default`
  node-a: {load_balancer: main, control: local, …}
  box-a-classic:                    # WAS backends.box-a
    load_balancer: main
    control: broker                 # the broker starts it on demand; the gateway leases it
    url: http://192.0.2.10:8000
    ranks: [{box: box-a}]
```

`lb/fleet.example.yml` diff (the other example files follow):

```diff
-clusters:                           # one engine across ranks; TP is the serving cards of its ranks' boxes
+load_balancers:                     # the gateway's routes: which names each takes, and the servers that answer
+  main:
+    task: chat
+    default: true                   # a chat request naming no model, or a name nothing claims, comes here
+    names: []
+    loose: [[pair, box-a-classic, box-b-classic]]   # the order such a request walks (these three as one);
+                                    # `refuse` to demand a served name
+
+servers:                            # one engine on a topology; TP is the serving cards of its ranks' boxes
   pair:
+    load_balancer: main             # the load balancer it is attached to, or `none` (started, never routed)
     control: ssh
@@
-    # default: true                 # PER TASK (chat; transcription): …
     ranks:
       - {box: box-a, interconnect: 198.51.100.1}
       - {box: box-b, interconnect: 198.51.100.2}
-
-backends:                           # plain classic servers the LB dials: one per box, on that box's serving cards
-  box-a: {url: http://192.0.2.10:8000}
-  box-b: {url: http://192.0.2.11:8000}
+  box-a-classic: {load_balancer: main, control: broker, url: http://192.0.2.10:8000, ranks: [{box: box-a}]}
+  box-b-classic: {load_balancer: main, control: broker, url: http://192.0.2.11:8000, ranks: [{box: box-b}]}
```

Not in YAML: the port (`LB_PORT`, env — wiring). One place per value.

A server's `ranks` (above) became `boxes` on 2026-12-03, its link and interconnect stated once in its box group:
docs/design/box-groups.md (`python -m vllm_lb.fleet migrate` rewrites both steps in one run).

### Migration

| retired | where refused | words name |
|---|---|---|
| fleet `clusters:` | `fleet.RETIRED_FLEET_KEYS` | `servers:` + `load_balancers:`, and the migrate command |
| fleet `backends:` | `fleet.RETIRED_FLEET_KEYS` | `servers.<name>` with `control: broker` |
| `clusters.<n>.default` | `fleet.RETIRED_CLUSTER_KEYS` | `load_balancers.<name>.default` + `loose` |
| `POST /lb/cluster`, `/lb/clusters/<n>[/…]` | 410 `route_retired` | `/lb/servers/<n>[/…]` |
| `/lb/status` `cluster`, `clusters`, `backends[].cluster`, `declared[].blocked_by[].cluster`, a view's `declared.cluster`, `saturation.cluster_gbps` / `cluster_tflops` | removed with every in-repo reader in one change (panel, chat, power, usage-mcp, the bench scripts). One GET cannot refuse a client per key it reads, so the document ANSWERS: `retired_keys` maps each key that went to its replacement (`proxy.RETIRED_STATUS_KEYS`), for a member too. power reads a status without `server` as unknown, never "off" | `server`, `servers`, `backends[].server`, `…blocked_by[].server`, `declared.server`, `saturation.server_gbps` / `server_tflops`. `declared` (every server the fleet declares, in the run or not) keeps its name: it never said `cluster` |
| a refusal's `error.type`: `cluster_observed_only`, `cluster_unknown`, `cluster_inactive`, `cluster_blocked`, `cluster_rejected`, `cluster_active`, `cluster_unlaunchable`, `cluster_incomplete`, `cluster_not_off` | renamed in place (`lb/tests/test_server_error_types.py`): the type travels with a refusal whose words already said "server" | `server_<same>` |
| `lb/state/clusters/<n>/` (a fleet of several servers) | boot refusal naming the one `mv` — the gateway and the host applier alike (`node_control.state_path_for`) | `lb/state/servers/<n>/` |
| the gateway's `LB_CLUSTER_<X>` knobs (18: state, ssh key, hold, memory floors, start and observe timings — `config.RENAMED_SERVER_KNOBS`) | `config.RETIRED_KEYS`, at boot: "… is retired: it is named LB_SERVER_<X> now — rename … in the environment (lb/.env)" | `LB_SERVER_<X>` |

`python -m vllm_lb.fleet migrate <old fleet file>` (`fleet_migrate.py`) prints the new file: per task one load
balancer named by the task (`chat`, `transcription`), `default: true`, whose `loose` is ONE entry — the old default
cluster and (chat) the classic servers, walked as one, as they stood beside each other; every server attached to its
task's; a classic server named `<box>-classic`. THE OPERATOR'S TEXT IS EDITED, not re-emitted: every comment and
every untouched line is kept byte for byte (`fleet_migrate.rewrite`), and what comes out is read back and must be
the document the structural migration builds, or nothing is printed. A file with no lines to edit (flow-style
`clusters:`) is refused naming `migrate --plain`, which re-emits it without comments. A one-host server must state
`protocols` — a fact of its image no migration knows: each gets a marked comment line where the key goes, is named
on stderr, and the command exits 3. The operator runs it, adds those lines, runs `fleet check`, and replaces the
file; the gateway never reads the old shape.
`python -m vllm_lb.fleet check <fleet file>` is the boot's validation with no boot (the loader and the Config's
reading of it): a deploy runs it against the file it is about to restart onto.

Detach and attach are each other's inverse: a detach takes the server out of its load balancer's `loose` order
(a load balancer walks its own servers) and remembers its place; attaching it back to that load balancer returns
it there. A 503 names servers on the request's own load balancer as "live on <lb> by name only", never
"elsewhere".

The routing table's Config part is built once per (Config, catalog) (`router._config_table`); a routing question
adds only a hand-built Config's stray backends.

A Config built by hand with no load balancers (a test's) is still routed by its clusters' `default` flags
(`load_balancers.derived`); a Config read from a fleet file is routed by the file's table alone
(`fleet.routing_servers`, `router.table_of`): a server attached to `none`, and a backend the file does not name, is
in no route. Every key of a load balancer is required (`task`, `default`, `names`, `loose`): no defaults.

## 5. Protocols — a fact of the BUILD

Words: `anthropic_messages` (`/v1/messages`), `openai_chat` (`/v1/chat/completions`), `openai_transcriptions`
(`/v1/audio/transcriptions`, `/translations`), `systemone` (`/v1/systemone`: a decision model's state and typed questions
in, a probability per option out). A path of none (`/v1/completions`) is relayed unfiltered: nothing
states who answers it. `/v1/decisions` is not a word: no build has been checked to serve it.

The decision task is routed as the others are, with two differences. A decision request is JSON, so it routes by the body's
`model` (rewritten to the server's served name; no other field is added — a decision server refuses an unknown one) and
never by a multipart field. A name that is another task's model is a 400 `task_not_served` naming the task it answers
(a chat model is never offered a decision request, nor a decision model a chat one); only transcription keeps its loose
names (OpenAI audio clients send `whisper-1`). The caller's `X-Priority` becomes the body's `priority` on an engine that
reads one (vLLM) and is refused on one that does not (`catalog.ENGINE_DROPS_PRIORITY`, llama.cpp).

| piece | where |
|---|---|
| the fact, a server launched from the image matrix (`control: ssh`, `broker`) | `library/images/<engine>.yml` `builds.<build>.protocols: {value: [...], source: "..."}`, required beside `kv_evict` |
| the fact, a one-host server (`control: local`, `none`: the image is the fleet's own) | the fleet file's `protocols` on the server — a list, or `{<model id>: [...]}` where its models run different images; required there, refused elsewhere |
| shown | `/v1/models` `data[].protocols`; `/lb/status` `servers[].protocols`; a chip per server row |
| used | resolver step 6 |

Known today: TensorFold `py066` and `mia27b` (the 27B, v0.6.0) — `openai_chat` only (no `/v1/messages`); TensorFold
`native` and `inkling2`, every vLLM and SGLang build — both chat protocols; each with its source in the matrix.

| option | cost | risk | verdict |
|---|---|---|---|
| A. Refuse: 400 `protocol_not_served` naming the server, its build, what it speaks and the path to use | ~1 slice | none | **proposed, slice 2** |
| B. Translate Anthropic ↔ OpenAI in the gateway | ~700–900 lines stdlib: messages ↔ chat, SSE re-framing, tool_use ↔ tool_calls, thinking blocks, stop reasons, usage, `count_tokens` | fidelity of streamed tool calls and thinking; a second place where a turn can break | **built 2026-12-04, slice 8**: an explicit per-server opt-in in the fleet file, `translate: [anthropic_messages]` — a deployment's choice; the build's `protocols` stay its facts, and the loader refuses the opt-in unless the server answers `openai_chat` (and where it answers `anthropic_messages` itself). Named and loose requests alike; every field mapped exactly or refused 400 naming it; streamed chunk by chunk; `count_tokens` refused (`messages_via_chat.py`, its goldens `tests/test_messages_via_chat.py`) |
| C. Run a build that has it (TensorFold `native`) | a deployment change, no code | none | the fix for the two one-box nodes |

## 6. API

| route | does |
|---|---|
| `GET /v1/models` | every model a live ATTACHED server serves: `id, object, created, owned_by` (OpenAI's Model) `+ server, load_balancer, protocols, max_model_len`, `default: true` on the one an unnamed request of its task reaches now, `default_tagged` on its load balancer's tagged model — and LAST the `default` alias (`default_of`, `default_reason`, `default_tag`; §6a). With `anthropic-version`: Anthropic's page (`data[{type, id, display_name, created_at}], has_more, first_id, last_id`; `limit`, `after_id`, `before_id`) |
| `GET /v1/models/<id>` | one listed model in the client's API shape; 404 `model_not_found` / `not_found_error` |
| `POST /lb/load-balancers/<n>/default-model {"model"}` · `/default-model/clear` | tags / clears L's default model (§6a): 404 unknown L, 409 `loose: refuse`, 400 a model no attached server can run or serves; admin-only; one audit line |
| `GET /lb/status` | `+ load_balancers[]: {name, task, default, names, loose, servers, routed, refused, declared}`; `servers[]` = today's views + `load_balancer, protocols, active, blocked_by` |
| `POST /lb/servers/<n>` · `/kv/clear` · `/default` · `GET …/estimate` | today's `/lb/clusters/<n>…`, unchanged bodies (`/activate`, `/deactivate`: 410 since 2026-12-03 — every launchable server is in the run) |
| `POST /lb/servers/<n>/attach {"load_balancer": "<name>"}` · `/detach` | moves the attachment; in-flight turns finish where they are |
| `POST /lb/load-balancers {"name","task","default","names","loose"}` | creates one |
| `POST /lb/load-balancers/<n> {…}` | edits `default`, `names`, `loose` |
| `DELETE /lb/load-balancers/<n>` | only with no server attached |
| `GET /lb/board` | the Fleet board's one document: gateway box; box groups with their link and each box's facts (`kind_label`, cards, `memory_gib`/`used_gib` as its sender said them, `reachable`, box `setup`, `storage`); every recipe lit or grey with one reason, its `placements` (where it can start now: target, boxes head first, alerts, provision with bytes, `memory_gib` per box) and `blocked` (`{target, boxes, reason}` per other place); load balancers; every server with recipe, target, phase, `model`, `task`, `memory_gib`, `busy`/`seats`, `removing_at`, `switching` (a version switch under way), `can_stop`/`can_remove` and their reasons (vllm_lb/board.py) |
| `POST /lb/servers {"recipe","group","box"?,"target"?,"load_balancer"?}` | a recipe placed on a lane: placed (vllm_lb/placement.py; `target` names one, else the largest that fits), written as an ssh server with `recipe` + `target`, joined live, switched up at the target's settings: 201 `{server, target, boxes, load_balancer, routed, alerts}`. `load_balancer`: a name of its task (404 unknown, 409 another task) or null (unrouted); absent = routed only when exactly one load balancer of its task exists. Never creates one. 409 naming the holder, a box box setup has not passed, the unlit reason, a busy prep box, or the provisioning phase still needed (image/checkpoint not on the boxes). `{"recipe","placements":[{"group","box"?,"target"?}…],"load_balancer"?}` starts several in one step, all or nothing: 201 `{servers: […]}`, or 409 `placements_refused` with every refusal (`refusals[]`: placement, place, status, words) and nothing written |
| `DELETE /lb/servers/<n>` · `POST …/keep` | Remove: 202 `{removing_at, then: "remove"}`, a 10 s server-side Undo (`keep`, or a Start — a Start always cancels a pending removal, also past the deadline); at the deadline the server — from a recipe or written by hand, one path — is stopped, then removed from the file once off, its state archived to `lb/state/removed/<n>.<UTC>Z/`; broker / observed servers: 409. Stop is the switch's off (`POST /lb/servers/<n> {"enabled": false}`): the entry stays |
| `POST /lb/servers/<n>/retry` · `/label {"label"}` · `/move {"group","box"?}` | a failed/stalled server restarted at its selection; its display name (in place, no restart); a recipe server moved to another lane with its settings, the old one binned with Undo (`keep` on it bins the new one) |
| `POST /lb/fleet/reload` | reads the fleet file again after a hand edit and takes it live, no restart: `{changed}`; 409 in the loader's words, or the swap's refusal (a running server's launch changed, a classic server or the catalog's checkpoints changed: a restart's) |

### 6a. The default model tag (vllm_lb/default_model.py; operator 2026-12-05)

"Tag would be nice, once tagged, it should be default forever till changed or offline, then take first not offline
one." One tag per load balancer, kept in the LB's state directory (`<state>/default-model.json`), set from the grid's
row head ("Make default" / "Default ★"). Step 5 asks it first:

| case | the request goes to | said as |
|---|---|---|
| tagged model READY (live, held) on an attached server, speaking the protocol | that server | `X-Fleet-Default: tagged; model=<m>` |
| tagged, and offline | the first ready server of `loose` (the operator's written order) | `substitute; model=<served>; tagged=<tag>` + `/v1/models` `default_reason`, `/lb/status` `default_model`, the row head's title |
| no tag | the first ready server of `loose` | `rule; model=<served>` |
| tag file unreadable | the first ready server of `loose` | `tag_unreadable; model=<served>` + `/lb/status` `error`, a clear control in the grid |
| nothing ready | waited for (the tagged model's servers first; a member's alias turn too), then 503 in the API's error shape (vllm_lb/api_errors.py): OpenAI `{"error":{"message","type","param","code"}}`, Anthropic `{"type":"error","error":{"type","message","details":{"error_code"}}}` — `overloaded_error` only when worth retrying (`no_backend`/`draining` without `x-should-retry: false`), else `api_error` | — |

The header is sent for every LOOSE choice (no model, the alias, a claimed name, a name nothing knows such as `claude-*`),
from the Route that chose the backend (kept on the turn), values quoted RFC 8941-style where needed. The alias follows
the client's protocol (an Anthropic listing: a server answering `anthropic_messages`); `/lb/status`
`default_model.<lb>.protocols` says it per protocol. A tag goes with its load balancer (cleared when it is deleted or
leaves the fleet file).

The `default` alias is a request naming no model; the engine is sent its own served name, so the answer's `model` is
the real one, streamed or not. A member's alias turn is held to their grant as the model it reaches.

Every write runs `load_balancers.check` on the whole resulting set and answers 409 with its words. Writes are admin-only
(`roles`), as the switch is.

Refusals a client can meet:

| code | type | when |
|---|---|---|
| 400 | `model_required` | loose request, no default load balancer, or `loose: refuse` — lists live names |
| 400 | `protocol_not_served` | a named model whose servers do not speak the path's protocol |
| 503 | `model_not_served` | a fleet model no server runs now — each capable server's state |
| 503 | `no_backend` | the walked list has nothing live — each listed server's state and why skipped |

## 7. Panel

Desktop — the server tabs become a board; the server detail below is today's card, unchanged:

```
┌ GATEWAY :<port>  anthropic · openai · audio      5 models live · 3 in flight · 0 queued ──────────────────┐
├ LOAD BALANCERS ──────────────────────────────────────────────────────────────────────────── [+ new] ─────┤
│ ┌ main  chat  DEFAULT ───────────────── 42 req/5m · 0 refused ┐ ┌ small  chat ────────── 7 req/5m ──────┐ │
│ │ names  —                                    loose 1→2 [edit]│ │ names claude-haiku-* small   [edit]   │ │
│ │ 1 ● pair    qwen3.8-27b  TP2  A O   3/12 seats  q0  61 t/s ⋮│ │ 1 ● node-b flash-next  O   1/4  q0  ⋮ │ │
│ │ 2 ● node-a  flash-next   1×   · O   0/4  seats  q0   0 t/s ⋮│ │                                       │ │
│ │ ○ box-a-classic  off                                [start] │ │ [+ attach a server]                   │ │
│ └─────────────────────────────────────────────────────────────┘ └───────────────────────────────────────┘ │
│ ┌ speech  transcription  DEFAULT ─── 0 req/5m ┐  ┌ NOT ATTACHED ───────────────────────────────────────┐ │
│ │ 1 ● stt  parakeet  O  0/2 seats  q0        ⋮│  │ ○ gui  off  mai-ui-2b             [start] [attach ▾]│ │
│ └─────────────────────────────────────────────┘  └─────────────────────────────────────────────────────┘ │
├ SERVER pair ─ (the selected row: today's server card, engine tiles, requests) ───────────────────────────┤
```

Row: order in `loose` (blank = named requests only) · state dot · name · model · topology · protocol chips (A / O /
T; a missing one dimmed with the build's reason on hover) · seats used/total · queue · tok/s · `⋮` = start / stop /
detach from <lb> ("keeps running, takes no requests via <lb>") / move to… (take out of the run: retired 2026-12-03,
every launchable server is in it). `[edit]` = names as chips, `loose` reordered with up/down buttons (keyboard and
touch), default toggle; Delete apart from Save / Cancel — disabled, the reason written under it, while servers are attached,
otherwise armed by the first press and confirmed by the second. A refusal stays on the card until its next action. A load balancer edited in this run shows
`differs from the fleet file` with `Copy YAML`.

Mobile (≤ 640 px) — cards stack, a row is two lines, the detail is a full-height sheet:

```
┌ GATEWAY  5 live · 3 in flight ┐
┌ main  chat  DEFAULT        ⋮ ┐
│ 42 req/5m · loose 1→2        │
│ 1 ● pair            3/12  q0 │
│   qwen3.8-27b TP2 A O 61 t/s │
│ 2 ● node-a           0/4  q0 │
│   flash-next 1× · O    0 t/s │
│ [+ attach]                   │
└──────────────────────────────┘
┌ small  chat                ⋮ ┐ …
┌ NOT ATTACHED (1)             ┐ …
```

Flows:

| flow | steps | call |
|---|---|---|
| start / stop | row `⋮` or the detail card's switch | `POST /lb/servers/<n>` |
| attach / move | row `⋮` → load balancer list (other tasks disabled, with why) | `/attach` |
| detach | row `⋮`; refused while it is in `loose` — the card opens `[edit]` | `/detach` |
| create | `[+ new]`: name, task, default, names; empty until a server is attached | `POST /lb/load-balancers` |
| edit / delete | card `[edit]` / `⋮` | `POST` / `DELETE` |
| start a declared server | NOT ATTACHED or its load balancer's off row → `[start]` | `POST /lb/servers/<n>` (activate: retired 2026-12-03) |

Retired (2026-12-03): the load-balancer cards (`static/load_balancers.js` + `.css`) and the launcher window
(its own script and sheet) were replaced by the Fleet board (`static/fleet_board.js` + `.css`, one SVG card in the servers
tile, read from `GET /lb/board`; `tests/fleet_board.node.js`, `tests/test_fleet_board_page.py`). The board draws every
load balancer with its servers, starts a model by placing it, and makes each write below through the same routes.
What follows was the cards' build, kept for the decisions it records. As built: `static/load_balancers.js` + `load_balancers.css` (the board; self-contained like `clusters.js`), in the
servers tile (`data-ly="tabs"`) so every layout places it; both in the stamp loop of `lb/Dockerfile`; every colour,
size and radius a token, so each style re-values it. `clusters.js` stays: the tabs are still what SELECTS the server
drawn below (a row's name selects through `selectTab`), and starting a server with a model of one's choosing was the
launcher's (retired with the cards: now the board's "+ Add recipe"). A row's Start / Stop is the server's switch with its stored settings. The card counts are this run's
totals (`routed`, `refused`), not a 5-minute rate, and a row shows seats and queue but no tok/s — `/lb/status`
states neither per load balancer nor per row. `/lb/status` states each server's `task` (servers, declared,
backends) so a row is offered only the load balancers of its task.

A row's ⋮ is a DISCLOSURE of plain buttons (`aria-expanded` + `aria-controls`; Tab moves, Escape closes and returns
the focus), not an ARIA menu; each button has an id, so a poll that repaints the card keeps the focus, and one that
cannot be taken is disabled with its reason written under it. Figures carry their unit and number ("1 server live",
"3/12 seats · 1 queued", "TP1" as the server's card writes it). A model is drawn from ONE source — the catalog row's
label, the title its whole label and id — whether the fleet entry, a running server or a classic tag named it. The
rows are the status's: `models` (what a Start may choose) and each declared server's `model_row` (its ref, label,
served name: every task's). A server in the run is named by what it SERVES — `servers.<name>.serves.row`, the row
of the one ref its head runs or is launching by the routing rules (`router.ref_of`): base weights or a twin — and by
the model's own label where that variant is not known; its declared row names it only while it is out of the run. At phone width the name wraps rather than be cut. The order's moves are words (up, down, join, split, out), one line at any width. A row's refusal goes at its next
action or when a later status shows what the action asked (attached there, running, …). The YAML panel has its
close, and goes once the routes are the fleet file's again.

## Endpoints — a port per load balancer (2026-12-04)

Operator, 2026-12-04: "why can't connect anyway, no load balancer, no details about load balancer ports etc?" and
"how to setup custom port on each new load balancer loaded? It should be doable". A load balancer was only a route
inside the main port; now each may state its own.

| where | what | checked |
|---|---|---|
| fleet `load_balancers.<name>.port` | an int, or `none` (required: "no endpoint" is written down) | loader: a TCP port; `check`: one port, one load balancer |
| lb/.env `LB_LISTEN_PORT` | the main port; compose publishes it and sets the container's `LB_LISTEN=0.0.0.0:<port>` (no code or compose default) | boot: LB_LISTEN required |
| lb/.env `LB_ENDPOINT_PORTS` | `first-last`, published by compose in ONE line | boot: required; never holds LB_LISTEN's port; every load balancer's port inside it, not LB_HW_PORT — at boot and on every swap (`Config.with_fleet`) |
| lb/.env `LB_ENDPOINT_BIND` | the IP compose publishes the range on — who can reach an endpoint | boot: an IP |
| lb/.env `LB_ENDPOINT_URLS` | `network=scheme://host,…`: the panel's URLs, and the hosts each port answers to at that port | boot: no port, no path, each network once |

ROUTING. A request on a load balancer's port is resolved with `lb=<name>` (`load_balancers.resolve`): that load
balancer's task (another task's path: `task_not_served`), its servers for a served name, its `loose` order for everything
else — no claim and no default moves it. A model only ANOTHER load balancer serves: `model_not_served` (503) in the
words a model nobody there runs gets, naming no other load balancer or port (security review 2026-12-04: a LAN client
must not learn the others); never relayed across. `GET /v1/models` there lists what a request there reaches.

THE PORT SERVES THE INFERENCE API ONLY: GET /v1/models, /healthz, and POST of exactly the protocols' stated paths
(protocols.PATHS, matched on the raw path). Everything else is 404 `endpoint_inference_only`; the panel and /lb/ stay
on the main port. WHAT ONE LAN CLIENT CAN HOLD (endpoints.py constants; the main port keeps none): a body of 32 MiB
(413 `body_too_large`, chunked included), 60 s per client-socket read or write, 64 connections per port (503
`too_many_connections`, never a thread). No priority: `X-Priority` or a body `priority` is 400 `priority_not_allowed`. A JSON path needs `Content-Type: application/json` (415 `json_required`); chunked framing is bounded (a 128-byte size line, 16 trailers of 1 KiB: 400 `bad_chunked_body`) a chunk size is 1-16 hex digits and a body at most 4096 chunks; the whole request — headers and body, counted from when the gateway starts waiting for it — must arrive within 120 s (408 `request_too_slow` / `body_too_slow`). A reply carries `X-LB-Load-Balancer` and no backend, box or server header; a 503 `no_backend` is plain words.
An error body names no backend address (the log does). LB_ENDPOINT_PORTS starts at 1024 or above. Each listener has its own Host allowlist (the
loopback names at its port, and LB_ALLOWED_HOSTS entries with that port).

LIVE. A board write (POST /lb/load-balancers {name, task, port} or /lb/load-balancers/<name> {port}) goes through the
one fleet write: `plan_fleet` BINDS a new port before anything is written (a port the host refuses: 409
`port_unavailable`, the host's reason, nothing written); `apply_fleet` closes a port no load balancer states any more
(turns in flight on it run to their end). No restart, no compose edit: the range is published up front.

PANEL. Each load balancer's `endpoint` (GET /lb/board, /lb/load-balancers): its port, `bind`, per configured network
its URL, OpenAI base URL and ANTHROPIC_BASE_URL — or `missing` ("no endpoint: set a port …"). `endpoints` on the board:
the range, where it is published, its lowest free port ("+ New" prefills it). The runner's tab shows it with the port
input right there; the board's load balancer details show the same block.

EXPOSURE is the operator's choice (LB_ENDPOINT_BIND); the gateway has no sign-in of its own. lb/.env.example says what
each address exposes.

## The context window — per (load balancer, model), read from its servers, then recorded (2026-12-05)

Operator: "ensure load balancer model has always same context, so new scaled server doesn't scale with smaller context
accidentally, so context is per load balancer, not per server" — then "Can't we use context from API based on model
loaded?". One conversation is spread over a load balancer's servers, so a replica at another window fails the turn that
lands on it. Nothing is configured: the window is read, then RECORDED and sticky (review 3). Code: `lb/vllm_lb/lb_window.py`
(`WindowRecords`, `reconcile`, `assess`), `load_balancers.held`.

| | |
|---|---|
| scope | per (load balancer, MODEL): a named request reaches only that model's servers, so models on one load balancer never share a conversation; `<id>` and `<id>@variant` are one model; unnamed traffic gets the default model's window |
| recorded | `<state>/context-windows.json` (atomic): `{"<lb>\t<model>": {context_length, established_by, how, at}}`. SET by the first server of the model serving a readable window (`served`; several first servers: the longest-serving by engine start — `/metrics process_start_time_seconds`, else the view's `up_since`, else name), by a start onto a model with nothing live (`start`, pending), or by the operator (`operator`: POST `/lb/load-balancers/<lb>/window {model, context_length}`, admin; grid "window" control on the row head, "Set window to W"). KEPT while any live, pending or not-yet-probed server of the model is attached — a holder restart, crash, probe blip or gateway restart never moves it. MOVES only when none is left for 3 keeper passes and 30 s (`DROP_PASSES`, `DROP_AFTER_S`; the next server's window becomes it) or by the operator; `operator` records are never dropped by the keeper (POST `.../window/clear` removes one). The POST canonicalizes the model (served name → catalog id), refuses a model no attached server is configured for and a window above the model's max, and answers `held_out`. A renamed load balancer re-derives its window (records are keyed by its name). A failed records write never fails a committed start: `/lb/status window_records_write_error`, retried every pass A `control: broker` server never sets or keeps it; `control: none` does. An unreadable file: every start refused naming it, `/lb/status window_records_error`; never written over |
| verify | a live server at another window — a newcomer, or one nobody can know — is not routed to (`off_window`): both numbers, who established it, and the way back for its owner (start it again; a broker's: relaunch it there, or detach). The incumbents are never held out |
| launch | EVERY start — the holder's own too — is judged against the record (none yet: what the keeper records next). Its own value (start body → stored settings → fleet launch / recipe target; a pair's stored selection) is compared, never overwritten: another → 409 `context_window_fixed` naming both and where its own is stated (held by a pending start: "or stop <it>"). None of its own → it runs the window. A drop states the window in its switch settings. A Stop / a stored wish / a render is never judged; a Stop never takes the start lock |
| races | every start under `Proxy._window_lock`; every start on its way up holds its window as pending (`_pending_by_model`), read from stored state (up-wishes of servers not yet live, provisioning job files, a start just written) — survives a gateway restart |
| unknown | no record, and the longest-serving live server's window nobody can know: the window IS unknown (never handed to a junior) → starts 409 `context_window_unknown`; juniors that disagree with each other are all held out (`disagreement`). An unreadable stored wish → 409 `intent_unreadable` (never read as none) |
| refuse | a start / drop / Start 2 / pair Start that cannot hold the window: 409 `context_window_unfit` before anything is written — server, box, load balancer, window, `established_by`, what fits (model max, recipe's tested max — one source for node and pair, the engine's fit). A pair with no catalog row: refused. No clamp |
| say | `/v1/models` `max_model_len_source: load_balancer`; `/lb/status` `load_balancers[].windows` = `[{model, context_length, server, how, pending, pending_age_s, why}]`; `servers.<n>.window` `{model, context_length, established_by, pending, unfit, fixed, own, model_window}`; the grid row head shows its model's window ("(starting)" while pending); the pill and Start hover say `fixed` / `unfit`; "Start at W" / "Restart at W" are explicit, labelled operator actions — a plain Start / Restart sends no window; fit verdicts are cached by what was judged (`lb_window.Verdicts`, bounded); the board greys a place that cannot hold it; grid "262,144 ctx" / "no window yet" (hover: why); the stopped pill and Start's hover say `unfit`; the settings editor's context is read-only while one is established |

## 8. Test plan (each written failing first)

| file | pins |
|---|---|
| `tests/test_load_balancers.py` | `resolve` as a table: steps 1–6 × task × protocol; one server in `loose` = today; order; same-model replicas; every refusal's words |
| `tests/test_load_balancer_invariants.py` | `check`: each §2 invariant, at load and through each write |
| `tests/test_fleet_servers.py` | the new keys; `control: broker`; `RETIRED_FLEET_KEYS` / `RETIRED_CLUSTER_KEYS` words; every example file loads |
| `tests/test_fleet_migrate.py` | `migrate` output for each old example; routing equivalence over today's cases (`test_cluster_routing`, `test_parallel_clusters_audit`, `test_router`) |
| `tests/test_protocols.py` | matrix `protocols` required and sourced; step 6; `/v1/models` and status fields |
| `tests/test_lb_api.py` | attach / detach / create / edit / delete; 409s; 410 on retired routes; admin-only; `X-LB-Server` / `X-LB-Load-Balancer` headers |
| `tests/fleet_board.node.js`, `tests/test_fleet_board_page.py` (were `load_balancers.node.js`, `test_load_balancers_page.py`) | board render from a `/lb/board` fixture, tab order, placing, refusals verbatim; the Playwright audit at 390 and 1440 px |
| `deploy/tests/test_setup.py` | a question per new key (`load_balancers.names`, `lb.task`, `lb.default`, `lb.names`, `lb.loose`, `server.load_balancer`) |
| existing | `test_pair_launch_golden` byte-identical; publishability and hardware guards; chat, power, usage-mcp suites after their reader change |

## 9. Slices

| # | change | behaviour change | size |
|---|---|---|---|
| 1 | this document | none | S |
| 2 | protocols: matrix fact, resolver filter in today's router, 400 `protocol_not_served`, `/v1/models` field | an Anthropic request to an OpenAI-only server is refused with the reason, not a 404 | S |
| 3 | `load_balancers.py` (model, `check`, `resolve`, `derived`); `router.route` is the one question; the table is built from today's `default` flags (`router.table_of`) | none — old tests green; from 4 the fleet file states the table and `derived` is what `migrate` prints | M |
| 4 | fleet schema: `load_balancers:` + `servers:`, `control: broker`, retired keys, `migrate`, examples, setup questions | new config; `names`, multi-server `loose`, `refuse` become available | L |
| 5 | API: `/lb/servers/*`, `/lb/load-balancers/*`, status keys, `X-LB-Server` / `X-LB-Load-Balancer`, 410s; chat, power, usage-mcp readers | new routes | M |
| 6 | panel board, desktop and mobile | new UI | L |
| 7 | rename `cluster` → `server` in code, state dir, env (`RETIRED_KEYS`) | none | L, mechanical |
| 8 | Anthropic ↔ OpenAI translation, per-server opt-in `translate` (§10 D2) — built 2026-12-04 | per-server opt-in | L |

Deploy order for a live fleet: 2 needs `protocols` on every `control: local` / `none` server (refused at boot
naming the line); 3 needs nothing; 4 needs the fleet file migrated first (it refuses the old one by
design); 7 needs the state dir moved and env renamed, each named by its refusal.

## 10. Decisions for the operator

| # | decision | proposed | alternative |
|---|---|---|---|
| D1 | May `loose` list several servers (first live takes the request)? It is the operator's written order, labelled on every answer — but it does send an unnamed turn to another model when the first is off | yes | one server only (today); the pair off stays a 503 |
| D2 | A server without `/v1/messages` | refuse (A) + run the native build on the nodes (C) | also build the translator (B, slice 8) — **decided 2026-12-04: B, opt-in per server.** The operator chose to focus on TensorFold, whose 27B build answers `/v1/chat/completions` only, and Claude Code (and the web chat) need `/v1/messages`. A stays for every server not opted in |
| D3 | Load balancers created or edited in the panel | this run only, `Copy YAML` to keep them (the 2026-10-17 "+ is current run only" rule) | persisted in `lb/state/` over the fleet file — a second place for one value |
| D4 | "connected to default port or create new one" | one port; a "new one" is a new load balancer | extra listeners, each bound to a set of load balancers (ports in env) |
| D5 | Classic `backends:` | fold into `servers:` as `control: broker` (slice 4) | leave `backends:` as it is |
| D6 | Rename `cluster` → `server` in code, state and env (slice 7) | do it last, alone | keep `cluster` inside, `server` on every surface |
| D7 | A fleet with no default load balancer for a task | allowed: unnamed → 400 `model_required` | require one per task |

As built, D6 is the alternative: **`server` on every surface, `cluster` inside the code.** The surfaces — the fleet
file, the env (`LB_SERVER_<X>`), the state directory (`lb/state/servers/`), the routes (`/lb/servers/<n>`), the
status document (`server`, `servers`, `backends[].server`), the panel and these docs — say `server`. The gateway's own
identifiers (`cluster.py`, `cluster_loop.py`, `Config.cluster_*`, `Hub.cluster_views`, the panel's `clusters.js` and
its `cluster-*` element ids) keep the word: renaming them changes no behaviour and no surface. Three other things are
called `cluster` and are NOT the fleet's server, so they keep the name on a surface too:

- **the `cluster` ServingMode** (against `classic`): a catalog row's `launch.cluster`, the status's `models.cluster`,
  a stored switch's `mode: cluster`, a backend's `kind: cluster` and the `X-LB-Kind` header, the measurements' keys;
- **tp-rank's box side**: the `CLUSTER_*` environment of a rank container and the `lb/cluster/` scripts that run on a
  box — the tensor-parallel cluster of ranks ONE server is made of;
- **the docker labels** of a running rank container, `lb.cluster.gen`, `lb.cluster.model_choice` and
  `catflops.server`, which the gateway reads back to adopt what is already running. `catflops.server` is the
  fleet name of the server that launched the rank: one container name serves every ssh server (the boxes' GPU guard
  allows only it), so a server acts only on ranks carrying its own name; an unlabeled rank belongs to the one server
  whose switch holds those boxes in mode cluster, else to none ("unlabeled rank: restart it from its server").

What a person reads says `server` too: the gateway's refusals and state lines, the panel's pages, the feed's chip,
the power dialog (`lb/tests/test_ui_says_server.py` reads every sentence of the panel's pages). Kept: log lines
(`[cluster] …`, grepped by tag), sentences about the ServingMode ("a cluster LaunchProfile"), the migration tool's
words for the old `clusters:` shape, messages that name the internal `cluster_*` fields, the host applier's
`--cluster` flag, and the panel's Fleet section — the fleet's boxes, not a server.

Not renamed, each a record or a name others already hold: the `cluster` field of a recorded perf window and of a
lease's inputs, the event kind `cluster.state`, the Prometheus names `fleet_cluster_state` and the `cluster` label.

## A member's grant

`X-Vllm-Models` names models, and a grant names a model however it is named — a served name, a catalog id, a ref
(`<id>@<variant>`). `roles.coverage` is the one answer a member's turn (403 `model_not_granted`), `/v1/models` and
`/lb/status` ask, and it covers the names of EXACTLY the weights granted, never base ↔ twin:

- the granted name itself;
- another name of a server that holds a granted name now (`router.names_now` — `Candidate.names`, the resolution
  routing asks): a running server says which weights a name is;
- with no server to say, the catalog's names of those weights (`router.weights_of`): an id or ref names itself, a
  served name every variant served under it. A name is covered when every set of weights it names is granted — so
  while nothing runs, a served name the base and the twin share is covered only by a grant of BOTH variants (or of
  that name itself); a grant of one is refused 403 naming the grant and the variant it covers.

After a server is chosen the turn is sent only if that server holds the name asked AND a granted name.
