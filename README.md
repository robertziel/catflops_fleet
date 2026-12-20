<div align="center">

<img src="docs/images/catflops-fleet.svg" width="440" alt="CatFlops Fleet">

# catflops_fleet

**An always-on gateway and control panel for the LLM servers you run yourself.**

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](#quickstart)
[![Docker](https://img.shields.io/badge/docker-compose%20v2-2496ED.svg)](#quickstart)
[![Version: 0.1.0](https://img.shields.io/badge/version-0.1.0-orange.svg)](CHANGELOG.md)
[![Agent friendly](https://img.shields.io/badge/🤖%20agent-friendly-8A2BE2.svg)](#set-it-up-with-an-agent)

[Quickstart](#quickstart) · [How it works](#how-it-works) · [Docs](#documentation) · [License](#license)

</div>

catflops_fleet sits in front of self-hosted vLLM, SGLang and TensorFold servers and speaks both the
Anthropic `/v1/messages` and the OpenAI `/v1/chat/completions` APIs, so Claude Code, OpenAI-style clients and
any chat front-end share one endpoint. A panel on the gateway starts and stops a two-box tensor-parallel
cluster, shows what each box's memory, bandwidth and compute are doing, and answers Claude Code's server-side
web search itself. **This repository runs no inference engine**: it routes to the servers you name.

> **No authentication is implemented.** No service here signs users in or checks who is calling: anyone who can
> reach the gateway (`:8010`), its panel or usage-mcp can send requests, start or stop models and kill requests.
> The power panel only accepts requests carrying your proxy's shared secret (`X-Power-Gate`) — a check that the
> request came through your proxy, not a sign-in. Everything binds `127.0.0.1` for that reason. Before any other machine can reach it, put your own authenticating reverse proxy in front
> ([Security model](#security-model--read-before-you-expose-anything)).

> **0.x.** One fleet runs every service here in production daily, but the configuration surface (the fleet
> YAML, the hardware types, the per-service `.env` files) is still settling and may change between minor versions.

- **One endpoint, two APIs.** Anthropic and OpenAI wire formats, streaming, tool use, server tools.
- **A fleet is YAML, not code.** Boxes, cards, clusters and who controls them live in one gitignored file;
  nothing about your hardware is compiled in, and a missing value stops the service by name.
- **No fallbacks.** No backend live means 503 with the reason — never a stand-in model or a cached number.
- **No auth built in; everything binds `127.0.0.1`.** You put your own authenticating proxy in front.

![The panel at work, filmed: requests streaming on three one-box TensorFold servers; a Scale onto the free box-d, its start step by step (load, warm up, serve) until it serves; the board opened full size from the dock; box-d's flight recorder opened and expanded](docs/images/fleet.gif)

The main page — the **boxes** on top (CPU, GPU and memory, each with its flight-recorder strip; the fleet's totals beside them), under them the **grid**:
one row per model, one column per box, each cell that model's server on that box — its engine card when it serves
(generated, prefill and prompt tok/s, the queue against its seats, KV, its live requests), its start step by step
while it loads, or a **+** that starts (Scale) it there. The dock at the bottom left counts what is on, per load balancer
and box:

![The main page: the fleet's totals at the left (boxes on, memory, GPU power now); four boxes as CPU and GPU cards with memory rings and their flight-recorder strips; the grid's first row, a model tagged Default on the chat load balancer, serving on box-a and box-b with generated, prefill and prompt tok/s, queue, KV and the live requests streaming; Scale on the free boxes; the dock with 3 of 4 servers on](docs/images/panel.webp)

<table>
  <tr>
    <td align="center" width="50%"><a href="docs/images/board.webp"><img src="docs/images/board.webp" alt="The board, opened from the dock: the gateway's box-c with the load balancers chat and agents and its own server inkling2, wired to the pair group's two boxes and box-d; each box's memory, the servers on them with their seats in use, the pair off"></a><br><b>The board</b> — who answers on which load balancer, on which box</td>
    <td align="center" width="50%"><a href="docs/images/recorder.webp"><img src="docs/images/recorder.webp" alt="A box's flight recorder expanded: GPU and CPU temperature, fan, GPU power, throttle, GPU and CPU clock, CPU utilisation, network in and out over the last hour and the last ten minutes, and the containers by RAM"></a><br><b>Flight recorder</b> — a box's last hour, from its own telemetry sender</td>
  </tr>
</table>

Each box's **flight recorder** opens under its card — the last hour of power, temperatures, clocks, CPU, network and
the containers it runs, from the box's own telemetry sender (`lb/fleet_telemetry`) — and expands to every figure's
graphs. On a phone the page is one column:

<p align="center"><a href="docs/images/phone.webp"><img src="docs/images/phone.webp" width="300" alt="The main page on a phone: the activity feed, then box-a's card with its CPU, GPU and memory and its recorder strip, the dock below"></a></p>

The panel's arrangement is yours: **Layout** in the header picks a template (`lb/vllm_lb/static/layouts/*.json` —
`default`, `compact`, `wall`, `column`; `index.json` names them, the first is what a fresh browser gets) or opens
edit mode — drag a tile's grip, or its arrows (keyboard and touch), full/half width, hide, column widths, more
rows and columns — and exports/imports the arrangement as JSON. The server stores none of it: the chosen template
and the arrangement live in that browser's `localStorage`, and a browser that keeps nothing says so.

<table>
  <tr>
    <td align="center" width="25%"><a href="docs/images/layout-default.webp"><img src="docs/images/layout-default.webp" alt="Default layout: activity, the fleet's boxes and grid, the server tabs at the foot"></a><br><b>Default</b></td>
    <td align="center" width="25%"><a href="docs/images/layout-compact.webp"><img src="docs/images/layout-compact.webp" alt="Compact layout: activity, then the server tabs, the fleet below them"></a><br><b>Compact</b></td>
    <td align="center" width="25%"><a href="docs/images/layout-wall.webp"><img src="docs/images/layout-wall.webp" alt="Wall layout: activity and the fleet's boxes on top, the server tabs at the foot"></a><br><b>Wall</b></td>
    <td align="center" width="25%"><a href="docs/images/layout-column.webp"><img src="docs/images/layout-column.webp" alt="Column layout: one column in a phone's order: activity, tabs, then the fleet"></a><br><b>Column</b></td>
  </tr>
</table>

Every picture here is taken by `deploy/readme-images/build` from a demo fleet at work — synthetic boxes, simulated
engines and clients, nothing reached ([deploy/readme-images/](deploy/readme-images/)).

Your own template — the format, the element ids, and the rules for vibe coding one with an agent:
[docs/guides/layout-templates.md](docs/guides/layout-templates.md).

---

## Contents

- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [Servers, load balancers and networks](#servers-load-balancers-and-networks): diagrams
- [Recipes](#recipes): [the supported recipes](#supported-recipes), the directory, its blocks, a run, the standard
- [The services](#the-services)
- [Configuration](#configuration)
- [The tensor-parallel pair](#the-tensor-parallel-pair)
- [broker_parrot is opt-in](#broker_parrot-is-opt-in--lb_broker_enabled)
- [Security model](#security-model--read-before-you-expose-anything)
- [Set it up with an agent](#set-it-up-with-an-agent): one prompt, the reference `SETUP.md`
- [Tests](#tests) · [Documentation](#documentation) · [Contributing](#contributing) · [License](#license)

---

## Quickstart

Needs: Docker with Compose v2, and at least one vLLM (or SGLang) server reachable over HTTP. No GPU is
needed where the gateway runs. broker_parrot (below) is **not** needed: it is off unless you turn it on.

```sh
git clone https://github.com/robertziel/catflops_fleet && cd catflops_fleet
cp lb/.env.example lb/.env && chmod 600 lb/.env
# in lb/.env:
#   SEARXNG_SECRET=<openssl rand -hex 32>                      (required)
#   LB_ALLOWED_HOSTS=loopback      (required: the names it answers to beyond 127.0.0.1:8010 — lb/.env.example)
mkdir -p lb/fleet && cp lb/fleet.example.yml lb/fleet/fleet.yml   # your boxes, their cards, the cluster and classic servers (YAML)
cd lb && docker compose up -d --build --wait
curl -s http://127.0.0.1:8010/lb/status | head -c 400; echo
```

Point clients at `http://127.0.0.1:8010` — Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8010`;
OpenAI clients: base URL `http://127.0.0.1:8010/v1`. The gateway page is `http://127.0.0.1:8010/`.
Every knob is listed, with its default, in `lb/.env.example`; every box, card and cluster in
`lb/fleet.example.yml` (a one-box fleet: `lb/fleet.one-host.example.yml`; a discrete-GPU node:
`lb/fleet.amd-node.example.yml`).

**A chat front-end is a separate project**, catflops_chat: this repository ships none. Any OpenAI- or
Anthropic-compatible client works against the gateway (`:8010`, `/v1/chat/completions` and `/v1/messages`) —
Claude Code, the OpenAI and Anthropic SDKs, `curl`, or a web chat of your own pointed at it.

## How it works

![Architecture: clients reach vllm-lb through your own proxy; vllm-lb routes to a TP=2 pair started over SSH and to classic one-box servers, reads the fleet file and catalog, uses SearXNG for web search; vllm-power wakes and shuts boxes; usage-mcp serves the gateway's state to AI assistants; broker_parrot is optional](docs/images/architecture.svg)

- **Routing.** Every request goes to a live backend the fleet file names; the `model` in the request is
  rewritten to what that backend serves. With nothing live the gateway waits (`LB_ADMISSION_WAIT_S`) and then
  answers 503 with the reason. `/lb/status` shows backends, demand and — with the broker on — leases.
- **The panel's feed.** `/lb/stream` is the same status as Server-Sent Events: the document whole once, then
  after every control tick (1 s) only what changed. The panel follows it; behind nginx it needs no extra config
  (the reply carries `X-Accel-Buffering: no`).
- **The pair.** One switch on the panel (or `POST /lb/servers/<name>`) runs a model tensor-parallel across two boxes.
  The gateway picks the model from its library (`lb/vllm_lb/library`: models, recipes, measurements), RESOLVES
  it on the cluster's cards — engine × accelerator × platform → image, or a refusal naming the missing piece —
  asks each box whether it HAS the checkpoint (`checkpoints` in the fleet file), estimates the per-box memory
  cost before starting, starts one rank per box by running `lb/cluster/tp-rank` over SSH (told the topology as
  facts), and routes to the pair once its head answers `/health`.
- **Five axes, five libraries.** Model (read from its `config.json`), engine (capabilities as YAML, behaviour
  as code), accelerator (what kernels target: `hardware/accelerators`), card type (one product:
  `hardware/types`), topology (one card · TP within a host · TP across hosts). An image is the matrix's for
  engine × build × accelerator × platform; a model never measured on your accelerator is refused unless you
  start it explicitly sized by the estimate. Design: [docs/design/engines.md](docs/design/engines.md); new
  hardware: [docs/guides/bring-your-own-hardware.md](docs/guides/bring-your-own-hardware.md).
- **Reference setups (blueprints).** The project's proven setups by hardware type — a model and every knob its
  target's Start takes, for an accelerator × TP and control, with the source of its numbers — in
  `lb/vllm_lb/library/blueprints/`. They are for the coding agent running the setup wizard, not a runtime choice: it
  offers the ones that fit your answered hardware and prefills your answers from the one you pick, which you confirm
  or edit; what it renders is plain fleet settings. The library stays measured fact. See
  [Reference setups (blueprints)](#reference-setups-blueprints).
- **Hardware tiles.** Memory, bandwidth, compute and KV-pool per box, modeled from the engine's own counters
  where it exposes them and labelled "not exposed" where it does not; the hardware facts come from
  `lb/vllm_lb/hardware/types/*.yml`, every figure with its source.
- **Web search.** Claude Code's `WebSearch` is a server-side tool: the gateway recognises the
  `web_search_20250305` request, queries its bundled SearXNG and synthesises the `server_tool_use` +
  `web_search_tool_result` blocks, so the native tool works with no client configuration.

### Reference setups (blueprints)

Two reference setups ship, this project's own production setups, named by hardware type and model
(`lb/vllm_lb/library/blueprints/<id>.yml`, each citing what it ran and the measurement it is sized by):

| id | hardware · control | model | engine | seats × context | KV |
|---|---|---|---|---|---|
| `2x-gb10-qwen3.8-flash-next-hibrid48` | 2× GB10 (`nvidia-sm121`, TP=2) · ssh pair | Qwen3.8 Flash-Next hibrid48, uncensored | vLLM `fleet` | 12 × 131,072 | fp8_e4m3, 28 GB pool; prefill 4,096; MTP depth 4 |
| `1x-rtx5090-qwen3.8-27b-nvfp4` | 1× RTX 5090 (`nvidia-sm120`, TP=1) · one-host node | Qwen3.8 27B NVFP4, uncensored | vLLM `priority` | 32 × 98,304 | fp8_e4m3, 8,501,810,176 B pin; 32 GiB host-RAM tier |

```yaml
# lb/vllm_lb/library/blueprints/2x-gb10-qwen3.8-flash-next-hibrid48.yml
label: "2× GB10 (DGX Spark) · Qwen3.8 Flash-Next hibrid48 · TP=2"
source: "running in production on 2× DGX Spark: generation 285, 2026-10-30 …"
target: {accelerator: nvidia-sm121, tp: 2, control: ssh}
model: qwen3.8-flash-next-hibrid48
uncensored: true
estimated: false
knobs: {max_num_seqs: 12, max_model_len: 131072, max_num_batched_tokens: 4096, num_speculative_tokens: 4,
        kv_cache_dtype: fp8_e4m3, kv_cache_memory: 28000000000, ple_replicate: false, kv_offload_gib: 0,
        long_prefill_token_threshold: 0}
```

Every knob is written out (a knob the engine does not take is `null`; a node's `null` is the engine's own), and each
file is held to the model library, the image matrix and the measurements by `lb/tests/test_blueprints.py`. A
blueprint is the setup wizard's starting point ([SETUP.md](SETUP.md)), never something the gateway starts: the agent
asks `cluster.blueprint` ("start from a reference blueprint?") with the ones whose target is your answered cards and
control, then shows what it proposes for your answers:

```sh
docker run --rm -v "$PWD":/repo:ro -w /repo python:3.12-slim \
  python deploy/setup/render.py deploy/setup/answers.yml --prefill
```

```
REFERENCE BLUEPRINTS (lb/vllm_lb/library/blueprints) — by each cluster's answered control and cards
  pair: 2x-gb10-qwen3.8-flash-next-hibrid48 — FITS: 2× GB10 (DGX Spark) · Qwen3.8 Flash-Next hibrid48 · TP=2
cluster.first_model: {pair: "qwen3.8-flash-next-hibrid48@uncensored"}    # unanswered
cluster.first_start_settings: {pair: {"max_num_seqs": 12, "max_model_len": 131072, …}}    # unanswered
cluster.kv_cache_dtypes: {pair: ["fp8_e4m3"]}    # unanswered
```

You confirm or edit each; the sheet then renders plain settings into `lb/fleet/fleet.yml` (a node's launch block, a pair's
choices and KV dtypes) and the pair's first Start. A fleet file naming a blueprint is refused at boot.

### Engines

![Engines: a model's recipe names its engine and build; the image matrix resolves the image for the cluster's accelerator and platform; recipes, measurements (engine × accelerator × TP) and the estimate the operator may choose; a request's path picks its task (chat or transcription); the catalog row picks the launch — a TP=2 cluster on vLLM, SGLang or TensorFold, a classic one-box vLLM, or a one-host node whose engine class is VllmEngine, SglangEngine, FasterWhisperEngine or NemoEngine; each engine's KV pool, settings, refused knobs and metrics vocabulary; the /metrics scrape names its own engine and is parsed into one canonical scrape](docs/images/engines.svg)

### Hardware

![Hardware: the fleet file names each card's type; each type names its accelerator (nvidia-sm121, nvidia-sm120, nvidia-sm86, amd-gfx1151: arch, runtime, platforms, precisions, quant formats); the type library (gb10, radeon8060s, rtx5090, rtx3090) holds every figure with its source; the loader picks UnifiedProfile or DiscreteProfile by the type's memory family, which decides how memory is read and drawn; hw.py, saturation.py, memory_estimate.py and fleet.py read the profile, never the type name](docs/images/hardware.svg)

### Panel skins

| key | label | look |
|---|---|---|
| `aurora` | Aurora | **the default**: deep blue, teal accent, frosted over a soft wallpaper |
| `dark` | Dark | graphite, orange accent |
| `light` | Light | warm paper, white cards |
| `matrix` | Terminal green | near-black, phosphor green |
| `vibe` | Vibe coded | close to the original: cool dark, blue accent, flat |

- **Customize** switch in every page's header: a carousel of skins, shown live as you pick; Done saves it for every
  browser and device (the gateway's Appearance, `lb/state/appearance.json`; `POST /lb/appearance`, an admin's). Aurora
  until someone chooses. Plus **Auto** (the light or dark base as the system is set).
- A skin is a file in `lb/vllm_lb/library/skins/` — adding one, the token list, the tests that gate it:
  [docs/guides/panel-skins.md](docs/guides/panel-skins.md).

## Servers, load balancers and networks

How a request reaches a GPU, what starts each server, and which address and port carries what. Every key is in
`lb/fleet.example.yml`; the routing rules are `lb/vllm_lb/load_balancers.py`.
The diagrams here and in [Recipes](#recipes) are drawn by `docs/images/fleet_diagrams.py`: change a diagram there, then run
`python3 docs/images/fleet_diagrams.py` (`deploy/tests/test_fleet_diagrams.py` fails on a hand-edited SVG).

### Request path

![catflops_fleet request path: a client reaches the gateway on one port, directly or through your optional edge; the request's path picks the task, the task's load balancers pick a server, the server is a URL on a box](docs/images/fleet-request-path.svg)

### Who answers a request

![Who answers a request, in the order the gateway checks: 1 a model served now by a live attached server of the task goes to every server serving it on any load balancer (translated for a server with translate: anthropic_messages, 400 protocol_not_served when none answers the path); 2 a live server running an unknown variant of it, or 3 an exact turn, is 400 model_not_served; 4 a name a load balancer claims walks that load balancer's loose list; 5 a model the fleet knows but nobody serves is 400 model_not_served naming what would make it answer, never sent loose; 6 an unknown name or no model walks the task's default load balancer's loose list, or is 400 model_required without one. The loose walk takes the first entry with a ready server; the choice prefers the shallowest queue, and a connect failure before delivery penalises the backend and tries the next](docs/images/fleet-who-answers.svg)

- **Replicas.** Servers declaring one model (`<id>[@variant]`) answer as one: a loose entry brings in every attached
  server declaring the same model; a named request reaches all of them.
- **The cache stays with its conversation** (`lb/vllm_lb/affinity.py`). Each replica keeps its own prompt cache. A
  conversation's next turn goes back to the replica that served its last one while that replica has room; full, the
  ordinary choice sends it elsewhere. A conversation is its client's session id, else a hash of its opening messages,
  remembered 30 min after its last turn.
- **Failover** only before the response headers; after that a failure ends the stream (no request is sent twice).
  A backend answering 5xx 3 times in a row is penalised too; a penalty lapses by itself.
- **No fallback.** A model the fleet knows but nobody serves is refused, never walked loose: another model
  answering under its name would be a substitution. A server outside the matched set or the loose list is never used.

### Servers and what starts them

![What starts each server: on the gateway host the gateway writes a node's intent into lb/state and the host's node applier runs a declared local node; control ssh starts a two-box tensor-parallel pair with lb/cluster/tp-rank over ssh, the head answering on the group's api_port; a one-box recipe server is control local, applied by the gateway with the same applier pass over the box's ssh, on its port in node_ports; control broker is a classic server broker_parrot starts on demand, which the gateway only routes while it holds a lease](docs/images/fleet-controls.svg)

| control | who starts it | where | model from |
|---|---|---|---|
| `ssh` | the gateway, `lb/cluster/tp-rank` over ssh, one rank per box | a box group of two (TP across hosts) | the panel's Start, or the server's `recipe` + `target` |
| `local` (declared) | the host's node applier, from the intent the gateway writes | the gateway's host | the fleet's `model` + `launch` |
| `local` (recipe, one box) | the gateway, the applier's same pass over the box's ssh | one box, on its `port` in `node_ports` | `recipe` + `target` |
| `broker` | broker_parrot, on demand; the gateway leases it | one per box | the broker's |
| `none` | its own deployment | anywhere | the fleet's `model` |

### Running a recipe

Pick, placement, provisioning and launch: [Recipes](#recipes).

### Networks and ports

![Networks and ports, example addresses: the gateway host runs the gateway on 127.0.0.1:8010 with SearXNG on :8811, the auth gate on :8017, power on :8016 and the download dir; it dials each box's api_address over the LAN for inference (the head rank on the group's api_port 8100, recipe nodes on node_ports 8200-8209, classic lanes on 8000) and reaches each box over ssh for tp-rank, the applier pass, staging and image sends; power wakes and shuts each box; each box's telemetry sender broadcasts UDP to LB_HW_PORT; the two boxes are joined by a RoCE link on the group's iface between their interconnect addresses, and box-b mounts box-a's models and images store](docs/images/fleet-networks.svg)

| link | from → to | carries |
|---|---|---|
| http | gateway → each box's `api_address` | inference: the head rank on the group's `api_port`, recipe nodes on their `port` in `node_ports`, classic lanes on their `url` |
| ssh | gateway → each box's `ssh` | tp-rank, the applier pass of a recipe node, checkpoint staging, image build and send |
| WoL · ssh | power → each box | wake and shut down (`power/.env` `POWER_BOXES`) |
| UDP | each box's telemetry sender → gateway | hardware samples, broadcast to `LB_HW_PORT` |
| RoCE | box-a ↔ box-b, the group's `iface` | NCCL between the TP ranks, on each box's `interconnect` (198.51.100.1 ↔ .2) |
| mount | box-b → box-a's drive | one models and images store (`storage`), nothing fetched twice |

Addresses and ports are the example's; each one is a fleet key or an env value, never code.

### The fleet keys behind it

| key | meaning |
|---|---|
| `boxes.<b>.api_address` | where the gateway dials a server headed on the box |
| `boxes.<b>.ssh` | how the gateway reaches the box (ssh servers, recipe nodes, provisioning) |
| `boxes.<b>.interconnect` | the box's address on its group's link |
| `boxes.<b>.node_ports` | `{first, last}`: ports a one-box recipe server may take |
| `boxes.<b>.storage` | `{models, images}` as that box sees them; two boxes naming one drive share one store |
| `boxes.<b>.cards` | every card: index, hardware type, `serves` |
| `box_groups.<g>` | boxes joined (head first), `link`, `iface`, `roce`, `api_port`, `ram_usable_fraction` |
| `gateway.box` | the box the gateway runs on |
| `load_balancers.<l>` | `task`, `default`, `names` (exact or `prefix*`), `loose` (order, or `refuse`) |
| `servers.<s>.load_balancer` | the one load balancer it is attached to, or `none` (started, never routed) |
| `servers.<s>.control` | `ssh` · `local` · `broker` · `none` |
| `servers.<s>.boxes` | head first; TP = the serving cards of these boxes |
| `servers.<s>.recipe` / `target` | a library recipe and its `<boxes>x-<type>` target |
| `servers.<s>.port` | a one-box recipe server's port, inside `node_ports` |
| `servers.<s>.protocols` | what a one-host server answers (`anthropic_messages`, `openai_chat`, `openai_transcriptions`) |
| `servers.<s>.translate` | `[anthropic_messages]`: `/v1/messages` translated to the OpenAI chat API it answers |
| `servers.<s>.reserve` | `false`: share the box with the broker's lane instead of holding it |
| `checkpoints.<id>` | where each model's files sit under the models roots |

## Recipes

A recipe is how one library model launches, per hardware shape: one directory, `lb/vllm_lb/library/recipes/<model-id>/`
(or a recipes repository named by `LB_RECIPES_ROOT`). The standard: `docs/design/recipes.md`; the loader:
`lb/vllm_lb/recipes.py`; the directory check: `lb/vllm_lb/recipe_dirs.py`.

### Supported recipes

What the library launches today, one row per recipe directory; a target is `<boxes>x-<type>` (the hardware type's
file in `lb/vllm_lb/hardware/types/`), **measured** when `library/measurements.json` covers its settings. Generated —
`python -m vllm_lb.recipe_dirs table lb/vllm_lb/library/recipes/` prints it, and the deploy suite fails while this
table differs from that render.

<!-- supported-recipes:start -->
| recipe | model | task | targets: shape · engine · build · settings |
|---|---|---|---|
| [`deepseek-v4-flash-nvfp4`](lb/vllm_lb/library/recipes/deepseek-v4-flash-nvfp4/README.md) | DeepSeek-V4-Flash-0731 · MoE NVFP4 | chat | `2x-gb10` · vllm `deepseek-v4-b12x` · measured |
| [`faster-whisper-large-v3`](lb/vllm_lb/library/recipes/faster-whisper-large-v3/README.md) | Whisper large-v3 · faster-whisper CT2 FP16 | transcription | the fleet file's server entry (`launch.fleet`) |
| [`faster-whisper-large-v3-turbo`](lb/vllm_lb/library/recipes/faster-whisper-large-v3-turbo/README.md) | Whisper large-v3-turbo · faster-whisper CT2 FP16 | transcription | the fleet file's server entry (`launch.fleet`) |
| [`glm-5.3-flash-nvfp4`](lb/vllm_lb/library/recipes/glm-5.3-flash-nvfp4/README.md) | GLM-5.3-Flash · MoE NVFP4 | chat | `2x-gb10` · vllm `glm53` · measured |
| [`inkling-2-mini-tensorfold-nvfp4`](lb/vllm_lb/library/recipes/inkling-2-mini-tensorfold-nvfp4/README.md) | Inkling 2 Mini NVFP4 · TensorFold (one box) · DFlash2<br>Original: `Inkling-2-Mini`<br>Uncensored: `Inkling-2-Mini-Derisked` | chat | `1x-gb10` · tensorfold `inkling2` · measured |
| [`mai-ui-2b`](lb/vllm_lb/library/recipes/mai-ui-2b/README.md) | MAI-UI 2B · Qwen3-VL BF16 | chat | the fleet file's server entry (`launch.fleet`) |
| [`nemotron-3.5-decision-8b-nvfp4`](lb/vllm_lb/library/recipes/nemotron-3.5-decision-8b-nvfp4/README.md) | Nemotron 3.5 Decision 8B NVFP4 · vLLM | decision | `1x-gb10` · vllm `nemotron-decision` · measured |
| [`nemotron-3.5-decision-8b-q8-gguf`](lb/vllm_lb/library/recipes/nemotron-3.5-decision-8b-q8-gguf/README.md) | Nemotron 3.5 Decision 8B Q8_0 · llama.cpp GGUF | decision | `1x-radeon8060s` · llamacpp `vulkan` · measured |
| [`parakeet-tdt-0.6b-v3`](lb/vllm_lb/library/recipes/parakeet-tdt-0.6b-v3/README.md) | Parakeet TDT 0.6B v3 · NeMo | transcription | the fleet file's server entry (`launch.fleet`) |
| [`qwen3.8-27b-dflash2`](lb/vllm_lb/library/recipes/qwen3.8-27b-dflash2/README.md) | Qwen3.8 27B · dense NVFP4, BF16 head · DFlash2 | chat | `2x-gb10` · vllm `fleet` · measured |
| [`qwen3.8-27b-nvfp4`](lb/vllm_lb/library/recipes/qwen3.8-27b-nvfp4/README.md) | Qwen3.8 27B · dense NVFP4 | chat | classic launch, `upstream-0.23` |
| [`qwen3.8-27b-nvidia-nvfp4`](lb/vllm_lb/library/recipes/qwen3.8-27b-nvidia-nvfp4/README.md) | Qwen3.8 27B · dense NVFP4 | chat | `2x-gb10` · vllm `fleet` · measured<br>`1x-rtx5090` · not tested |
| [`qwen3.8-27b-sglang-dflash2`](lb/vllm_lb/library/recipes/qwen3.8-27b-sglang-dflash2/README.md) | Qwen3.8 27B · dense NVFP4 · SGLang DFlash2 | chat | `2x-gb10` · sglang `fleet.2` · measured |
| [`qwen3.8-27b-tensorfold-mlx`](lb/vllm_lb/library/recipes/qwen3.8-27b-tensorfold-mlx/README.md) | Qwen3.8 27B MLX 4-bit · TensorFold (one box) · DFlash2 | chat | the fleet file's server entry (`launch.fleet`) |
| [`qwen3.8-27b-tensorfold-nvfp4`](lb/vllm_lb/library/recipes/qwen3.8-27b-tensorfold-nvfp4/README.md) | Qwen3.8 27B NVFP4 · TensorFold (one box) · DFlash2 | chat | `1x-gb10` · tensorfold `mia27b` · measured |
| [`qwen3.8-flash-next-fp4-abliterated-tensorfold`](lb/vllm_lb/library/recipes/qwen3.8-flash-next-fp4-abliterated-tensorfold/README.md) | Qwen3.8 Flash-Next Uncensored (one box) · TensorFold · MTP | chat | `1x-gb10` · tensorfold `flashnext1` · measured |
| [`qwen3.8-flash-next-hibrid48`](lb/vllm_lb/library/recipes/qwen3.8-flash-next-hibrid48/README.md) | Qwen3.8 Flash-Next hibrid48 · MoE NVFP4 | chat | `2x-gb10` · vllm `fleet` · measured |
| [`qwen3.8-flash-next-sglang`](lb/vllm_lb/library/recipes/qwen3.8-flash-next-sglang/README.md) | Qwen3.8 Flash-Next hibrid48 · MoE NVFP4 · SGLang NEXTN | chat | `2x-gb10` · sglang `fleet.4` · measured |
| [`qwen3.8-flash-next-tensorfold-mlx-mtp`](lb/vllm_lb/library/recipes/qwen3.8-flash-next-tensorfold-mlx-mtp/README.md) | Qwen3.8 Flash-Next MLX 4-bit MTP · TensorFold 0.6.6 | chat | `2x-gb10` · tensorfold `py066` · measured |
| [`qwen3.8-flash-next-tensorfold-nvfp4`](lb/vllm_lb/library/recipes/qwen3.8-flash-next-tensorfold-nvfp4/README.md) | Qwen3.8 Flash-Next NVFP4 · TensorFold native · RoCE | chat | `2x-gb10` · tensorfold `native` · measured |
| [`qwen4-35b-a3b-tensorfold-mlx`](lb/vllm_lb/library/recipes/qwen4-35b-a3b-tensorfold-mlx/README.md) | Qwen4 35B-A3B MLX 4-bit · TensorFold HIP (one box)<br>Original: `Qwen4-35B-A3B-4bit`<br>Uncensored: `Qwen4-35B-A3B-Uncensored-MLX-4bit` | chat | `1x-radeon8060s` · tensorfold `hip141` · measured |
| [`qwen4-35b-a3b-tensorfold-nvfp4`](lb/vllm_lb/library/recipes/qwen4-35b-a3b-tensorfold-nvfp4/README.md) | Qwen4 35B-A3B NVFP4 · TensorFold (one box) · DFlash2<br>Original: `Qwen4-35B-A3B-NVFP4`<br>Uncensored: `Qwen4-35B-A3B-Uncensored-NVFP4` | chat | `1x-gb10` · tensorfold `qwen4nv12` · measured |
| [`whisper-large-v3-turbo`](lb/vllm_lb/library/recipes/whisper-large-v3-turbo/README.md) | Whisper large-v3-turbo · vLLM FP16 | transcription | the fleet file's server entry (`launch.fleet`) |
<!-- supported-recipes:end -->

### A recipe directory

![Anatomy of a recipe directory, lb/vllm_lb/library/recipes/<model-id>/: written by hand, recipe.yml (the one file the gateway launches from) and CHANGELOG.md; always generated, never edited, README.md, NOTICE (every checkpoint it fetches and its licence), LICENSE, .gitignore and tests/check.sh; generated when the recipe names an engine build, a Dockerfile layered on that build's image; generated when a one-box target has tested settings, compose/, targets/<t>.env, .env.example and tests/smoke.sh for a standalone run. python -m vllm_lb.recipe_dirs new scaffolds one, render rewrites the generated files from recipe.yml and the library, and check runs the library check and refuses a missing, extra, stale or non-executable file, a symlink or a CHANGELOG without an entry](docs/images/fleet-recipe-anatomy.svg)

### The blocks of recipe.yml

![The blocks of recipe.yml and the libraries each is checked against: model is a library/models.json row (its sources pinned to repo and revision, licences, size, quant, format, architectures, limits) and names the directory; node_engine and launch.cluster / launch.node name an engine build of the image matrix (library/images/<engine>.yml: protocols, formats, architectures, quant formats, links; an image per build, accelerator and platform) and meet the engine's own rules (library/engines); launch.fleet: true says the fleet file runs it; overrides are keyed by accelerator (hardware/accelerators); each targets.<n>x-<type> names a card type (hardware/types: memory for the fit, links, accelerator, platform), boxes and cards per box for the topology (one card, TP within a host, TP across hosts), the links, the variant (a sourced variant of the model), settings for every knob of a Start each with its source, and estimated, which is false only when library/measurements.json covers the shape](docs/images/fleet-recipe-blocks.svg)

### Life of a recipe run

![Life of a recipe run: in the Recipe runner a load balancer's tab offers the recipes of its task, an unlit one greyed with why; placement takes the largest target that fits each box group (boxes, cards, link), names the blockers, the memory it would hold and what must reach the boxes, looks for a hand-staged checkpoint in the box's store, and refuses a box a broker lane holds with 409 box_busy unless the place says share: true, written reserve: false; one POST /lb/servers writes the servers to the fleet file; provisioning asks each box what it holds, downloads on the gateway and stages onto the head, builds or loads the image on the head, stores it and sends it to the other boxes; then the node launches, one box as control local over ssh on a port in node_ports, two boxes as control ssh with tp-rank; it serves on its load balancer, its model named on any load balancer and walked in the loose order](docs/images/fleet-recipe-life.svg)

### The standard, and what refuses it

The library check runs on every test run and at the gateway's boot (`recipes.py · check_library`); `python -m
vllm_lb.recipe_dirs check` adds the directory checks. Each refusal names the file and the key.

| key or file | validator | refused with |
|---|---|---|
| every key of a recipe / a target | `recipes.py · _Reader.keys` | `missing <keys> — every key is stated (null where there is none)` |
| a key not in the schema | `recipes.py · _Reader.keys` | `unknown key — … takes …` |
| `model` | `recipes.py · parse`, `recipes.py · check_library` | `is not its directory's name` · `is in no library/models.json row` |
| `launch` | `recipes.py · parse`, `recipes.py · MOVED_LAUNCH_KEYS` · `recipe_dirs.py · EMPTY_LAUNCH` | `must map serving modes` · `moved to <its home>` · `launch is empty: fill it` |
| the launch's build | `recipes.py · _check_recipe` | the image matrix lacks it · `build <b> cannot serve <model>` |
| `targets.<n>x-<type>` | `recipes.py · _target` | `a target's key is <boxes>x-<type>` |
| `type` | `recipes.py · _check_target` | `no hardware type …` |
| `boxes` | `recipes.py · _check_target`, `recipes.py · MAX_BOXES` | `tp-rank is two-rank` |
| `link` | `recipes.py · _check_target` | `null for one box` · `has not run two boxes over it` |
| weights fit | `recipes.py · _check_target` | `weights are N GiB, more than the … GiB of` the target's cards |
| the target's image | `recipes.py · _check_target` → `recipes.py · _matrix_problem` | the matrix has no image for the build × accelerator × platform |
| `variant` | `recipes.py · _check_target` | `is not a sourced variant` |
| `settings` | `recipes.py · _target`, `recipes.py · CLUSTER_KNOBS`, `recipes.py · NODE_KNOBS` | `is no knob of a …` · `missing … — every knob is stated` |
| `source` | `recipes.py · _target` | `no source for <knobs>` |
| `estimated` | `recipes.py · _check_target` | `no measurement … covers` · `is measured on …` |
| seats, window | `recipes.py · _check_limits` | outside the model's own limits |
| the standard file set | `recipe_dirs.py · STANDARD_FILES`, `recipe_dirs.py · IMAGE_FILES`, `recipe_dirs.py · STANDALONE_FILES`, `recipe_dirs.py · problems` | `missing — a file of the standard set` |
| an extra file | `recipe_dirs.py · problems` | `not a file of the standard set — remove it` |
| a generated file edited | `recipe_dirs.py · problems` | `differs from its render` |
| a script | `recipe_dirs.py · problems` | `not executable (chmod +x)` |
| `CHANGELOG.md` | `recipe_dirs.py · problems` | `starts with # Changelog and holds at least one ## entry` |
| a symlink | `recipe_dirs.py · problems` | `a symlink — a recipe directory holds files, never links` |
| can it be placed now | `recipes.py · unlit` | not a refusal: the tile is grey, `not available to install yet: …` |

## The services

| Piece | What it is |
|---|---|
| `lb/` — **vllm-lb** (`:8010`) | The always-on gateway: routing, the cluster control plane, the panel, hardware telemetry, benchmarks and swarms, SearXNG (`127.0.0.1:8811`). |
| `power/` — **vllm-power** (`:8016`) | Wake-on-LAN and shutdown of the fleet's boxes; dry-run unless `POWER_DRY_RUN=0`; answers only the front proxy carrying its secret. |
| `usage-mcp/` | The fleet's own usage data as read-only MCP tools. |
| `deploy/` | Image recipes (SGLang TP=2 with patches, TensorFold native, GLM / DeepSeek cluster vLLM), checkpoint staging, the standalone one-box fleet (`deploy/standalone/`), example edge vhosts and frpc tunnels, and `deploy/tests` — the publishability guards. |
| `dashboard/` | Legacy: polls the vLLM servers named in `VLLM_SERVERS`. |

## Configuration

Nothing about your machines ships in code, compose files or the installer. Each service reads its own
gitignored env file; the `.env.example` next to it is the list of what that service needs:

| file (copy from its `.env.example`) | read by | what goes in it |
|---|---|---|
| `.env` (repo root) | `dashboard/.env` (a symlink, for compose interpolation); the `frpc` client of `power/` | `FRP_SERVER`, `FRP_TOKEN`, `VLLM_SERVERS`, `LB_URL`, `CHAT_MODEL` (the dashboard's) |
| `lb/.env` | `lb/` | `SEARXNG_SECRET` and `LB_ALLOWED_HOSTS` (required), the `LB_SERVER_*` tuning knobs; with the broker on, `LB_BROKER_ENABLED=1`, `COMPOSE_FILE`, `LB_BROKER_CHECKOUT`, `LB_BROKER_NETWORK` and `PG_*` (the broker's Postgres) |
| `lb/fleet/fleet.yml` | `lb/fleet/` (the directory mounted read-write, `LB_FLEET`; the gateway saves board changes to it, old files in `lb/fleet/backups/`; a hand edit is taken live by `POST /lb/fleet/reload` or the gateway's next write — a running server is re-described only once it is off) | WHAT the fleet is: boxes (hostname, label, ssh), every card (nvidia-smi index, hardware type from `lb/vllm_lb/hardware/types/`, serves), the box groups (the boxes connected together, the link stated once), the gateway's box, the servers (boxes, control), and classic servers — validated at start, refused naming the value (`lb/fleet.example.yml`) |
| `power/.env` | `power/` | `POWER_ORIGINS`, `POWER_ALLOWED_HOSTS` (required), `POWER_BOXES`, `POWER_DRY_RUN` |
| `deploy/*.example.*` | your edge proxy | copy each next to itself without `.example` (gitignored) and fill in your hosts; the `frpc` tunnels read `FRP_SERVER` / `FRP_TOKEN` from the root `.env` |

A variable with no safe default is left empty, and the feature it serves refuses until it is set: the
dashboard stops at boot naming it, and vllm-power refuses every request until its origin is set. An empty allowlist of boxes means
"none", never a stand-in. A retired variable name is refused at boot naming its replacement. The frp token is
needed only by the `frpc` clients, so an unset `FRP_TOKEN` leaves the services themselves running.

## The tensor-parallel pair

Setup, once, for two boxes (`box-a`, `box-b`) joined by a direct link:

1. **A key for the LB.** `ssh-keygen -t ed25519 -N '' -f lb/cluster-ssh/id_ed25519` (gitignored), pin the
   boxes' host keys from your own `known_hosts`
   (`for ip in <box-a-ip> <box-b-ip>; do ssh-keygen -F $ip -f ~/.ssh/known_hosts | grep -v '^#'; done > lb/cluster-ssh/known_hosts`),
   and authorize it: `ssh-copy-id -i lb/cluster-ssh/id_ed25519.pub <user>@<box-a-ip>` and the same for the other box.
   Nothing is installed on the boxes — `lb/cluster/tp-rank` ships in the LB image and runs over SSH.
2. **`lb/fleet/fleet.yml`:** the two boxes (`hostname`, `label`, `ssh: <user>@<ip>`, their `interconnect` address on
   the direct link, the head's `api_address`, one card with `serves: true`), a box group of the two (head first,
   its `link`, `iface`, RoCE devices, `api_port: 8100`), the `gateway` box, and a server with `control: ssh` and
   `boxes: [box-a, box-b]` (`lb/fleet.example.yml` is exactly this shape; docs/design/box-groups.md); then
   `docker compose build vllm-lb && docker compose up -d --wait vllm-lb`.
3. **Use it** from the gateway's panel (or
   `POST /lb/servers/<name> {"enabled": true, "model_choice": "<catalog id>", "max_num_seqs": 16}`).
   The switch is the file `lb/state/cluster.json`, so restarts and redeploys resume it — the chosen model
   included. An id the catalog cannot launch in the cluster is a 400 that says what it does have, and changing
   the model while the pair runs is a 409 (stop it first: both ranks would have to reload).
4. **Before starting**, `GET /lb/servers/<name>/estimate?model_choice=<id>&max_num_seqs=<n>&max_model_len=<n>`
   sizes that selection per box — what it needs, what it leaves, and the warnings — which is what the
   panel shows as you pick. Adding a model is data, no code: its facts in `lb/vllm_lb/library/models.json`
   (`python -m vllm_lb.model_facts <folder>` reads them), its recipe in `library/recipes/<model-id>/recipe.yml` (docs/design/recipes.md), its measured footprint
   in `measurements.json` (keyed engine × accelerator × TP), and its folder in your fleet file's `checkpoints`.

The panel's states: **freeing** (freeing RAM — turns on classic servers ending, memory under the gate) ·
**reserving** (with the broker on: asking it to reserve both boxes) · **waiting** (a reservation not claimable
yet) · **draining** (the fleet's own jobs finishing on a reserved box) · **starting** (both ranks up and loading —
one bar per load pass, never an ETA) · **running** (traffic goes to the pair) · **restarting** · **failed** (a rank
exited — Stop, then Start) · **unknown** (a box cannot be observed; nothing changes until it can) ·
**unloading / releasing** (Stop in progress: ranks go first, the reservations after).

## broker_parrot is opt-in — `LB_BROKER_ENABLED`

[broker_parrot](https://github.com/robertziel/broker_parrot) is a separate job-fleet engine. With it on, the
gateway **leases** a box's server through the broker's queue instead of dialling it directly, so GPU boxes
shared with other work are never fought over.

| | **OFF** — the default: `LB_BROKER_ENABLED` absent, or anything but `1`/`true`/`yes` | **ON** — `LB_BROKER_ENABLED=1` |
|---|---|---|
| compose | `cd lb && docker compose up -d` — `docker-compose.yml` alone; no broker checkout, no Postgres, no external network | `COMPOSE_FILE=docker-compose.yml:docker-compose.broker.yml` in `lb/.env`: the override mounts the engine read-only from `LB_BROKER_CHECKOUT` at `/opt/broker_parrot`, wires the DB (`PG_USER`/`PG_PW`/`PG_DB`, `PG_PW` required) and joins the broker's network `LB_BROKER_NETWORK` |
| engine | `queue_workflows` never imported; the broker DB never read or written | imported and configured by the control loop; a missing mount is a `/lb/status` line, never a crash |
| routing | every live configured backend is routable as it stands; a turn never waits for a claim | leased only: no lease, no traffic; a turn waits up to `LB_ADMISSION_WAIT_S` for a claim on its way |
| cluster Start | launches on what the boxes say: the checkpoint present, memory per rank role, no classic server container up | reserves both boxes through the broker first — one priority node-job per box, released only after both ranks are down |
| `/lb/status` | `"broker": {"enabled": false}` | `"broker": {"enabled": true}` plus `db_ok`, `db_error`, leases, capacity, context, run-next, gpu_slots |

Both lines of ON go together: the switch without the override has no engine to import (`db_ok: false,
engine unavailable`); the override without the switch mounts an engine the LB never imports. OFF is the
operator's explicit choice, not a fallback: an ON gateway whose broker is down says so and refuses to route
unleased.

## Security model — read before you expose anything

* **No authentication is implemented anywhere in this repository.** The gateway (`:8010`) has none of its own. Its control endpoints (`POST /lb/servers/<name>`,
  `/lb/servers/<name>`, `/lb/swarm/start`) change what runs on your GPUs, `POST /lb/fidelity/run` puts the frozen
  fidelity corpus through the loaded model, and `POST /lb/requests/<id>/kill`
  ends a client's request (the front proxy's `X-Vllm-User` names who, in the log). It publishes on
  `127.0.0.1` only; put an authenticating reverse proxy in front before any other machine can reach
  it — this repository ships none (the fleet it comes from runs a private sign-in service in front; yours is
  yours). State changes are JSON-only, so a page on another site cannot fire them from a browser.
* **Binding 127.0.0.1 does not keep a browser out: every service checks the Host it is reached by.** A page you
  open elsewhere can DNS-rebind its own name to 127.0.0.1 and then reach a loopback port same-origin. So the
  gateway answers only to its listener's loopback names (`127.0.0.1`, `localhost`, `[::1]` at its port) and the
  names in `LB_ALLOWED_HOSTS` (required: your proxy's Host, the docker names containers dial, or `loopback`) —
  anything else is 421 — and refuses a write whose `Origin` is none of them (403). The power panel does the same
  with `POWER_ALLOWED_HOSTS`. Each distinct Host is logged once (`[host] first request with Host …`).
* **Roles, from the front proxy.** A request carrying `X-Vllm-Role: member` (and `X-Vllm-Models: <served names or
  refs, comma-joined>`) is narrowed by the gateway (`lb/vllm_lb/roles.py`): `/v1/models` lists those models, a turn must
  name one that is loaded (403 / 503 by name, never routed onto another), `/lb/status` shows only the servers and
  boxes that serve or can load them — no engine address, no error text, nobody else's requests — and every control
  route is 403. `admin`, or no header at all, is unrestricted; any other value is 403. The gateway does not check
  WHO sends no header (your proxy dials from the same internal address as its other callers), so expose it only
  through the proxy, and have the proxy SET both headers on every location that reaches it, replacing a client's
  copy. With nginx `auth_request`:

  ```nginx
  map $vllm_role $vllm_role_sent { # http level: nginx DROPS a header set to "", which the gateway reads as
      ""      "unset";             # unrestricted -- so a check that answers 2xx with no role, or a location that
      default $vllm_role;          # forgot to ask, sends role `unset`, which the gateway refuses (403)
  }
  set $vllm_role "unset";          # server level
  set $vllm_models "";
  location / {
      auth_request /_auth_check;   # your sign-in check answers X-Vllm-Role and X-Vllm-Models
      auth_request_set $vllm_role   $upstream_http_x_vllm_role;
      auth_request_set $vllm_models $upstream_http_x_vllm_models;
      proxy_set_header X-Vllm-Role   $vllm_role_sent;
      proxy_set_header X-Vllm-Models $vllm_models;
      proxy_pass http://127.0.0.1:8010;
  }
  ```

  Send the role through the map, never `$vllm_role` itself: a check that answers 2xx without `X-Vllm-Role` must be
  refused, not passed on as no header.

  Both `proxy_set_header` lines belong in EVERY location that proxies to the gateway: nginx gives a location the
  server's `proxy_set_header` lines only when it sets none of its own, so a location with any other header line
  (`Host`, `X-Forwarded-For`, …) and no role line passes the client's own `X-Vllm-Role` through — unrestricted.
  Check every `proxy_pass` to the gateway when you add one.

  The panel draws an admin's **Access** dialog and a member's line only when the proxy's sign-in service answers
  `GET /auth/session` with `{"email", "role": "admin"|"member", "models": [...]}`; without one it draws neither.
  The dialog reads `GET /auth/access` → `{"people": [{"email", "role", "models", "signed_in_at", "updated_by",
  "updated_at"}]}` and saves one person with `POST /auth/access` `{"email", "role", "models"}` (JSON, same origin),
  answered `200 {"person": {…as listed}}`, or a refusal `{"error": "<words>"}` (or `"detail"`) shown as is.
* **The power panel** (`power/`) can power machines off. It is dry-run unless `POWER_DRY_RUN=0`, answers
  only requests carrying the front proxy's secret (`X-Power-Gate`) from `POWER_ORIGINS`, acts only on the
  boxes in `POWER_BOXES`, and its installer (`power/install/host-setup.sh`) ships no key.
* **The UDP hardware intake** (`48291/udp`) is the one port published on all interfaces: it receives
  broadcast telemetry for the hardware panel and is display-only. `LB_HW_PORT=0` turns it off.
* Report a vulnerability privately (see `SECURITY.md`), not in a public issue.

## Set it up with an agent

There is no one-shot install command: a fleet is your machines, your cards, your models and your network, and
nothing here guesses them. Instead the configuration is written down as standards a coding agent (Claude Code,
Codex, Cursor or any other harness) can learn in minutes and apply to your machines — the fleet file's shape, the
recipes, every env name — with [`SETUP.md`](SETUP.md) as the reference it follows: what to read, what to ask, what to
write, how to prove it, and what never to do. Give it this prompt in a checkout of this repository:

```text
Set up catflops_fleet in this checkout for my machines. Learn the configuration from its written standards and
apply it; never guess a value.

1. Read SETUP.md first: it is the reference for this whole job (its phases, its rules, what never to do). Then read
   the standards it cites: docs/design/box-groups.md (boxes, box groups, the gateway's box, each box's storage),
   docs/design/recipes.md (what a model needs and where it can run), lb/fleet.example.yml and its variants
   (lb/fleet.*.example.yml), and every .env.example (lb/.env.example and each other service's).
2. Read what you can from the machines I name, read-only: the probes deploy/setup/questions.yml lists. Put each
   value to me as "proposed: ... - confirm?".
3. Ask me every question in deploy/setup/questions.yml that the machines did not answer, section by section, in
   its order, skipping those whose `when` is false. A value I did not give or confirm is never written.
4. Keep my answers in deploy/setup/answers.yml. Show me the whole sheet (secrets masked) and the files it will
   write, and wait for my yes.
5. Write the per-deployment files with deploy/setup/render.py (lb/.env, lb/fleet/fleet.yml and the rest): every
   one gitignored and never committed; an existing file is replaced only after I approve its --diff.
6. Prove the result and show me each answer, from lb/ (cd lb):
   - every ${KEY:?} of the compose file resolves from the rendered lb/.env:
     docker compose config -q
   - the fleet file loads as the gateway's boot loads it, in the image compose builds (its build contexts
     included), on the file compose mounts:
     docker compose run --rm --build --no-deps vllm-lb sh -c 'python -m vllm_lb.fleet check "$LB_FLEET"'
   - the gateway comes up healthy:
     docker compose up -d --build --wait
   - the gateway sees every box, server and load balancer the fleet names, at the address compose published
     (LB_ADDR: the gateway's tcp port as the rendered compose file maps it, never a number typed here):
     LB_ADDR=$(docker compose ps vllm-lb --format '{{range .Publishers}}{{if eq .Protocol "tcp"}}{{.URL}}:{{.PublishedPort}}{{end}}{{end}}')
     curl -s "http://$LB_ADDR/lb/status"
   A refusal from any of these goes back into the answers; never edit around it.
```

Everything the agent needs is in the repository: every service is one Docker image whose tests run hermetically
(no network, no GPU), every deployment value is a question in `deploy/setup/questions.yml` (`deploy/tests/test_setup.py`
fails on a setting without one), and the publishability guards fail the suite the moment a host or an address is
compiled in. `CLAUDE.md` and `AGENTS.md` carry the conventions for changing the code itself.

## Tests

Tests run inside each service's own image, hermetically (no network, no GPU):

```sh
docker build -q -t vllm-lb:dev --build-context pins=deploy/images --build-context standalone=deploy/standalone lb   # the image pins (recipes.unlit) and the node files (node_remote) ride in
for s in power usage-mcp; do docker build -q -t vllm-$s:dev $s; done
docker run --rm -v "$PWD/lb":/app -w /app vllm-lb:dev python -m pytest          # broker tests skip, named
docker run --rm -v "$PWD/power":/app -w /app vllm-power:dev python -m pytest    # likewise usage-mcp
docker run --rm -v "$PWD":/repo:ro -w /repo python:3.12-slim python -m unittest discover -s deploy/tests
docker run --rm -v "$PWD":/repo:ro -w /repo vllm-lb:dev python -m unittest discover -s deploy/tests   # the loader's tests (PyYAML)
for f in lb/tests/*.node.js; do
  docker run --rm -v "$PWD":/repo:ro -w "/repo/${f%%/*}" node:22-slim node "${f#*/}"; done
```

The lb broker tests need broker_parrot's engine mounted read-only at `/opt/broker_parrot`
(`-v "$PWD/lb/tests/vendor/broker_parrot":/opt/broker_parrot:ro`, the checked-in copy CI uses); without it they skip, each saying the engine is not
importable, and `lb/tests/test_broker_off.py` runs either way. CI runs them in their own gate,
`deploy/ci/gates.sh lb-broker` (status `ci/lb-broker`): it mounts the checked-in engine copy (`lb/tests/vendor`, its
commit pinned in `VENDOR.md`, bumped with `deploy/ci/vendor-broker-engine.sh`) read-only and fails if the copy is
missing or any test still skips for want of the engine.

CI runs `deploy/ci/gates.sh <gate>` for each of `lb`, `lb-broker`, `power`, `usage-mcp`, `deploy` and `browser`
(the `Jenkinsfile`), one `ci/<gate>` commit status each; any gate reproduces locally with the same command. `lb/pytest.ini` runs on every core
(pytest-xdist); add `-n 0` for a serial run.

## Documentation

- `CLAUDE.md` / `AGENTS.md` — the conventions, the commands and the "a deployment is configuration" rule.
- `SETUP.md` — the setup wizard a coding agent follows: every question (`deploy/setup/questions.yml`) asked
  before a file is written, then rendered by `deploy/setup/render.py`.
- `lb/.env.example`, `power/.env.example`, `.env.example` — every
  variable, with its default and what refuses without it.
- `lb/fleet.example.yml` and its siblings — the fleet file's shape; `lb/vllm_lb/hardware/types/` and
  `hardware/accelerators/` — the card-type and accelerator libraries (AGENTS.md "Hardware").
- `docs/design/engines.md` — the five axes, resolution at Start, the estimate, open items;
  `docs/guides/bring-your-own-hardware.md` — a new card, architecture, engine or model;
  `docs/guides/panel-skins.md` — the panel's skins, the Customize switch, the gateway's Appearance, adding a skin.
  `docs/guides/layout-templates.md` — the panel's layout templates, their format, vibe coding your own.
- `deploy/standalone/` — a one-box fleet with a systemd applier; `deploy/images/<engine>/` — one Dockerfile per
  engine, a BASE pin per accelerator (`deploy/images/build.sh`), and their NOTICE files.
- `CHANGELOG.md` — what each release changed; `SECURITY.md` — how to report a vulnerability.

## Contributing

Bug reports, hardware types, engine adapters and doc fixes are all welcome.

- **Tests come first.** A change in behaviour comes with the test that pins it down, and the suite runs in
  Docker exactly as `CLAUDE.md` says.
- **A deployment is configuration, never code.** No host, address, domain, path or model choice in code,
  compose, tests or examples — the publishability guards will tell you.
- **No fallbacks.** When the thing asked for is unavailable, fail with the reason.

If catflops_fleet saved you from writing your own gateway, a ⭐ helps others find it.

## License

**Apache-2.0** ([`LICENSE`](LICENSE)) © Robert Zieliński. Use it, modify it and ship it, commercially or not;
keep the license and copyright notice. Third-party parts keep their own terms (`NOTICE`).
