# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **`lb`: Qwen3.8 Flash Next, Uncensored, on one GB10** — recipe `qwen3.8-flash-next-fp4-abliterated-tensorfold` (the
  MiaAI-Lab single-DGX-Spark recipe at 4238157b; TensorFold v1.2.7 plus its 13 patches, image build `flashnext1`) serving
  `lflare/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD-Abliterated`, an abliterated edit of the model; only its 56 checkpoint
  files are fetched, not its `measurements/` folder. The Original checkpoint is not offered because it was not measured.
  Target `1x-gb10` MEASURED on one GB10 at `--context 131072 --parallel 2` (75.15 GiB load, 2.64 GiB a stream, GPU peak
  82.0 GiB, loaded in 344.6 s; 20.7 tok/s prose, 39.4 tok/s code on a box that also ran other programs); the
  publisher's 5 x 262,144 is not run here. Its acceptance run (20 ordinary questions answered, tool calls 30 of 30, 0 flat
  refusals of 50 harmful-request prompts but some dodged replies, estimated) is stated in the model's `chat` source. The
  image names its prompt cache (`--prompt-cache-gib 1.7`, the size that ran; a 122,507-token prompt is too big to keep)
  and builds with `deploy/images/build.sh tensorfold flashnext1 nvidia-sm121 remote <box>`.
  The image keeps a 17 GiB startup reserve (the publisher's own is 9): the engine checks it only at start, nothing re-checks free memory when a stream opens, and memory outside the engine's count took the box 1.6 GiB under the run's 14 (12 guard floor + 3 margin + 1.6, rounded up). The engine's memory is 79.5 GiB, a careful ESTIMATE from the first run (the GPU peak 82.0 and the lowest MemAvailable 12.4 GiB are measured; the box lost 83 to 90 GiB depending on the level it started from). The shipped image (`-fleet.2`, id 99d5a7f36110) was built and run on one GB10 at its own settings, started directly with the recipe's settings, not from a panel: loaded in 53.6 s, 40.2 tok/s prose and 70.4 tok/s code on one stream (the earlier `-fleet.1` run: 20.7 and 39.4, cause not known, the box had just been rebooted), two prompts of 121,851 and 113,969 tokens at once and tool calls 30 of 30 correct; the box lost 80 to 85 GiB against the 85.5 planned, so 79.5 stays (a rounded-up estimate, not a measured engine figure). A Start needs 6 + 79.5 + 17 = 102.5 GiB. Not measured: five streams, a 262,144-token window, any quality benchmark.
  The model's limits are what was measured: `max_model_len` 131072 (native 262,144) and `max_num_seqs` 1..2, because this
  engine ignores the pool figure and allocates by `--parallel` x `--context`; a Start above them is refused naming the limit.
- **One recipe, several versions of a model.** `recipe.yml` takes `version` and `versions` (both required): weights that
  differ only in what was trained into them launch from one recipe, each with its own served name, source, licence and
  measurement. The grid's Run recipe dialog and the legacy runner show one recipe with a version switch and the
  weights' file name; `POST /lb/servers/<n>/version {model}` switches a stopped one-box server in place, keeping its
  settings. A request for one version never reaches another.
- **Three uncensored versions beside their originals:** Qwen4 35B-A3B as MLX 4-bit (Radeon 8060S) and as NVFP4 (GB10),
  and Inkling 2 Mini Derisked (GB10), each measured at its recipe's settings.
- **`lb`: a model source may name `files`** (`library/models.json` `sources.<role>.files`), for a repository that publishes
  several checkpoints side by side (one GGUF per quant). `fetch-checkpoint --file <path>` (repeatable) fetches, verifies,
  pushes and stamps only those; the stamp says `only`, and a folder of the same revision with other files is refused naming
  both. Without `files` nothing changes.
- **`lb`: a third task, `decision`** — a model that answers `POST /v1/systemone` (a state and typed questions in, a
  probability per option out, no text). A load balancer of task `decision` relays it to a server whose model's task is
  decision and to no chat model; a chat request never reaches such a server, and a chat model named on `/v1/systemone` is a
  400 `task_not_served`. `X-Priority` is the body's `priority` on vLLM. Its card shows the queue, prompt tokens a second
  and requests a minute; `stats_check --task decision` holds a server to `running`, `waiting`, `prompt_tokens_total`.
  New recipe `nemotron-3.5-decision-8b-nvfp4` (vLLM on one GB10, image build `nemotron-decision`): 4 seats, engine
  memory 20.4 GiB measured.
- **`lb`: llama.cpp, a node engine** (`llamacpp`, build `vulkan`): `llama-server` on one GGUF file (checkpoint format
  `gguf`), with its `llamacpp:` metrics vocabulary and its own compose (`node-engine.llamacpp.yml`: the window of one seat is
  the batch, the context is the seats' sum). New recipe `nemotron-3.5-decision-8b-q8-gguf` (one Radeon 8060S): only the
  model's one Q8_0 file is fetched (`quant_format` `q8_0`, read from the file by `model_facts`); window 16,384 and ONE seat (llama.cpp fills each batch from slot 0 upwards, so more seats did not raise the decisions per second and made the later ones wait; the gateway queues in front of the seat), engine memory 16.4 GiB measured.

### Changed
- **`lb` panel: one paint at load, and the fleet's speed in the Boxes head.** The panel is shown once the first status
  is drawn, the Activity feed's first read has settled and the board's first read is over (the grid's rows are the
  board's); it is shown anyway on a failed draw, on a refused or dropped stream, and after 2 s. Worst layout shift at
  load on the demo fleet: 0.69 before, under 0.01 now. The Boxes head says tokens generated a second (only when every
  text server reports it) and requests in flight, summed over the live backends.
- **`lb` panel: 12px is the type floor, and a compact server card never cuts a figure.** No size token is under 12px
  (`test_style_tokens`). A compact card's five tiles are as wide as what they say (4-digit rates, 100%, 16/16 seats),
  its head is two rows with the server's name whole (the engine's words give way first; both lines whole on hover),
  and the closed card is one fixed height, in rem as its words are.
- **`lb`: a `priority` in a request's own body is refused (400 `invalid_priority`) where the chosen engine would drop
  that value**, as the `X-Priority` header already was: an integer to TensorFold (it reads only "background", which still
  passes), any value to llama.cpp's decision endpoint. Before, TensorFold dropped an integer silently.
- **`lb`: a vLLM decision server is fitted by one measured engine memory** (the model has no KV cache: no pool, blocks or
  pinned pool to size; `--gpu-memory-utilization` only drives vLLM's own start check). **The start reader sees FlashInfer's
  autotune move**: the `[AutoTuner]: Tuning <op>: n/total` bar is the step's progress (`loading.tuning`), so a start whose
  first run tunes for six minutes is not read as quiet.
- **`lb` grid: compact rows, one open at a time, the operator's order.** Every row but the open one is one fixed
  height (its servers' heads and speed graphs, a switch under way, Start / Retry); a click on it or its chevron opens it
  and closes the other. Rows stay in the order the operator drags them to (a grip on each head, or its arrow keys; on a
  narrow page a bar with open / up / down), kept in this browser, never re-sorted by what runs. An engine card's head,
  figures and notes keep one line each: nothing under them moves while the fleet runs.
- **`lb`: a stopped server can be renamed** (`POST /lb/servers/<n>/rename {name}`): its entry, load balancer order,
  settings and state move with it. **Inkling's Uncensored weights are its recipe version only**: the old `@uncensored`
  variant of the original is gone, so a Start of the original never runs the Derisked weights by default; a fleet file
  still naming `checkpoints.inkling-2-mini-tensorfold-nvfp4.uncensored` is refused at load, naming it.
- **`lb`: a recipe's versions are one model.** Another version on a box its recipe runs on is that server's switch
  (409 `recipe_on_box` otherwise), a new server is named after the recipe and joins its recipe's load balancer, a switch
  fetches the version's files first when they are missing, and a load balancer's context window and default tag are per
  recipe, not per version.
- **`lb` grid: one row per recipe, its version chosen in the row's head.** The versions of a recipe no longer take a
  row each. Choosing one changes what the row shows and starts in this browser and sends nothing; a stopped server
  takes the chosen version when it is started.
- **`lb`: switching version unloads the running one, then loads the other in its place.** A recipe's versions are one
  server per box whose model file is swapped, at the same settings: `POST /lb/servers/<n>/version {model, restart: true}`,
  "Switch to <version>" in the grid, and the Run recipe dialog where that recipe already has the box. The gateway carries
  it through a closed page or its own restart, and checks the version's files before it unloads anything.

### Fixed
- **`lb` panel: labels were cut.** A box's CPU · GPU · MEM strip said "G…" (its tiles now stack the label over the
  figure); an open row cut its card's title and address mid-letter (they wrap); a narrow head column cut a row's name;
  on a phone the header cut its name and buttons (it is two lines) and a compact cell's label line pushed its speed
  graphs out of the cell.
- **`lb` board: a box tile says its name whole.** The figure was whole and the name took the rest: "bo…", or nothing,
  on a board three boxes across. The name comes first now, then its figure as far as it fits beside it (the counts with
  their unit, without, or the share the meter draws), measured as it is drawn; a state always shows ("not answering",
  "not set up" and "memory not reported" have a short form, and a box not set up is marked on its edge as one not
  answering is), and the tile's hover says what its line does not. The board's dialog stands on the opaque panel (a
  translucent skin showed the page through it) with its summary line whole.
- **`lb` panel on a phone: controls a finger tall, no blank end.** Header chips, section summaries, a compact row's
  "+" cells and the dock's pill have a 44px hit area; the page ended in 240px of blank under the dock's pill (the open
  dock's reserve applied there too).
- **`deploy/images`: the TensorFold Flash-Next recipe can be installed from the board.** Its base image is now pinned by
  registry digest (`native.nvidia-sm121.env`), so the pin is complete and the recipe is no longer "not available to
  install yet"; the build pulls the base by digest and no longer needs it pre-loaded on each box.
- **`lb` grid: updated in place.** A figure that moves changes that figure; the buttons beside it stay the same
  elements, so a click, the keyboard's focus and the hover survive every poll, and a row that moves keeps its cells.
- **`lb` grid: the only server up has its engine card whichever server is selected.** It drew as a bare line.
- **`lb/hw_sender`: the NVIDIA grant is part of the container's device policy.** `gpu-nvidia.yml` adds
  `device_cgroup_rules: ["c 195:* rw"]` (the driver's character major) to the container's own device policy; the
  runtime hook alone edits the device cgroup behind systemd's back, and a reload left nvidia-smi failing with
  "Failed to initialize NVML: Unknown Error" until the container restarted.
- **`fleet_telemetry`: a revoked GPU grant ends the sender; a failing reader is logged once.** When nvidia-smi
  fails and opening `/dev/nvidiactl` is EPERM (the device cgroup's refusal), the sender exits 69 naming it and
  `restart: unless-stopped` grants the device again; a GPU broken for any other reason still never ends it. A
  reader's first failure is one WARNING (source and reason), its recovery one INFO, nothing per sample.
- **`lb/health`: the sender's reason, and a `GPU SILENT` finding.** A sample with no GPU card now says the sender's
  own reason (nvidia-smi's words) instead of a generic sentence. A box the fleet names with cards that sends a fresh
  sample carrying none holds `GPU SILENT` for `hold_s` and fires with that reason; the chip and its hover title show
  the state with no figure. The box's machine card says it too: while the finding fires its GPU load tag reads
  `SILENT` in the bad tone, and the tag's and the glyph's hover titles carry the sender's reason.

## [0.1.0] — 2026-12-09

The first release, under Apache-2.0. It is a 0.x release: every service runs in daily production use, but the
configuration surface (the fleet file, the hardware types, the model and recipe libraries, the per-service `.env`
files) may still change between minor versions.

### Added
- **`lb/` — the gateway.** An always-on load balancer in front of self-hosted vLLM, SGLang and TensorFold servers,
  speaking the Anthropic `/v1/messages` and the OpenAI `/v1/chat/completions` APIs (streaming, tool use, server
  tools; a server that speaks only the OpenAI API can take Anthropic requests translated, opted in per server with
  `translate: [anthropic_messages]`). Speech-to-text is routed by task to transcription servers only. With no live server for a request it waits for one and answers 503 — never a
  stand-in model.
- **Load balancers.** The fleet file's `load_balancers:` are named routes, each with its task, its servers, its
  default model and the `default` alias, and optionally a port of its own; a named model is served as named or
  refused. The context window is the load balancer's. docs/design/load-balancers.md.
- **A fleet is YAML, not code.** `lb/fleet/fleet.yml` (gitignored; four committed examples) names the boxes, their
  cards, box groups, the servers and the load balancers. The loader refuses a missing or unknown value by name; a
  retired env name is refused at boot naming its replacement. The panel writes route changes back to the file.
- **Five libraries** (docs/design/engines.md): models, engines, accelerators, card types (every figure with its
  source) and topology; an image matrix per engine × build × accelerator, resolved at load or refused naming the
  missing piece; measurements keyed by engine × accelerator × TP.
- **Recipes** (docs/design/recipes.md): one directory a model, ready to be its own repository, with per-hardware
  targets that state every Start knob and its source, a generated README / NOTICE / LICENSE / tests, and a standalone
  one-box compose where a target has tested settings. `python -m vllm_lb.recipe_dirs render|new|check`.
- **Servers from the panel.** Start, stop, scale and unload servers on one box or a tensor-parallel cluster over
  ssh, from a box grid and a recipe runner; a Start is sized from the library and the fleet file, or refused naming
  why. Box setup over ssh checks each box and installs nothing (docs/design/box-setup.md).
- **Hardware telemetry and health.** Per-box memory, bandwidth, compute and KV-pool tiles, GPU cards and a per-box
  flight recorder, fed by the box-side sender `lb/fleet_telemetry`; health findings such as a full disk.
- **Skins.** A Customize switch with Aurora (the default), Dark, Light, Terminal green and Vibe coded, saved on the
  gateway for every browser (docs/guides/panel-skins.md); panel layout templates (docs/guides/layout-templates.md).
- **Server-side web search for Claude Code** through a bundled SearXNG; a benchmark runner and swarms with an egress
  policy that refuses LAN, CGNAT and metadata addresses.
- **`power/`** — a power panel: wake-on-LAN and shutdown of the fleet's boxes, dry-run by default.
- **`usage-mcp/`** — the fleet's own usage data as read-only MCP tools.
- **`deploy/`** — engine image recipes, checkpoint staging, a standalone one-box fleet, example proxy configs, and a
  setup wizard for coding agents (`SETUP.md`) that asks every question before it writes a file.
- **Publishability guards.** The tests fail on an operator host, address, domain, home path or hardware literal in
  shipped code, compose, examples, tests or fixtures.
- docs/guides/bring-your-own-hardware.md.

### Security
- Every service binds `127.0.0.1` only (one documented UDP exception for display-only hardware telemetry).
- No service authenticates anyone: put an authenticating reverse proxy in front (README, "Security model").
- Every HTTP service answers only the Host names it is really reached by (`LB_ALLOWED_HOSTS`,
  `POWER_ALLOWED_HOSTS`; a DNS-rebound page is refused 421) and refuses a write from another origin (403); write
  routes take `application/json` only (415), so no cross-site simple request reaches them.
- Nothing ships a credential, a key or a default secret; a missing one stops the service by name.
