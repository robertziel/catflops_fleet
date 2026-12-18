"""THE FLEET — what one deployment IS, read from its fleet file and validated before anything uses it.

AGENTS.md, operator rule 2026-10-11: a deployment is configuration, never code. Which boxes exist, every card in
each, which cards serve, which servers run across them and which load balancers route to those are a FLEET FILE
(lb/fleet/fleet.yml, gitignored like lb/.env; lb/fleet.example.yml and lb/fleet.one-host.example.yml document every key),
its directory mounted into the LB, which names the file LB_FLEET and WRITES it (vllm_lb/fleet_store.py: a board change
is saved through this same loader, the old file kept as a dated backup). One loader reads it and the hardware types it names, and REFUSES the
start — naming the file and the value — on anything missing, unknown or inconsistent. No defaults, no
auto-detection: a value the file does not state is never filled in.

  boxes:     name → hostname (as the hardware sender reports it), platform (linux/amd64 | linux/arm64: the CPU its
             images are built for), label (its GPU lane: what its servers are called, what a broker claim stamps),
             ssh (how the LB reaches it — for a server it drives), and EVERY card: nvidia-smi index, hardware type
             (vllm_lb/hardware/types/<type>.yml), serves true/false — `cards: []` for a box with no GPU (the gateway's
             host, say). A box with two different cards lists both; a card someone else uses is listed with serves: false.
             kv_offload_ram_max_gib (optional): the most GiB of the box's RAM a KV tier of a node on it may take
             (`_ram_tier`) — a SHARED box's bound, stated; absent = no tier there, never a size assumed.
             interconnect: its address on its group's link (required in a group of two or more boxes, refused in a
             one-box group); api_address: the address the gateway dials a server headed on it at (required on the head
             box of an ssh server); storage (optional): {models, images}, the dirs as THAT box sees them where recipe
             models (the Hugging Face cache layout under `models`) and engine images live (docs/design/box-groups.md) — two
             boxes naming one shared drive see one store.
  box_groups: name → boxes (HEAD FIRST), link, iface, roce, ram_usable_fraction, api_port (`_box_groups`, `BoxGroup`):
             THE BOXES CONNECTED TOGETHER — the operator's "cluster", a word the gateway keeps for the board only (the
             top-level `clusters:` is the pre-2026-12-02 servers block, refused). Every box is in exactly one group; a
             server's boxes lie in one. The group is the ONE home of its interconnect: `link` (roce | ethernet, one its
             cards' hardware types have run over), `iface` (the NIC its ranks bind) and `roce` ({hcas, gid_index}:
             NCCL_IB_HCA / NCCL_IB_GID_INDEX, exactly when the link is roce) — required in a group of two or more boxes,
             refused in a one-box group — and of what an ssh server across it launches with: ram_usable_fraction (the
             share of each box's MemTotal a start may take) and api_port (the head rank's API port: one rank container
             per box, so one port per group). Written by hand following docs/design/box-groups.md; nothing detects it.
  gateway:   {box: <name>} — the box the load balancers run on; its group is the ROOT group (`Fleet.root_group`).
  servers:   name → load_balancer (the load balancer it is attached to — or `none`: started, never routed),
             control (`CONTROLS`: `ssh` — the tp-rank pair the LB drives; `local` — a one-host node the LB
             requests and its own host applies; `none` — a node it only observes), boxes HEAD FIRST (its group is
             derived: the one holding them), url (the server's API — DERIVED for ssh: the head box's api_address on its
             group's api_port), kv_offload (ssh, optional: box → where that rank's disk tier is written — `_kv_offload`).
             An engine is a `Server` here. They are a CATALOG of what the fleet can run: two may share a box — as
             alternatives, or at once where their memory needs fit its pool (`share_problem`). EVERY LAUNCHABLE ONE IS
             IN THE RUN (cluster_run.py, 2026-12-03): its loop observes it from boot, and only its stored wish (its
             switch) starts it — `run_at_boot` is retired, refused naming `migrate`, which drops it.
             Its tensor-parallel size is DERIVED — the serving cards of its boxes — never typed beside them.
             A RECIPE SERVER (2026-12-03, `_recipe`) is an ssh server dropped from the recipe library: `recipe` (a
             library/recipes/<model-id>/recipe.yml) and `target` (one of its `<boxes>x-<type>` targets, which must be the
             shape of its boxes and their link). It offers exactly that recipe's model and target variant, and its
             prefill budget is the target's — so `choices`, `kv_cache_dtypes` and `max_num_batched_tokens` are refused
             beside them (one home). `label` is display only — the board's name for it; clients call what it serves.
             A stopped server stays in the file as it is (its switch says off); only the board's Remove takes an
             entry out (servers_api.py) — there is no "parked" state.
             A CLASSIC server is `control: broker` (`_classic`, a `Backend`): the broker starts it on demand and the
             gateway leases it — load_balancer, url and its ONE box, nothing else; one per box (the broker
             names it by its box's label). Until 2026-12-03 a server stated `ranks` (and an ssh one iface, link,
             ram_usable_fraction, url): refused naming `python -m vllm_lb.fleet migrate`, which moves them.
  load_balancers:
             name → task, default, names, loose, port (`_load_balancers`; vllm_lb/load_balancers.py): THE GATEWAY'S
             ROUTES — behind its main port, and each on its own `port` when it states one. A request goes to the server serving the model it names; a load balancer settles
             the rest — the names it claims and the order a request naming no model walks its servers in.
             Until 2026-12-02 a fleet stated `clusters:` (one of a task's saying `default: true`) and `backends:`;
             both are refused naming their replacement (`RETIRED_FLEET_KEYS`), and
             `python -m vllm_lb.fleet migrate <file>` prints such a file rewritten (fleet_migrate.py).
  (panel:    retired 2026-12-05 — the panel's look is the gateway's Appearance, runtime state chosen with the
             Customize switch (vllm_lb/appearance.py), never a deployment fact; refused naming that, RETIRED_FLEET_KEYS.)

A one-host node (control local or none) is started by its own host's deployment, not by tp-rank, so the LB cannot
read its launch off a launch record of its own — the fleet names it, once:
  model:     `<catalog id>[@<variant>]`, validated against the model catalog (vllm_lb/library, assembled by catalog.document). Required for
             control local and none; refused for control ssh, whose model is the operator's Start on the panel.
  protocols: the API families its server answers (vllm_lb/protocols.py: anthropic_messages, openai_chat,
             openai_transcriptions) — a list, or a mapping of catalog row id to one where its models run different
             images. Required for control local and none (their image is the deployment's own); refused for control
             ssh, whose build of the image matrix states them.
  translate: OPTIONAL, any server whose protocols are known at load (stated here, or its recipe's build's):
             `[anthropic_messages]` — the gateway gives it /v1/messages turns translated to the openai_chat it answers
             (messages_via_chat.py). Refused unless it answers openai_chat, and where it answers anthropic_messages.
  launch:    image (pinned by digest: one; one per engine its choices run; or, an engine with a build per model, one
             per catalog row on it — `_images`), served_name, max_model_len, max_num_seqs, gpu_memory_utilization,
             reasoning_parser, tool_call_parser — every key when the block is present, no other but the OPTIONAL
             ones, each absent = vLLM's own, never a number of ours: max_num_batched_tokens (vLLM's prefill chunk,
             `_chunk`), kv_cache_memory (the KV pool pinned in bytes, `_pin`) and kv_offload_ram_gib (a KV tier in the
             host's RAM, `_ram`, bounded by the box's kv_offload_ram_max_gib) and kv_cache_dtype (the KV cache's
             element type, `_kv_dtype`, one the IMAGE accepts); within the model's own catalog limits. Required for control local: its BOOT DEFAULT, which instead of a served_name lists
             `choices` — the models the panel may select, the boot `model` among them, each a catalog row whose
             weights fit the serving card (`_fit`); a choice's served name and checkpoint folder are its row's. The
             panel's intent moves the model and the figures (`MOVABLE`) — `validate_launch`, the one validator for the
             block and every intent, which the host's applier runs too. `python -m vllm_lb.fleet node-env <file> <cluster> [<intent.json>]` renders it,
             with the GPU from the cluster's serving card, as the KEY=VALUE lines a standalone node's compose reads.

Every PEAK, CORE COUNT and MEMORY MODEL the gateway shows comes from the cards that SERVE — `Server.serving_cards`,
`Box.serving_cards` — never from "the busiest card" and never from one LB-wide setting (operator, 2026-10-11).
"""
from __future__ import annotations

import json
import math
import posixpath
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import sys

from vllm_lb import kv_dtype, protocols, recipes, yamlfile
from vllm_lb.catalog import DECISION
from vllm_lb.cluster import KvOffload
from vllm_lb.kv_engines import kv_cache
from vllm_lb.kv_scope import IDLE_MIN_MAX
# Routing's view of a server is a separate, smaller record (load_balancers.Server); here `Server` is the declared one.
from vllm_lb.load_balancers import CLASSIC_REF, LoadBalancer, Server as RoutedServer, Table, check as check_table
from vllm_lb.hardware import PLATFORMS, HardwareProfile, compatibility, profile, types
from vllm_lb.hardware.facts import RUNTIME_GROUPS
from vllm_lb.health import HealthPolicy, parse_policy


@dataclass(frozen=True)
class Control:
    """A way a cluster is run, and what it therefore needs from the fleet — DATA, so each rule below reads a field of
    the cluster's control and no rule asks which control it is. `ranks`/`cards_per_rank`: what its executor runs,
    None = whatever is named. `ssh`: whether each rank's box names `ssh` (how the LB reaches it): "required",
    "optional" or "forbidden". `interconnect`: each of its boxes names the address its ranks talk over (`boxes.<b>.interconnect`). `model`/`launch`: the
    same three words for the cluster's keys — forbidden where the LB's own Start names them. `drives`: the LB asks for
    its starts and stops (each driven cluster under its own name: worklog/parallel-clusters.md). `selects`: the panel selects its model among the launch block's
    `choices` — each choice's served name and checkpoint folder then its catalog row's, never typed; without it the
    block names the one served name its own deployment uses. `reserves`: with the broker on, its boxes are HELD through a
    broker_parrot reservation per box before anything starts there (the pair's contract, `leases.reserve_for_cluster`
    — a one-host node on a box the broker's own lane serves too), so neither side loads onto the other's card. `frees`:
    its start first frees the boxes' RAM of the classic servers (the pair's `freeing`). `contained`: its executor runs
    the engine as a container on a box others share (deploy/standalone's node), so that box states the container's
    limits (`node_limits`) — never defaulted. `ram_usable`: its GROUP states `ram_usable_fraction`, the share of each
rank box's MemTotal a start may take (tp-rank's start gate and memory guard) — "required" or "forbidden". A card whose type does not
    list the control among its `controls` is not one it runs — `none` runs nothing, so any card."""

    name: str
    ranks: int | None
    cards_per_rank: int | None
    executor: str
    ssh: str
    interconnect: bool
    model: str
    launch: str
    drives: bool
    selects: bool
    reserves: bool
    frees: bool
    contained: bool
    ram_usable: str = "forbidden"
    #: Its GROUP names `iface`, the NIC its ranks bind NCCL/Gloo on (tp-rank's CLUSTER_IFACE), and the link and RoCE
    #: ports beside it: "required" (the server reads them from its group) or "forbidden" (it binds no NIC).
    iface: str = "forbidden"
    #: The cluster may list `choices`, the catalog rows its panel offers (`Server.offers`): "optional" or "forbidden".
    #: A local node's live under its `launch` block instead (`selects`).
    offers: str = "forbidden"
    #: May a server of it be a RECIPE SERVER (`recipe` + `target`, the board's drop: `_recipe`) — ssh for a two-box
    #: target, local for a one-box one. Such a server states no model, launch, protocols or url: its recipe, target and
    #: boxes do (`_cluster`), and every box it lands on names ssh (provisioning reaches it there).
    recipes: bool = False
    #: The cluster states `max_num_batched_tokens`, the prefill budget its ranks launch with when neither the operator's
    #: knob nor the model's own says (vLLM --max-num-batched-tokens; tp-rank's CLUSTER_MAX_NUM_BATCHED_TOKENS):
    #: "required" or "forbidden". A node's chunk is its launch block's own (`CHUNK`, optional there).
    prefill_budget: str = "forbidden"
    #: A rank may name `kv_offload`, where its disk tier is written (`kv_offload_gib`): "optional" or "forbidden".
    kv_offload: str = "forbidden"
    #: The cluster states `protocols`, the API families its server answers (protocols.py): "required" where its image
    #: is the FLEET's own (or unknown to the gateway: it only observes the server), "forbidden" where the LB launches
    #: it from the image matrix, whose build states them (images.py) — one place per image.
    protocols: str = "forbidden"
    #: Where its API URL comes from: "required" — the server states `url` (its port is its own deployment's); "derived" —
    #: the head box's `api_address` on its group's `api_port`, so an ssh rank's address and port each have ONE home
    #: (one rank container per box: one port per group), and a `url` beside them is refused as a second one.
    url: str = "required"

    def runs(self, card_type) -> bool:
        return not self.drives or self.name in card_type.controls


#: How a cluster may be controlled:
#:   ssh    lb/cluster/tp-rank over SSH: one rank per box on that box's one GPU, TP_SIZE=2, each box's SSH target and
#:          interconnect; its model is the operator's Start on the panel, so the fleet names no model or launch.
#:   local  a one-host node the LB REQUESTS and its own host APPLIES: the LB writes an intent into its state dir, a
#:          systemd applier on the host validates it (`validate_launch`, the launch block's own validator) and runs
#:          deploy/standalone/up.sh node. One rank on one card; no SSH, no peer; its model and its launch (the boot
#:          default the intent moves within) are the fleet's.
#:   none   a node this LB only observes — its own deployment starts it; its model is the fleet's, its launch may be.
CONTROLS: Mapping[str, Control] = MappingProxyType({
    "ssh": Control("ssh", ranks=2, cards_per_rank=1, executor="lb/cluster/tp-rank, over SSH", ssh="required",
                   interconnect=True, model="forbidden", launch="forbidden", drives=True, selects=False,
                   reserves=True, frees=True, contained=False, ram_usable="required", iface="required",
                   offers="optional", prefill_budget="required", kv_offload="optional", url="derived", recipes=True),
    "local": Control("local", ranks=1, cards_per_rank=1,
                     executor="its host's applier (an intent in the LB's state dir; deploy/standalone/up.sh node)",
                     ssh="forbidden", interconnect=False, model="required", launch="required", drives=True,
                     selects=True, reserves=True, frees=False, contained=True, protocols="required", recipes=True),
    "none": Control("none", ranks=None, cards_per_rank=None, executor="nothing: its own deployment starts it",
                    ssh="optional", interconnect=False, model="required", launch="optional", drives=False,
                    selects=False, reserves=False, frees=False, contained=False, protocols="required"),
})


@dataclass(frozen=True)
class Card:
    """One GPU of a box: nvidia-smi's `index` there, its hardware `type`, and whether a server of this fleet runs on
    it (`serves`)."""

    box: str
    index: int
    type: HardwareProfile
    serves: bool

    def view(self) -> dict:
        return {"box": self.box, "index": self.index, "type": self.type.key, "name": self.type.name,
                "serves": self.serves}


@dataclass(frozen=True)
class Box:
    name: str
    hostname: str
    label: str | None
    ssh: str | None
    cards: tuple[Card, ...]
    #: The CPU platform its images must be built for (`linux/amd64` | `linux/arm64`) — named, never inferred: the
    #: 5090 node needs an x86 image where the GB10 pair's are arm64. Agrees with every card type that states one.
    platform: str
    #: The most GiB of its RAM a KV tier of a node on it may take (`_ram_tier`); None = the fleet states none, so no
    #: tier runs there. A shared box's bound — and at most the host's /dev/shm, where vLLM maps the tier.
    kv_offload_ram_max_gib: int | None = None
    #: Its RAM in GiB as the fleet states it (`boxes.<b>.ram_gib`) — only where its card type states no memory of its own
    #: (a unified APU sized by the box); None where the type states it (a GB10's 128 GB) or the cards have VRAM.
    ram_gib: float | None = None
    #: THE ONE POOL ITS SERVERS SHARE, GiB (`MemoryModel.shared_pool`, `pool_problem`): its memory less what the fleet keeps
    #: free (`memory_free`, the group's where it states one) — RAM on a unified box, the serving card's VRAM on a discrete
    #: one. Derived at load (`_pools`); None with `pool_said` saying why (e.g. a box parsed without its groups).
    pool_gib: float | None = None
    #: How `pool_gib` was had, in words, said beside it in every refusal ("128 GB of RAM less 5 GiB kept free").
    pool_said: str = "the fleet's memory_free was not applied to it"
    #: The limits of a node container on it (`NODE_LIMITS`: memory_gib, cpus, pids, nice) — required where a contained
    #: node runs (Control.contained), None elsewhere. The measured gui run's guards on a box the LB, chat and broker share.
    node_limits: "NodeLimits | None" = None
    #: Its address on its group's link (`box_groups.<g>.link`): NCCL's master address and each rank's CLUSTER_HOST_IP.
    #: Required in a group of two or more boxes, refused in a one-box group (nothing to talk to). None there.
    interconnect: str | None = None
    #: The address the gateway dials a server HEADED on this box at (with its group's api_port). Required on the head
    #: box of an ssh server; None = the fleet states none.
    api_address: str | None = None
    #: Where recipe models and engine images live AS THIS BOX SEES THEM (docs/design/box-groups.md); None = the fleet names no
    #: store on it, so nothing is provisioned onto it.
    storage: "Storage | None" = None
    #: THE PORTS ITS ONE-BOX RECIPE SERVERS ARE PUBLISHED ON (`node_ports: {first, last}`, inclusive) — the operator's
    #: range, free on this box's api_address: each such server states its own `port` inside it (the board's drop writes
    #: the lowest one no server of the box holds), so two never collide and a removed one moves nobody else's address.
    #: None = the fleet states none, so no one-box recipe server runs here (refused naming the key).
    node_ports: tuple[int, int] | None = None
    #: THE HOST GROUPS A NODE CONTAINER ON IT IS ADDED TO, BY NUMBER (`gpu_groups: {video: 44, render: 992}`): what its
    #: cards' runtime attaches them through (RUNTIME_GROUPS — a ROCm card's /dev/kfd and /dev/dri are the video and
    #: render groups'). Stated, never read off the box (no auto-detection). None = the fleet states none, so no
    #: gateway-started node of a runtime that needs them runs here (refused naming the key).
    gpu_groups: "dict[str, int] | None" = None

    @property
    def serving_cards(self) -> tuple[Card, ...]:
        return tuple(c for c in self.cards if c.serves)


@dataclass(frozen=True)
class Storage:
    """A box's STORE (docs/design/box-groups.md): `models` — the dir recipe models sit in, in the Hugging Face cache layout under
    it (`<models>/hub/models--<org>--<repo>/snapshots/<rev>/`); `images` — the dir engine images are kept in. Each as
    that box sees it: two boxes naming one shared drive (one box reading another's disk over NFS) see the same items, so
    an item present at its standard path there is present for both — never fetched or copied twice. Detection is by
    the standard path, not declared here."""

    models: str
    images: str


@dataclass(frozen=True)
class Roce:
    """A group's RoCE ports: NCCL_IB_HCA's device list (`hcas`) and the GID index of their RoCE v2 IPv4 GID
    (`gid_index`) — the same on every box of the group. Until 2026-12-03 the LB's env (CLUSTER_IB_HCA /
    CLUSTER_IB_GID_INDEX, config.RETIRED_KEYS); a fact of the boxes joined, so the group's."""

    hcas: tuple[str, ...]
    gid_index: int

    def env(self) -> dict[str, str]:
        """What tp-rank reads (its `CLUSTER_IB_HCA` / `CLUSTER_IB_GID_INDEX`, validated there too)."""
        return {"CLUSTER_IB_HCA": ",".join(self.hcas), "CLUSTER_IB_GID_INDEX": str(self.gid_index)}


@dataclass(frozen=True)
class BoxGroup:
    """BOXES CONNECTED TOGETHER (`box_groups.<name>`; the operator's "cluster"): its boxes HEAD FIRST, and the one home
    of how they are joined and of what an ssh server across them launches with. A one-box group joins nothing: link,
    iface and roce are None there."""

    name: str
    boxes: tuple[str, ...]
    #: roce | ethernet (executors.LINKS_ACROSS_HOSTS), one every serving card type of the group has run over.
    link: str | None
    #: The NIC the ranks bind (NCCL_SOCKET_IFNAME / GLOO_SOCKET_IFNAME), the same name on every box.
    iface: str | None
    #: Its RoCE ports, exactly when `link` is roce.
    roce: Roce | None
    #: The share of each box's MemTotal a start may take — required on a group an ssh server runs across.
    ram_usable_fraction: float | None
    #: The head rank's API port — required on a group an ssh server runs across.
    api_port: int | None
    #: The memory its boxes keep free (`memory_free: {ram_gib, vram_gib}`), where the group states its own; None = the
    #: fleet's top-level one.
    memory_free: tuple[float, float] | None = None


@dataclass(frozen=True)
class Rank:
    box: str
    interconnect: str | None
    #: Where this rank's disk tier is written (`_kv_offload`); None = not named, and a Start with a tier is refused.
    kv_offload: KvOffload | None = None


@dataclass(frozen=True)
class ClusterModel:
    """The catalog row a cluster serves (`spec`, a vllm_lb.catalog ModelSpec) and the variant of its checkpoint
    (`variant`: None = the original, "uncensored" = its twin)."""

    spec: object
    variant: str | None

    @property
    def ref(self) -> str:
        """As the fleet file writes it: `<catalog id>[@<variant>]`."""
        return f"{self.spec.id}@{self.variant}" if self.variant else self.spec.id

    @property
    def checkpoint(self) -> str:
        """The folder its engine loads, under a models directory (MODELS_SEARCH_DIRS; a standalone node's
        EDGE_MODELS_DIR): the catalog's path for this variant — the one place it is written."""
        return self.spec.launched_from(self.variant is not None).path


@dataclass(frozen=True)
class NodeLaunch:
    """How a one-host node is launched by its own host (the fleet's `launch:` block, or an intent moved from it)."""

    image: str
    served_name: str
    max_model_len: int
    max_num_seqs: int
    #: vLLM's memory fraction; None only on a recipe server whose node engine reads none (its target states none).
    gpu_memory_utilization: float | None
    #: vLLM's prefill chunk (--max-num-batched-tokens); None = not set, vLLM's own default for the card.
    max_num_batched_tokens: int | None
    #: The KV pool PINNED, in bytes (--kv-cache-memory-bytes); None = vLLM sizes it from gpu_memory_utilization.
    kv_cache_memory: int | None
    #: A KV tier in the host's RAM, GiB (--kv-offloading-size, native backend); None = no tier.
    kv_offload_ram_gib: int | None
    #: The KV cache's element type (--kv-cache-dtype), one the image accepts; None = vLLM's own (auto), no flag.
    kv_cache_dtype: str | None
    #: vLLM's reasoning parser (--reasoning-parser); None = the block names none — a model with no thinking format,
    #: whose answers a parser would move into `reasoning` (MAI-UI-2B, 2026-10-17: every `content` empty) — no flag.
    reasoning_parser: str | None
    #: vLLM's tool-call parser (--enable-auto-tool-choice --tool-call-parser) — a CHAT cluster's, required there (the
    #: chat sends tools with tool_choice auto, which vLLM refuses without it); None for a transcription one: no flag.
    tool_call_parser: str | None
    #: The server it runs (`ENGINES`): its launch choice's catalog `node_engine` — which image it is, how it fits.
    engine: str
    #: faster-whisper's: realtime requests queued when every seat is busy (`QUEUE`); None = the service's own (a busy
    #: realtime request is answered 503 at once).
    max_queue: int | None = field(default=None, kw_only=True)
    #: faster-whisper's: CTranslate2's compute type (`COMPUTE`); None = the image's own.
    compute_type: str | None = field(default=None, kw_only=True)

    def model_lines(self) -> list[str]:
        """The node-env lines naming the checkpoint it loads — none here: its folder is its deployment's own wiring."""
        return []


@dataclass(frozen=True)
class SelectedLaunch(NodeLaunch):
    """A launch whose model is SELECTED among the fleet's `choices` (control local): it also names that model
    (`model`, its ref) and the folder it loads (`checkpoint`, the catalog's), and its served name is the catalog
    row's."""

    model: str
    checkpoint: str
    #: The drafter's folder and whether the model takes images — read by an engine that has either (TensorFold).
    draft: str = field(default="", kw_only=True)
    vision: bool = field(default=False, kw_only=True)

    def model_lines(self) -> list[str]:
        return [f"EDGE_NODE_MODEL={self.checkpoint}"]


@dataclass(frozen=True)
class Server:
    name: str
    control: str
    url: str
    ranks: tuple[Rank, ...]
    #: The cards it serves on, HEAD FIRST: each rank's box's serving cards in index order.
    serving_cards: tuple[Card, ...]
    #: What it serves — named here for a one-host node (control local, none); None for the pair (its Start names it).
    model: ClusterModel | None = None
    #: How its own host launches it — the boot default (control local: required; none: optional); None = not named.
    launch: NodeLaunch | None = None
    #: The models the panel may select (control local's `launch.choices`, the boot default among them); () elsewhere.
    choices: tuple[ClusterModel, ...] = ()
    #: The boxes of its ranks, head first — what bounds a KV tier in their RAM (`ram_tier_bound`).
    boxes: tuple[Box, ...] = ()
    #: DOES A REQUEST NAMING NO MODEL REACH IT — is it listed in the `loose` order of its task's default load
    #: balancer (`load_balancers`)? Derived from the file's load balancers, never typed. None only while parsing.
    default: bool | None = None
    #: The OpenAI API family its models answer (catalog `TASKS`) — the router's key: its declared model's and every
    #: choice's, one task (`_task`); a cluster whose Start names its model (the pair) runs the LB's own cluster
    #: profiles, which the catalog holds to `chat`.
    task: str = "chat"
    #: catalog row id → the image it runs, for every model its launch block launches (`_images`: the block's `image`,
    #: one per engine or one per model on an engine); {} with no launch. A Start resolves its choice's here.
    images: Mapping[str, str] = MappingProxyType({})
    #: choice ref → why THAT choice cannot launch (its fit refused at load: e.g. a row with no measured
    #: engine_memory); a choice absent here fits. Its Start is refused naming this (`validate_launch` runs the same
    #: fit), the node's other choices still launch — only the boot default's refusal makes the cluster `unlaunchable`.
    refused: Mapping[str, str] = MappingProxyType({})
    #: Why this server cannot launch ("" = it can): the fleet's fit refused its launch (e.g. a card type stating no
    #: measured start memory). Kept, never raised: such a server is DECLARED, NOT RUN — it blocks only itself (no
    #: loop, no backend; cluster_run.py says this reason in `/lb/status.declared`), the fleet's others run.
    unlaunchable: str = ""
    #: Are its boxes HELD through broker_parrot (the broker on)? Its control's `reserves`, unless the fleet says
    #: `reserve: false` (a node sharing its box with the broker's lane there).
    reserves: bool = False
    #: The share of each rank box's MemTotal a start may take (its group's `ram_usable_fraction`, ssh); the rest is
    #: the one reserve the start gate, the KV auto pool and tp-rank's guard keep. None where the control takes none.
    ram_usable_fraction: float | None = None
    #: The NIC its ranks talk over (its group's `iface`, ssh control): NCCL_SOCKET_IFNAME / GLOO_SOCKET_IFNAME on each
    #: rank; its address on each box is that box's `interconnect`. None where the control binds none.
    iface: str | None = None
    #: How its ranks' GPUs are joined (its group's `link`: roce | ethernet across hosts — executors.py); None where the
    #: control binds no NIC. tp-rank's CLUSTER_LINK.
    link: str | None = None
    #: The catalog rows its panel offers (fleet `choices`, ssh control), as row keys; None = every row.
    offers: tuple[str, ...] | None = None
    #: The KV dtypes it runs (fleet `kv_cache_dtypes`, ssh control); None = every one its images take.
    kv_dtypes: tuple[str, ...] | None = None
    #: The prefill budget its ranks launch with when nothing nearer says (fleet `max_num_batched_tokens`, ssh control:
    #: the operator's knob, then the model's tuned budget or its engine's own, then THIS). None where the control
    #: takes none (a node's is its launch block's).
    max_num_batched_tokens: int | None = None
    #: Whether its ranks launch an engine that TAKES that budget (2026-12-03): True for an ssh server that may run
    #: vLLM or SGLang (then `max_num_batched_tokens` is set: the loader requires it); False for one whose every offered
    #: row runs an engine choosing its own chunk (`catalog.ENGINE_REFUSES`: TensorFold — tp_rank_env sends none) and for
    #: every control that takes no budget at all.
    takes_prefill_budget: bool = False
    #: Its server's cached KV is dropped after this many idle hours (kv_retention.py); None = never by the clock.
    kv_idle_clear_hours: float | None = None
    #: catalog row id → the API families its server answers running that row (fleet `protocols`, protocols.py), for
    #: every model it serves; None where the LB launches it from the image matrix (the build states them).
    protocols: Mapping[str, tuple[str, ...]] | None = None
    #: The families the gateway translates for it (fleet `translate`, protocols.read_translate): () = none — a request
    #: of a family its server does not answer is refused. A deployment's choice, so here, never in a build's facts.
    translate: tuple[str, ...] = ()
    #: The load balancer it is attached to (fleet `load_balancer`); None = `none`: started, never routed.
    load_balancer: str | None = None
    #: The box group its boxes lie in (`box_groups`), derived — never typed on the server.
    group: str = ""
    #: Its group's RoCE ports where it binds a NIC over a roce link (tp-rank's CLUSTER_IB_*); None elsewhere.
    roce: Roce | None = None
    #: THE RECIPE it was dropped from (`recipe`: a library/recipes/<model-id>/recipe.yml) and the target of it that fits its
    #: boxes (`target`: `<boxes>x-<type>`) — `_recipe`; None for a declared server (written by hand).
    recipe: str | None = None
    target: str | None = None
    #: The board's name for it (`label`), display only; None = its fleet name.
    label: str | None = None

    @property
    def tp(self) -> int:
        """Its tensor-parallel size: the cards serving under its ranks."""
        return len(self.serving_cards)

    @property
    def engines(self) -> tuple[str, ...]:
        """The engines its launched models run (catalog `node_engine`), each once, in the order they are named."""
        models = (*((self.model,) if self.model is not None else ()), *self.choices)
        return tuple(dict.fromkeys(m.spec.node_engine for m in models))      # every one loaded has its image


@dataclass(frozen=True)
class Backend:
    """A classic server — a server the BROKER starts on demand and the gateway leases (`control: broker`): on `box`'s
    serving cards, dialled at `url`, called `name` (its key in `servers:`), attached to `load_balancer` (None = none).
    It has no loop, no switch and no Start of the gateway's, so it is no `Server`."""

    box: str
    url: str
    name: str = ""
    load_balancer: str | None = None


@dataclass(frozen=True)
class Fleet:
    source: str
    boxes: Mapping[str, Box]
    servers: Mapping[str, Server]
    backends: Mapping[str, Backend]
    #: THE GATEWAY'S ROUTES (`load_balancers:`, vllm_lb/load_balancers.py), by name, in the file's order.
    load_balancers: Mapping[str, LoadBalancer] = MappingProxyType({})
    #: THE HEALTH POLICY (`health:`, vllm_lb/health.py): opt-in — None when the file has no block, and the
    #: findings then say they are off; a block states every key (`health.parse_policy`).
    health: HealthPolicy | None = None
    #: THE BOX GROUPS (`box_groups:`), by name, in the file's order: every box in exactly one.
    box_groups: Mapping[str, BoxGroup] = MappingProxyType({})
    #: The box the load balancers run on (`gateway.box`).
    gateway: str = ""

    @property
    def root_group(self) -> str:
        """The group holding the gateway's box — the ROOT cluster on the board."""
        return next(g.name for g in self.box_groups.values() if self.gateway in g.boxes)

    def group_of(self, box: str) -> BoxGroup:
        """The one group `box` is in."""
        return next(g for g in self.box_groups.values() if box in g.boxes)

    @property
    def hw_hosts(self) -> dict[str, str]:
        """hostname → box: how the hardware listener (hw.py) labels a sender."""
        return {b.hostname: b.name for b in self.boxes.values()}


_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
#: `user@address`, the word ssh dials. Its FIRST character is a user name's ([A-Za-z0-9_]): a word starting with `-`
#: (`-oProxyCommand=…@x`) would be read by ssh as an option and run a command on the gateway (security review,
#: 2026-12-03). cluster_exec.ssh_argv and build.sh also put `--` before it — the second guard.
_SSH = re.compile(r"[A-Za-z0-9_][^@\s]*@[^@\s]+")
_IFACE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@-]{0,14}")     # a Linux interface name (IFNAMSIZ 16)
_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9.:_-]*")              # an IPv4/IPv6 address or a DNS name
_ABS_PATH = re.compile(r"/[A-Za-z0-9._/-]*")
_URL = re.compile(r"https?://[^\s/]+(?:/\S*)?")
_MODEL = re.compile(r"(?P<id>[A-Za-z0-9][A-Za-z0-9._-]*)(?:@(?P<variant>[a-z][a-z0-9_-]*))?")
#: An image PINNED: a registry image by its digest, or a local build by its image id (`docker image inspect -f
#: '{{.Id}}'`: content-addressed too) — never a tag, which moves.
_DIGEST = re.compile(r"(?:[a-z0-9][a-z0-9._/:-]*@)?sha256:[0-9a-f]{64}")
#: A docker image id, bare — what a recipe server's intent carries (`validate_launch`). BARE, because of a docker fact
#: (tested 2026-12-03): an image LOADED from an archive (`docker load`) has no repo digest, and `<tag>@<image id>`
#: (`tensorfold-mia27b:…@sha256:<id>`) does not resolve for it — docker reads the part after `@` as a registry digest
#: and finds none — while `docker run sha256:<id>` runs it. So the id stands alone, never behind a tag.
_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_PINNED = "an image pinned by digest (repo@sha256:<64 hex>) or a local build by its image id (sha256:<64 hex>)"
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/+-]*")
#: The checkpoint variants a catalog row may have, and whether a row has each.
_VARIANTS = {"uncensored": lambda spec: spec.uncensored is not None}


def variant_refs(spec) -> tuple[str, ...]:
    """Every `<id>@<variant>` catalog row `spec` has a checkpoint for — the refs a fleet file, a switch or a request
    may name beside its bare id (the original)."""
    return tuple(f"{spec.id}@{v}" for v, has in _VARIANTS.items() if has(spec))


def _keys(where: str, d: Any, required, optional=()) -> dict:
    if not isinstance(d, dict):
        raise ValueError(f"{where} must be a mapping, got {type(d).__name__}")
    missing = [k for k in required if k not in d]
    unknown = [k for k in d if k not in required and k not in optional]
    if missing or unknown:
        allowed = ", ".join([*required, *(f"{o} (optional)" for o in optional)])
        raise ValueError(f"{where} takes {allowed}"
                         + (f"; missing {', '.join(map(str, missing))}" if missing else "")
                         + (f"; unknown {', '.join(map(str, unknown))}" if unknown else ""))
    return d


#: WHERE THE BLUEPRINTS WENT (operator, 2026-10-30: "Blueprints meant to be only for agent to build their own fleet
#: settings, not something user chooses"): a blueprint is a reference setup the setup wizard prefills a deployment's
#: own answers from — never a key the LB reads. One sentence, said by every refusal that meets one (here, the switch).
BLUEPRINTS_MOVED = ("blueprints are the setup wizard's reference setups (lb/vllm_lb/library/blueprints), not a runtime "
                    "object: deploy/setup (SETUP.md; render.py --prefill) writes a blueprint's settings into this "
                    "deployment's own answers, and the fleet carries those settings themselves")
#: Fleet keys an LB no longer reads, each with what replaced it (config.RETIRED_KEYS' rule, for the fleet file): present
#: at all, the file is refused at boot naming the key — never read with it ignored.
#: HOW A FLEET FILE WRITTEN BEFORE LOAD BALANCERS IS REWRITTEN (docs/design/load-balancers.md): the operator runs it
#: once and replaces the file; the gateway never reads the old shape.
MIGRATE = "python -m vllm_lb.fleet migrate <this file> prints it rewritten"
#: A load balancer with no endpoint of its own says so (`load_balancers.<name>.port: none`).
NO_PORT = "none"
SERVERS_MOVED = (f"a fleet states `servers:` — every engine, each attached to a load balancer (`load_balancer: <name>` "
                 f"or `none`) — and `load_balancers:`, its routes; {MIGRATE}")
#: What replaced `servers.<name>.run_at_boot` (2026-12-03), said by the loader's refusal and by `migrate`, which drops it.
RUN_AT_BOOT_RETIRED = ("every launchable server is in the run from boot — its loop observes it, and only its stored "
                       "wish starts it (its switch: POST /lb/servers/<name> with {\"enabled\": true}); a server that "
                       "never ran starts nothing by itself; " + MIGRATE)
RETIRED_FLEET_KEYS = {"blueprints": (BLUEPRINTS_MOVED, "2026-10-30"),
                      "clusters": (SERVERS_MOVED, "2026-12-02"),
                      "backends": (f"a classic server is a server the broker starts: `servers.<name>: {{load_balancer: "
                                   f"<name>, control: broker, url: <url>, ranks: [{{box: <box>}}]}}`; {MIGRATE}",
                                   "2026-12-02"),
                      # THE LAUNCHER WINDOW IS RETIRED (2026-12-03): the Fleet board starts a server from a recipe, and
                      # a recipe holds the model's tested settings — a one-click selection kept in the fleet is gone.
                      "presets": ("there are no launcher presets any more: a server is started from a recipe on the "
                                  "Fleet board (\"+ Add recipe\" → its boxes → Start, POST /lb/servers {recipe, "
                                  "placements}); each model's tested settings are its recipe's "
                                  "(lb/vllm_lb/library/recipes/<model-id>/recipe.yml) — delete the `presets:` block",
                                  "2026-12-03"),
                      # THE SKINS REPLACED THE STYLES (2026-12-05): which look every page shows is the gateway's
                      # Appearance — runtime state an admin changes with the Customize switch, not a deployment fact.
                      "panel": ("the panel's look is the gateway's Appearance: chosen with the Customize switch in the "
                                "panel's header (POST /lb/appearance), kept in lb/state/appearance.json, Aurora until "
                                "someone chooses (lb/vllm_lb/appearance.py) — delete the `panel:` block (`python -m "
                                "vllm_lb.fleet migrate <file>` prints the file without it)", "2026-12-05")}
RETIRED_CLUSTER_KEYS = {"blueprint": (BLUEPRINTS_MOVED, "2026-10-30"),
                        # STOP AND REMOVE ARE TWO ACTIONS (operator, 2026-12-03, the accepted board): no third state,
                        # on any server — said here, before a server's kind is read, so every kind says it alike.
                        "parked": ("there is no parked state any more — a stopped server stays in the fleet file as "
                                   "written (its switch says off), and the board's Remove (DELETE "
                                   "/lb/servers/<name>) takes it out", "2026-12-03"),
                        "default": (f"which server takes a request naming no model is its load balancer's word: "
                                    f"`load_balancers.<name>.default` and its `loose` order; {MIGRATE}", "2026-12-02"),
                        # BOX GROUPS (2026-12-03): a server names its boxes; how they are joined is their group's.
                        "ranks": (f"a server names `boxes: [<head>, …]`, and each box's address on its group's link is "
                                  f"`boxes.<box>.interconnect` (a rank's kv_offload: `servers.<name>.kv_offload.<box>`); "
                                  f"{MIGRATE}", "2026-12-03"),
                        "iface": (f"the NIC a group's ranks bind is the group's: `box_groups.<group>.iface`; {MIGRATE}",
                                  "2026-12-03"),
                        "link": (f"how a group's boxes are joined is the group's: `box_groups.<group>.link`; {MIGRATE}",
                                 "2026-12-03"),
                        "ram_usable_fraction": (f"the share of each box's MemTotal a start may take is the group's: "
                                                f"`box_groups.<group>.ram_usable_fraction`; {MIGRATE}", "2026-12-03"),
                        # THE RUN IS EVERY LAUNCHABLE SERVER (2026-12-03, cluster_run.py): none is chosen to boot.
                        "run_at_boot": (RUN_AT_BOOT_RETIRED, "2026-12-03")}
#: A fleet with servers and no `box_groups:` is the 2026-12-02 shape: refused naming the command that adds them.
GROUPS_MISSING = (f"names no box_groups — the boxes connected together, each box in exactly one, the one home of "
                  f"their link, iface and roce (docs/design/box-groups.md); {MIGRATE}")
#: The control of a CLASSIC server (`Backend`): the broker starts it; the gateway leases it.
BROKER = "broker"


def _unretired(source: str, raw: Any) -> Any:
    """`raw` (the whole fleet document) — or ValueError naming the first RETIRED key it still carries, at the top or on
    a cluster, and what replaced it. Read before anything else, so every reader of the file (the LB, `node-env`, the
    catalog's targets) refuses it in the same words."""
    if not isinstance(raw, dict):
        return raw
    for k, (moved, since) in RETIRED_FLEET_KEYS.items():
        if k in raw:
            raise ValueError(f"{source}: {k} is retired ({since}): {moved} — remove this key")
    servers = raw.get("servers")
    for name, c in (servers.items() if isinstance(servers, dict) else ()):
        for k, (moved, since) in RETIRED_CLUSTER_KEYS.items():
            if isinstance(c, dict) and k in c:
                raise ValueError(f"{source}: servers.{name}.{k} is retired ({since}): {moved} — remove this key")
        # A model's launch is its recipe's: named where it moved, in the recipe loader's words (vllm_lb/recipes.py).
        moved = recipes.moved_off_a_server(f"servers.{name}", c) if isinstance(c, dict) else ""
        if moved:
            raise ValueError(f"{source}: {moved} — remove it from the server")
    return raw


#: The fleet file's top-level keys: what every fleet states, and what it may.
FLEET_KEYS = ("boxes", "box_groups", "gateway", "servers", "load_balancers", "memory_free")
FLEET_OPTIONAL = ("checkpoints", "health")


def _top(source: str, raw: Any) -> None:
    """The fleet document's top level checked — retired keys refused first, then every key required or known."""
    _unretired(source, raw)
    if isinstance(raw, dict) and "box_groups" not in raw:
        raise ValueError(f"{source} {GROUPS_MISSING}")
    if isinstance(raw, dict) and "memory_free" not in raw:
        raise ValueError(f"{source} names no memory_free: the GiB every box keeps free, never given to a server's pool "
                         f"— RAM on a unified box, VRAM on each card of a discrete one. Add:\n"
                         f"memory_free: {{ram_gib: 5, vram_gib: 0.5}}")
    if isinstance(raw, dict) and "gateway" not in raw:
        raise ValueError(f"{source} names no gateway: the box the load balancers run on, one of its boxes — add "
                         f"`gateway: {{box: <name>}}` (its group is the root cluster on the board)")
    _keys(f"{source}: the fleet", raw, FLEET_KEYS, FLEET_OPTIONAL)


def _text(where: str, v: Any, pattern: re.Pattern | None = None, shape: str = "") -> str:
    if not isinstance(v, str) or not v.strip() or (pattern is not None and not pattern.fullmatch(v.strip())):
        raise ValueError(f"{where} must be {shape or 'a non-empty string'}, got {v!r}")
    return v.strip()


def _named(where: str, d: Any) -> dict:
    if not isinstance(d, dict):
        raise ValueError(f"{where} must be a mapping of names, got {type(d).__name__}")
    for name in d:
        _text(f"{where} name", name, _NAME, "a name of letters, digits, '.', '_' or '-'")
    return d


def _card(where: str, box: str, raw: Any, library) -> Card:
    _keys(where, raw, ("index", "type", "serves"))
    index, serves = raw["index"], raw["serves"]
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError(f"{where}.index must be nvidia-smi's card number (0, 1, …), got {index!r}")
    if not isinstance(serves, bool):
        raise ValueError(f"{where}.serves must be true or false, got {serves!r}")
    try:
        kind = profile(raw["type"], library)
    except ValueError as exc:
        raise ValueError(f"{where}.type: {exc}") from None
    return Card(box, index, kind, serves)


def _memory_free(where: str, raw: Any) -> tuple[float, float]:
    """`memory_free: {ram_gib, vram_gib}` — GiB kept free of RAM (unified) and of each card's VRAM (discrete), both
    stated, each a number from 0."""
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping {{ram_gib: <GiB>, vram_gib: <GiB>}}, got {raw!r}")
    _keys(where, raw, MEMORY_FREE_KEYS)
    for k in MEMORY_FREE_KEYS:
        v = raw[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            raise ValueError(f"{where}.{k} must be a number of GiB from 0, got {v!r}")
    return float(raw["ram_gib"]), float(raw["vram_gib"])


def _pools(source: str, boxes: Mapping[str, Box], groups: Mapping[str, "BoxGroup"],
           free: tuple[float, float]) -> dict[str, Box]:
    """EVERY BOX'S SHARED POOL (`Box.pool_gib`): its memory less what is kept free — its group's `memory_free`, else the
    fleet's. A unified box's memory is its RAM: its card type's stated memory_gb, else the box's own `ram_gib` (refused
    naming the key where neither states it, for a box with a serving card). A discrete box's is its ONE serving card's
    VRAM (memory_gb). A box with no serving card has no pool."""
    out = {}
    for name, b in boxes.items():
        group = next((g for g in groups.values() if name in g.boxes), None)
        ram_free, vram_free = group.memory_free if group is not None and group.memory_free is not None else free
        whose = f"box_groups.{group.name}.{MEMORY_FREE}" if group is not None and group.memory_free else MEMORY_FREE
        serving = b.serving_cards
        if not serving:
            out[name] = b
            continue
        try:
            gib, said = serving[0].type.memory.pool_of(name, serving, b.ram_gib, ram_free, vram_free, whose)
        except ValueError as exc:
            raise ValueError(f"{source}: {exc}") from None
        out[name] = replace(b, pool_gib=gib, pool_said=said)
    return out


def _box(src: str, name: str, raw: Any, library) -> Box:
    where = f"{src}: boxes.{name}"
    if isinstance(raw, dict) and POOL_BOUND in raw:
        raise ValueError(f"{where}.{POOL_BOUND} is retired (2026-12-05): {POOL_BOUND_RETIRED}")
    _keys(where, raw, ("hostname", "platform", "cards"),
          ("label", "ssh", RAM_BOUND, BOX_RAM, NODE_LIMITS, "interconnect", "api_address", "storage",
           NODE_PORTS, GPU_GROUPS))
    platform = raw["platform"]
    if platform not in PLATFORMS:
        raise ValueError(f"{where}.platform must be one of {', '.join(PLATFORMS)} (the CPU its images are built for), "
                         f"got {platform!r}")
    cards_raw = raw["cards"]
    if not isinstance(cards_raw, list):
        raise ValueError(f"{where}.cards must list every card of the box ([] for a box with no GPU)")
    cards = tuple(sorted((_card(f"{where}.cards[{i}]", name, c, library) for i, c in enumerate(cards_raw)),
                         key=lambda c: c.index))
    indices = [c.index for c in cards]
    if len(set(indices)) != len(indices):
        raise ValueError(f"{where}.cards: an index is listed twice ({indices})")
    families = {type(c.type).__name__ for c in cards}
    if len(families) > 1:
        raise ValueError(f"{where}.cards mix memory families ({', '.join(sorted(families))}): a box's GPU memory "
                         f"is either its own RAM or each card's VRAM")
    for c in cards:
        if c.type.host_platform.known and c.type.host_platform.value != platform:
            raise ValueError(f"{where}.platform is {platform}, but its {c.type.key} carries the box's CPU: "
                             f"{c.type.host_platform.value} ({c.type.host_platform.source})")
        # …and a box whose CPU its card's ACCELERATOR never comes in (accelerators/<key>.yml `platforms`) has no
        # image built for it: refused here, with the accelerator's own source, before any start could ask for one.
        why = compatibility(c.type.accelerator, platform=platform)
        if why:
            raise ValueError(f"{where}.platform is {platform}, but its {c.type.key}'s accelerator: {why}")
    bound = raw.get(RAM_BOUND)
    if RAM_BOUND in raw and (not isinstance(bound, int) or isinstance(bound, bool) or bound < 1):
        raise ValueError(f"{where}.{RAM_BOUND} must be a whole number of GiB from 1 — the most of the box's RAM a KV "
                         f"tier may take — or left out for none, got {bound!r}")
    ram = raw.get(BOX_RAM)
    if BOX_RAM in raw and (isinstance(ram, bool) or not isinstance(ram, (int, float)) or ram <= 0):
        raise ValueError(f"{where}.{BOX_RAM} must be a number of GiB above 0, the box's RAM, got {ram!r}")
    refused = next((c.type.memory.box_ram_refused(c.type) for c in cards if c.serves), "")
    if BOX_RAM in raw and refused:
        raise ValueError(f"{where}.{BOX_RAM}: {refused} — remove {BOX_RAM}")
    return Box(name=name, hostname=_text(f"{where}.hostname", raw["hostname"]),
               label=_text(f"{where}.label", raw["label"], _NAME, "a lane name") if "label" in raw else None,
               ssh=_text(f"{where}.ssh", raw["ssh"], _SSH, "user@address") if "ssh" in raw else None,
               cards=cards, platform=platform, kv_offload_ram_max_gib=bound, ram_gib=float(ram) if ram is not None else None,
               node_limits=_node_limits(f"{where}.{NODE_LIMITS}", raw[NODE_LIMITS]) if NODE_LIMITS in raw else None,
               interconnect=_text(f"{where}.interconnect", raw["interconnect"], _HOST, "an address (IP or name)")
               if "interconnect" in raw else None,
               api_address=_text(f"{where}.api_address", raw["api_address"], _HOST, "an address (IP or name)")
               if "api_address" in raw else None,
               storage=_storage(f"{where}.storage", raw["storage"]) if "storage" in raw else None,
               node_ports=_node_ports(f"{where}.{NODE_PORTS}", raw[NODE_PORTS]) if NODE_PORTS in raw else None,
               gpu_groups=_gpu_groups(f"{where}.{GPU_GROUPS}", raw[GPU_GROUPS]) if GPU_GROUPS in raw else None)


def _gpu_groups(where: str, raw: Any) -> dict[str, int]:
    """`gpu_groups: {<group>: <gid>, …}` — every group of some runtime (RUNTIME_GROUPS), each a numeric id from 0, and
    together exactly one runtime's set — or ValueError naming the key."""
    sets = {gs for gs in RUNTIME_GROUPS.values() if gs}
    if not isinstance(raw, dict) or tuple(sorted(raw)) not in {tuple(sorted(g)) for g in sets}:
        raise ValueError(f"{where} must name the host groups its cards' runtime attaches them through, by numeric id: "
                         + " or ".join("{" + ", ".join(f"{g}: <gid>" for g in gs) + "}" for gs in sorted(sets))
                         + f" (getent group <name> on the box), got {raw!r}")
    for g, gid in raw.items():
        if isinstance(gid, bool) or not isinstance(gid, int) or gid < 0:
            raise ValueError(f"{where}.{g} must be the group's numeric id (getent group {g} on the box), got {gid!r}")
    return dict(raw)


def _port(where: str, v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 65535:
        raise ValueError(f"{where} must be a TCP port (1-65535), got {v!r}")
    return v


def _node_port(where: str, v: Any, box: Box) -> int:
    """A one-box recipe server's `port`: a TCP port inside its box's `node_ports` — or ValueError naming the key."""
    port = _port(f"{where}.{PORT}", v)
    if box.node_ports is None:
        raise ValueError(f"{where}: a one-box recipe server is published on a port of its box's range, and box "
                         f"{box.name!r} states none (boxes.{box.name}.{NODE_PORTS}: {{first, last}}, ports free on its "
                         f"api_address)")
    first, last = box.node_ports
    if not first <= port <= last:
        raise ValueError(f"{where}.{PORT} {port} is outside box {box.name!r}'s {NODE_PORTS} ({first}-{last})")
    return port


def _address(url: str) -> tuple[str, int | None]:
    """(host, port) of an http(s) URL — the port its scheme implies when it names none."""
    from urllib.parse import urlsplit
    u = urlsplit(url)
    return (u.hostname or ""), (u.port or {"http": 80, "https": 443}.get(u.scheme))


def _published_once(source: str, clusters: Mapping[str, "Server"], backends: Mapping[str, "Backend"],
                    boxes: Mapping[str, Box], groups: Mapping[str, "BoxGroup"]) -> None:
    """EVERY ONE-BOX RECIPE SERVER HAS AN ADDRESS OF ITS OWN: no other server — another recipe server's port, a hand-
    written url, a classic server's — is published at its box's api_address on its port, and no group's api_port
    (a pair's head rank) lies inside a box's node_ports. Two ssh servers of one group share their group's address by
    design (alternatives on the same boxes); a one-box recipe server never shares one."""
    for g in groups.values():
        for b in g.boxes:
            ports = boxes[b].node_ports
            if g.api_port is not None and ports is not None and ports[0] <= g.api_port <= ports[1]:
                raise ValueError(f"{source}: boxes.{b}.{NODE_PORTS} ({ports[0]}-{ports[1]}) holds "
                                 f"box_groups.{g.name}.api_port {g.api_port}, its pair's head rank's port")
    held: dict[tuple[str, int | None], str] = {}
    for c in clusters.values():
        if c.recipe is not None and c.control == "local":
            at = _address(c.url)
            if at in held:
                raise ValueError(f"{source}: servers.{c.name} and servers.{held[at]} are both published at "
                                 f"{at[0]}:{at[1]}: give each its own port of boxes.{c.boxes[0].name}.{NODE_PORTS}")
            held[at] = c.name
    for c in clusters.values():
        if not (c.recipe is not None and c.control == "local") and _address(c.url) in held:
            raise ValueError(f"{source}: servers.{c.name}'s url {c.url} is servers.{held[_address(c.url)]}'s address "
                             f"(a one-box recipe server's port): keep boxes.<box>.{NODE_PORTS} off ports other servers "
                             f"use")
    for b in backends.values():
        if _address(b.url) in held:
            raise ValueError(f"{source}: classic server {b.name}'s url {b.url} is servers.{held[_address(b.url)]}'s "
                             f"address (a one-box recipe server's port): keep boxes.<box>.{NODE_PORTS} off ports other "
                             f"servers use")


def _node_ports(where: str, raw: Any) -> tuple[int, int]:
    """`node_ports: {first, last}` — an inclusive range of TCP ports, first ≤ last, or ValueError naming it."""
    _keys(where, raw, ("first", "last"))
    first, last = _port(f"{where}.first", raw["first"]), _port(f"{where}.last", raw["last"])
    if first > last:
        raise ValueError(f"{where}: first ({first}) is above last ({last})")
    return first, last


#: A dir as a box sees it: absolute, or under that box's own home (`~/…`, the ssh user's).
_BOX_DIR = re.compile(r"(?:/|~/)[A-Za-z0-9._/-]*")


def _storage(where: str, raw: Any) -> Storage:
    """`storage: {models, images}` — each a plain dir as THAT box sees it (absolute, or `~/…`), or ValueError."""
    _keys(where, raw, ("models", "images"))
    out = {}
    for key in ("models", "images"):
        v = _text(f"{where}.{key}", raw[key], _BOX_DIR, "a dir as this box sees it: absolute, or ~/… under its home")
        if posixpath.normpath(v) != v.rstrip("/") or v in ("/", "~/"):
            raise ValueError(f"{where}.{key} must be a plain dir ({posixpath.normpath(v)!r}), got {v!r}")
        out[key] = v.rstrip("/")
    return Storage(**out)


#: The HCA names tp-rank takes (its CLUSTER_IB_HCA check: `[A-Za-z0-9_]+(:1)?`, at most four).
_HCA = re.compile(r"[A-Za-z0-9_]+(?::1)?")


def _roce(where: str, raw: Any) -> Roce:
    """`roce: {hcas, gid_index}` — NCCL_IB_HCA's devices (1-4, tp-rank's own bound) and their RoCE v2 GID index."""
    _keys(where, raw, ("hcas", "gid_index"))
    hcas, gid = raw["hcas"], raw["gid_index"]
    if not isinstance(hcas, list) or not 1 <= len(hcas) <= 4 or not all(
            isinstance(h, str) and _HCA.fullmatch(h) for h in hcas) or len(set(hcas)) != len(hcas):
        raise ValueError(f"{where}.hcas must list the RDMA devices NCCL uses (1 to 4 names of [A-Za-z0-9_], each "
                         f"once, as /sys/class/infiniband lists them), got {hcas!r}")
    if isinstance(gid, bool) or not isinstance(gid, int) or not 0 <= gid <= 255:
        raise ValueError(f"{where}.gid_index must be the index of their RoCE v2 IPv4 GID (0-255), got {gid!r}")
    return Roce(tuple(hcas), gid)


def _box_groups(src: str, raw: Any, boxes: Mapping[str, Box]) -> dict[str, BoxGroup]:
    """THE BOX GROUPS (`box_groups:`): every box in exactly one; a group of two or more states its link (one its
    serving cards' types have run over), iface, roce exactly when the link is roce, and each box's interconnect; a
    one-box group none of those. ram_usable_fraction and api_port may be stated on any group (an ssh server across
    it requires them: `_cluster`). Hand-written (docs/design/box-groups.md): nothing here probes or fills one."""
    from vllm_lb.executors import LINKS_ACROSS_HOSTS
    where = f"{src}: box_groups"
    out: dict[str, BoxGroup] = {}
    held: dict[str, str] = {}
    for name, g in _named(where, raw).items():
        w = f"{where}.{name}"
        _keys(w, g, ("boxes",), ("link", "iface", "roce", "ram_usable_fraction", "api_port", MEMORY_FREE))
        listed = g["boxes"]
        if not isinstance(listed, list) or not listed or not all(isinstance(b, str) for b in listed):
            raise ValueError(f"{w}.boxes must list its boxes, head first, got {listed!r}")
        for b in listed:
            if b not in boxes:
                raise ValueError(f"{w}.boxes: {b!r} is no box of this fleet")
            if b in held:
                raise ValueError(f"{src}: box {b!r} is in two groups, box_groups.{held[b]} and box_groups.{name}: a box "
                                 f"is in exactly one")
            held[b] = name
        joined = len(listed) > 1
        for key in ("link", "iface", "roce"):
            if not joined and key in g:
                raise ValueError(f"{w}.{key}: a one-box group joins nothing — it states no link, iface or roce")
            if joined and key in ("link", "iface") and key not in g:
                raise ValueError(f"{w} joins {len(listed)} boxes, so it states its {key} "
                                 f"({'roce | ethernet: how they are joined' if key == 'link' else 'the NIC its ranks bind, e.g. bond0'})")
        link = g.get("link")
        if joined and link not in LINKS_ACROSS_HOSTS:
            raise ValueError(f"{w}.link must be one of {', '.join(LINKS_ACROSS_HOSTS)} (how boxes are joined), "
                             f"got {link!r}")
        for b in listed:
            box = boxes[b]
            if joined and box.interconnect is None:
                raise ValueError(f"{src}: boxes.{b} is in box_groups.{name}, which joins {len(listed)} boxes: it "
                                 f"states its interconnect (its address on the group's {link} link)")
            if not joined and box.interconnect is not None:
                raise ValueError(f"{src}: boxes.{b}.interconnect: its group box_groups.{name} is that box alone — no "
                                 f"link to have an address on")
            for card in (box.serving_cards if joined else ()):
                links = card.type.links
                if not links.known or link not in links.value:
                    raise ValueError(f"{w}.link {link}: box {b}'s {card.type.key} has run over "
                                     f"{', '.join(links.value) if links.known else 'no recorded link'} "
                                     f"({links.source})")
        if (link == "roce") != ("roce" in g):
            raise ValueError(f"{w}: " + ("a roce link states its RoCE ports: roce: {hcas: [<NCCL_IB_HCA devices>], "
                                         "gid_index: <their RoCE v2 GID index>}" if link == "roce"
                                         else f"roce is said only on a roce link, not {link}"))
        fraction = g.get("ram_usable_fraction")
        if "ram_usable_fraction" in g and (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
                                           or not 0 < fraction < 1):
            raise ValueError(f"{w}.ram_usable_fraction must be a number between 0 and 1 (the share of each box's "
                             f"MemTotal a start may take, e.g. 0.98), got {fraction!r}")
        port = g.get("api_port")
        if "api_port" in g and (isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535):
            raise ValueError(f"{w}.api_port must be a TCP port (1-65535), got {port!r}")
        out[name] = BoxGroup(name=name, boxes=tuple(listed), link=link,
                             iface=_text(f"{w}.iface", g["iface"], _IFACE, "an interface name, e.g. bond0")
                             if "iface" in g else None,
                             roce=_roce(f"{w}.roce", g["roce"]) if "roce" in g else None,
                             ram_usable_fraction=float(fraction) if fraction is not None else None, api_port=port,
                             memory_free=_memory_free(f"{w}.{MEMORY_FREE}", g[MEMORY_FREE]) if MEMORY_FREE in g else None)
    alone = [b for b in boxes if b not in held]
    if alone:
        raise ValueError(f"{src}: boxes.{alone[0]} is in no group: every box is in exactly one box_groups entry "
                         f"(a box connected to nothing is a group of its own: `{alone[0]}: {{boxes: [{alone[0]}]}}`)")
    return out


def _gateway(src: str, raw: Any, boxes: Mapping[str, Box]) -> str:
    """`gateway: {box}` — the box the load balancers run on, one of the fleet's."""
    _keys(f"{src}: gateway", raw, ("box",))
    box = raw["box"]
    if not isinstance(box, str) or box not in boxes:
        raise ValueError(f"{src}: gateway.box {box!r} is no box of this fleet; it has {', '.join(boxes)}")
    return box


@dataclass(frozen=True)
class NodeLimits:
    """A node container's bounds on its box: memory (GiB, swap none: memswap_limit = mem_limit), CPUs, processes, and
    the niceness its engine runs at. The measured gui run's own guards (2026-10-17): the one live failure there was a
    process explosion only the memcg contained, and a cold torch.compile takes every core for minutes."""
    memory_gib: int
    cpus: float
    pids: int
    nice: int
    #: THE CRASH GUARD (2026-12-04): how many restarts of the node container on ONE identical engine refusal its applier
    #: lets docker make before it stops the container and reports the refusal (node_applier.crash_guard) — two
    #: TensorFold nodes refused their start 56 and 53 times under `restart: unless-stopped`, retried every minute.
    crash_restarts: int

    def lines(self) -> list[str]:
        return [f"EDGE_NODE_MEMORY={self.memory_gib}g", f"EDGE_NODE_CPUS={self.cpus:g}",
                f"EDGE_NODE_PIDS_LIMIT={self.pids}", f"EDGE_NODE_NICE={self.nice}",
                f"EDGE_NODE_CRASH_RESTARTS={self.crash_restarts}"]


def _node_limits(where: str, raw: Any) -> NodeLimits:
    """`node_limits` — every key stated, each in range, or ValueError naming it; nothing defaulted."""
    _keys(where, raw, ("memory_gib", "cpus", "pids", "nice", "crash_restarts"))
    whole = lambda v: isinstance(v, int) and not isinstance(v, bool)     # noqa: E731
    if not whole(raw["memory_gib"]) or raw["memory_gib"] < 1:
        raise ValueError(f"{where}.memory_gib must be a whole number of GiB from 1, got {raw['memory_gib']!r}")
    cpus = raw["cpus"]
    if not isinstance(cpus, (int, float)) or isinstance(cpus, bool) or not cpus > 0:
        raise ValueError(f"{where}.cpus must be a number of CPUs above 0, got {cpus!r}")
    if not whole(raw["pids"]) or raw["pids"] < 1:
        raise ValueError(f"{where}.pids must be a whole number of processes from 1, got {raw['pids']!r}")
    if not whole(raw["nice"]) or not -20 <= raw["nice"] <= 19:
        raise ValueError(f"{where}.nice must be a niceness from -20 to 19, got {raw['nice']!r}")
    if not whole(raw["crash_restarts"]) or raw["crash_restarts"] < 1:
        raise ValueError(f"{where}.crash_restarts must be a whole number of restarts from 1 (how many times the node may "
                         f"restart on one identical engine refusal before its applier stops it), got "
                         f"{raw['crash_restarts']!r}")
    return NodeLimits(raw["memory_gib"], cpus, raw["pids"], raw["nice"], raw["crash_restarts"])


def _model(where: str, raw: Any, catalog, *, store: bool = False) -> ClusterModel:
    """A server's model reference, resolved. A STORE MODEL (`ModelSpec.in_store`: nobody staged it by hand; its folder
    is the standard layout in each box's store, put there by provisioning) only on a recipe server (`store`): a server
    written by hand launches from the checkpoints the fleet file names, so it is refused naming that key."""
    m = _MODEL.fullmatch(raw) if isinstance(raw, str) else None
    if m is None:
        raise ValueError(f"{where}.model must be <catalog id>[@<variant>], got {raw!r}")
    if catalog.error:
        raise ValueError(f"{where}.model {raw!r}: the model catalog could not be loaded: {catalog.error}")
    spec = catalog.get(m["id"])
    if (spec is None or (spec.in_store and not store)) and catalog.unstaged(m["id"]) is not None:
        raise ValueError(f"{where}.model: {m['id']} is not staged in this deployment: {catalog.unstaged(m['id'])}")
    if spec is None:
        raise ValueError(f"{where}.model: no model {m['id']!r} in the catalog; it has "
                         f"{', '.join(s.id for s in catalog.specs)}")
    variant = m["variant"]
    if variant is not None and variant not in _VARIANTS:
        raise ValueError(f"{where}.model: no variant {variant!r}; the catalog's variants are {', '.join(_VARIANTS)}")
    if variant is not None and not _VARIANTS[variant](spec):
        raise ValueError(f"{where}.model: {spec.id} has no {variant} variant in the catalog")
    return ClusterModel(spec=spec, variant=variant)


#: The launch keys an intent may move (`validate_launch`): the model (one of the fleet's `choices`), the figures the
#: catalog bounds, vLLM's prefill chunk (`CHUNK`, which vLLM bounds), the KV pool pinned (`PIN`) and a KV tier in the
#: host's RAM (`RAM_TIER`, which the box bounds). The image and the parsers are the fleet file's alone, and a served
#: name or a checkpoint follows the model — an intent naming one is refused, so nothing the LB writes picks what its
#: host runs.
CHUNK = "max_num_batched_tokens"
#: THE KV POOL PINNED, in bytes — vLLM's --kv-cache-memory-bytes (engine/arg_utils.py:1352 @2eb491e), the pair's
#: knob by the pair's own name (cluster.py `kv_cache_memory`, tp-rank CLUSTER_KV_CACHE_MEMORY). With it vLLM SKIPS its
#: profile-based sizing ("This does not respect the gpu_memory_utilization config", v1/worker/gpu_worker.py:635-660),
#: while its start check on the fraction still runs (`request_memory`, v1/worker/utils.py:716-770, called at
#: gpu_worker.py:521 whatever the pin) — so a fraction the card's free memory cannot meet ("0.99" on a card with
#: 30.85 of 31.36 GiB free) does not start (`_start_check` refuses it in those numbers), and a pinned pool is the
#: honest way to give the KV the whole card. The fit prices a pinned launch on the WHOLE card (`launch_fit`); the
#: fraction stays, for vLLM's start check alone.
PIN = "kv_cache_memory"
#: A KV TIER IN THE HOST'S RAM, GiB — vLLM's --kv-offloading-size with --kv-offloading-backend native (arg_utils.py
#: :1405-1408): the OffloadingConnector (config/vllm.py:1115-1122), which supports the hybrid KV cache manager
#: (offloading_connector.py:53 `SupportsHMA`, so a GDN model keeps it; its linear-attention states are offloaded as
#: align-mode boundary states, offloading/scheduler.py:155-173). What it does: every step it COPIES each scheduled
#: request's completed blocks to the tier (write-through, offloading/scheduler.py:1570-1594 `_build_store_jobs`), a
#: preempted request's pending copies are finished before its blocks are reused (:1856-1863; worker.py:219-244), and
#: when that request is scheduled again its KV is LOADED back into VRAM blocks of its own before it runs
#: (v1/core/sched/scheduler.py:979, :1323 WAITING_FOR_REMOTE_KVS, :3188-3199) instead of recomputed — decode never
#: reads host RAM, and the tier raises no concurrency: the requests decoding at once are still the GPU pool's. vLLM's
#: default `offload_prompt_only` (v1/kv_offload/base.py:620) stores PROMPT blocks only, so the tokens a request
#: generated before its preemption are recomputed (kv_connector_extra_config {"offload_prompt_only": false} through
#: --kv-transfer-config would store them too, config/vllm.py:1112-1123 merging it; not exposed). The tier is an mmap
#: in the host's /dev/shm (v1/kv_offload/cpu/shared_offload_region.py:110), pinned whole at boot (cudaHostRegister,
#: v1/kv_offload/cpu/gpu_worker.py:199-240) — so the box's bound (`RAM_BOUND`) is RAM taken from the start, and vLLM
#: refuses a tier larger than /dev/shm's free space (vllm/distributed/device_communicators/shm_broadcast.py:249-258).
#: It takes no GPU memory: host-pinned buffers (gpu_worker.py:243-252, :806-822), copied by DMA on side streams.
RAM_TIER = "kv_offload_ram_gib"
#: The box key bounding RAM_TIER on it.
RAM_BOUND = "kv_offload_ram_max_gib"
#: RETIRED (2026-12-05): a box's hand-set pool bound. Its pool is derived: its memory less `memory_free` (`_pools`).
POOL_BOUND = "gpu_ram_max_gib"
POOL_BOUND_RETIRED = ("a box's shared pool is its memory less what the fleet keeps free: the top-level `memory_free: "
                      "{ram_gib, vram_gib}` (a group may state its own), and `boxes.<box>.ram_gib` where its card type "
                      "states no memory — remove this key")
#: THE MEMORY KEPT FREE on every box (`memory_free: {ram_gib, vram_gib}`, top level; a box group may state its own):
#: GiB of RAM on a unified box, of VRAM on each serving card of a discrete one, never given to a server's pool.
MEMORY_FREE, MEMORY_FREE_KEYS = "memory_free", ("ram_gib", "vram_gib")
#: A box's RAM where its card type states none (a unified APU: the box's own RAM).
BOX_RAM = "ram_gib"
#: A box's node-container limits (`NodeLimits`), required on a box a contained node runs on (Control.contained).
NODE_LIMITS = "node_limits"
#: The box key of its one-box recipe servers' ports (`Box.node_ports`), and the server key naming one of them.
NODE_PORTS, PORT = "node_ports", "port"
#: The box key of the host groups its node containers join by number (`Box.gpu_groups`), each card runtime's set
#: being the hardware library's (facts.RUNTIME_GROUPS).
GPU_GROUPS = "gpu_groups"
#: THE KV CACHE'S ELEMENT TYPE — vLLM's --kv-cache-dtype (nvfp4, fp8_e4m3, … operator 2026-10-22: "implement KV nvfp4
#: to our models"). Which values a node may take is its IMAGE's own CacheDType (vllm/config/cache.py), read out of each
#: image into the ONE KV dtype library (vllm_lb/kv_dtype.py, kv_cache_dtypes.json) keyed by the pinned ref, with the
#: arch a value runs on — the build decides, not the card name: the gui node's ROCm build has no fp4 value at all.
KV_DTYPE = "kv_cache_dtype"
#: FASTER-WHISPER'S OWN KNOBS (`FasterWhisperEngine`): the realtime queue behind its seats — the service's
#: MAX_QUEUE_SIZE with FAIL_FAST_WHEN_BUSY off — and CTranslate2's compute type (COMPUTE_TYPE).
QUEUE, COMPUTE = "max_queue", "compute_type"
MOVABLE = ("model", "max_model_len", "max_num_seqs", "gpu_memory_utilization", CHUNK, PIN, RAM_TIER, KV_DTYPE, QUEUE,
           COMPUTE)
_FIGURES = ("max_model_len", "max_num_seqs", "gpu_memory_utilization")
_FIXED = ("image", "reasoning_parser", "tool_call_parser")
#: The launch keys a TASK requires (a chat node's tool parser) — refused on a cluster of any other task, where they would
#: be flags the engine does not serve with.
TASK_KEYS = {"chat": ("tool_call_parser",), "transcription": (), "decision": ()}
_DERIVED = ("served_name", "checkpoint")
#: The launch keys a block may leave out: absent is the ENGINE's own default, which no value of ours stands in for.
OPTIONAL = (CHUNK, PIN, RAM_TIER, KV_DTYPE, QUEUE, COMPUTE)
#: Fixed keys a block may leave out: absent passes no flag (no reasoning parser: vLLM parses no thinking). The tool parser
#: is its task's (`TASK_KEYS`).
OPTIONAL_FIXED = ("reasoning_parser", "tool_call_parser")
#: The quant methods the node's MFU byte-size patch knows (deploy/standalone/vllm-mfu/sitecustomize.py, tp-rank's
#: heredoc byte for byte): a checkpoint reporting one gets it (EDGE_NODE_MFU_PATCH=on), any other none — the patch's
#: sitecustomize recursed under ROCm's platform probe on a BF16 model that needed nothing of it (2026-10-17).
MFU_PATCHED_QUANTS = ("modelopt_mixed",)
#: The node-env lines (`node_env`) that may be EMPTY — an optional key left to vLLM. Rendered either way: node.env is
#: read after the server file (later wins), so the empty line is what keeps a server file's own value from standing in
#: for vLLM's default. deploy/standalone/.env.example documents each commented out (deploy/tests pins the two alike).
OPTIONAL_NODE_ENV = ("EDGE_NODE_MAX_NUM_BATCHED_TOKENS", "EDGE_NODE_KV_CACHE_MEMORY", "EDGE_NODE_KV_OFFLOAD_RAM_GIB",
                     "EDGE_NODE_REASONING_PARSER", "EDGE_NODE_KV_CACHE_DTYPE", "EDGE_NODE_TOOL_CALL_PARSER",
                     "EDGE_NODE_MAX_QUEUE", "EDGE_NODE_COMPUTE_TYPE", "EDGE_NODE_VISION", "EDGE_NODE_DRAFT")


def _launch_keys(control: Control) -> tuple[str, ...]:
    """The keys a launch block of `control` takes: the image, the figures and the parsers, and either the models the
    panel selects among (`choices`) or the one served name its own deployment uses."""
    return ("image", *(() if control.selects else ("served_name",)), *_FIGURES,
            *(("choices",) if control.selects else ()))


def _figures(w: str, raw: Mapping, model: ClusterModel, *, fraction: bool = True) -> tuple[int, int, float | None]:
    """(max_model_len, max_num_seqs, gpu_memory_utilization) within `model`'s catalog limits — or ValueError in the
    words a launch block and an intent share. `fraction` False: a recipe server's node engine reads no memory fraction
    (fleet.NodeEngine.reads), so its target states none and a value is refused — None is returned."""
    limits = model.spec.limits
    length, seqs, util = raw["max_model_len"], raw["max_num_seqs"], raw["gpu_memory_utilization"]
    if not isinstance(length, int) or isinstance(length, bool) or not 0 < length <= limits.max_model_len:
        raise ValueError(f"{w}.max_model_len must be a whole number of tokens up to {model.spec.id}'s "
                         f"{limits.max_model_len:,}, got {length!r}")
    lo, hi = limits.max_num_seqs
    if not isinstance(seqs, int) or isinstance(seqs, bool) or not lo <= seqs <= hi:
        raise ValueError(f"{w}.max_num_seqs must be a whole number in {model.spec.id}'s {lo}..{hi}, got {seqs!r}")
    if not fraction:
        if util is not None:
            raise ValueError(f"{w}.gpu_memory_utilization: {model.spec.id}'s engine reads no memory fraction")
        return length, seqs, None
    if not isinstance(util, (int, float)) or isinstance(util, bool) or not 0 < util <= 1:
        raise ValueError(f"{w}.gpu_memory_utilization must be a fraction in (0, 1], got {util!r}")
    return length, seqs, float(util)


def _chunk(w: str, raw: Mapping, seqs: int) -> int | None:
    """vLLM's prefill chunk (`max_num_batched_tokens`) as a launch asks for it — None when it names none or null, vLLM's
    own default — or ValueError in the words a launch block and an intent share. vLLM's OWN rules, read in its source at
    the image the 5090 node runs (v0.31.1rc1.dev273 = vllm-project/vllm 2eb491e, vllm/config/scheduler.py): the field is
    `Field(ge=1)` (:48), and `verify_max_model_len` raises "max_num_batched_tokens (…) must be greater than or equal to
    max_num_seqs (…)" (:328). Its other check on the chunk — at least max_model_len — binds only with chunked prefill
    off, and vLLM turns it on for every generative model (vllm/config/model.py `is_chunked_prefill_supported`)."""
    value = raw.get(CHUNK)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{w}.{CHUNK} must be a whole number of tokens from 1, or left out for vLLM's own default, "
                         f"got {value!r}")
    if value < seqs:
        raise ValueError(f"{w}.{CHUNK} {value:,} is under max_num_seqs {seqs:,}: vLLM refuses a prefill chunk smaller "
                         f"than its seats (\"must be greater than or equal to max_num_seqs\")")
    return value


def _pin(w: str, raw: Mapping) -> int | None:
    """The KV pool a launch pins (`PIN`), in bytes — None when it names none or null: vLLM sizes the pool from
    gpu_memory_utilization. Whether the card holds it, and one request, is the fit's (`_fit`)."""
    value = raw.get(PIN)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{w}.{PIN} must be a whole number of bytes (vLLM's --kv-cache-memory-bytes), or left out for "
                         f"vLLM to size the pool from gpu_memory_utilization, got {value!r}")
    return value


def _ram(w: str, raw: Mapping) -> int | None:
    """The KV tier a launch asks in the host's RAM (`RAM_TIER`), in GiB — None when it names none or null: no tier. 0 is
    not off — vLLM's spec raises without cpu_bytes_to_use (v1/kv_offload/cpu/spec.py:96-100) — so off is null. Whether
    the box allows it is `_ram_tier`'s."""
    value = raw.get(RAM_TIER)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{w}.{RAM_TIER} must be a whole number of GiB from 1 (vLLM's --kv-offloading-size), or left "
                         f"out for no RAM tier, got {value!r}")
    return value


def _queue(w: str, raw: Mapping) -> int | None:
    """The realtime queue a launch asks (`QUEUE`) — None when it names none or null: the service's own (fail fast)."""
    value = raw.get(QUEUE)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{w}.{QUEUE} must be a whole number of requests from 1, or left out for none (a busy request "
                         f"is answered 503 at once), got {value!r}")
    return value


def _compute(w: str, raw: Mapping) -> str | None:
    """The compute type a launch asks (`COMPUTE`) — None when it names none or null: the image's own. Which values the
    engine runs is its own (`FasterWhisperEngine.COMPUTE_TYPES`)."""
    value = raw.get(COMPUTE)
    if value is None:
        return None
    return _text(f"{w}.{COMPUTE}", value, _TOKEN, "one token")


def _kv_dtype(w: str, value: Any, image: str, cards) -> str | None:
    """The KV cache's element type a launch asks (`KV_DTYPE`) — None when it names none or null: vLLM's own. Otherwise
    one `image` accepts on `cards`' arch (kv_dtype.library); an image the library has no record of takes none."""
    if value is None:
        return None
    why = kv_dtype.library().problem(image, value, [c.type.arch.value for c in cards])
    if why:
        raise ValueError(f"{w}.{KV_DTYPE} {value!r}: {why}")
    return value


def _tier_bound(cards, boxes: Mapping[str, Box]) -> tuple[int | None, str, str]:
    """(the most GiB a KV tier in the host's RAM may take on `cards`, the box that bounds it, "") — or (None, "", why
    none may): the cards' memory family's own refusal (unified memory: hardware/memory.py), else a box that states no
    `RAM_BOUND`, which is never assumed."""
    for card in cards:
        why = card.type.memory.ram_tier_refusal
        if why:
            return None, "", f"{why} ({card.type.key} on box {card.box!r})"
    bounds = []
    for name in dict.fromkeys(c.box for c in cards):
        box = boxes.get(name)
        bound = box.kv_offload_ram_max_gib if box is not None else None
        if bound is None:
            return None, "", (f"box {name!r} states no {RAM_BOUND}: the most of its RAM a KV tier may take is the "
                              f"fleet file's to say, never assumed")
        bounds.append((bound, name))
    if not bounds:
        return None, "", "no card serves it"
    bound, name = min(bounds)
    return bound, name, ""


def ram_tier_bound(cluster: "Server") -> tuple[int | None, str]:
    """(the most GiB of host RAM a KV tier of `cluster`'s node may take, "") — or (None, why it may take none) — as the
    validator judges it (`_ram_tier`), for the panel to offer and say."""
    bound, _, why = _tier_bound(cluster.serving_cards, {b.name: b for b in cluster.boxes})
    return bound, why


def _ram_tier(w: str, gib: int | None, cards, boxes: Mapping[str, Box]) -> None:
    """A KV tier of `gib` GiB in the host's RAM on `cards` — refused where their family adds nothing by it, where a box
    states no bound, or past the bound, in words naming it. None (no tier) always passes."""
    if gib is None:
        return
    bound, name, why = _tier_bound(cards, boxes)
    if why:
        raise ValueError(f"{w}.{RAM_TIER} {gib} GiB: {why}")
    if gib > bound:
        raise ValueError(f"{w}.{RAM_TIER} {gib} GiB > the bound of box {name!r} ({RAM_BOUND} {bound} GiB, the fleet "
                         f"file's): vLLM maps the tier in the host's /dev/shm, pinned whole at start, and refuses one "
                         f"larger than its free space (vllm/distributed/device_communicators/shm_broadcast.py:249-258 "
                         f"@2eb491e) — the bound is set at or under it")


GIB = 1 << 30


@dataclass(frozen=True)
class Fit:
    """What one launch needs on its card and what it may take, in GiB: the model's weights, what the engine holds
    beside them and the KV (`overhead_gib`), the KV pool ONE request of its max_model_len needs, and its share of the
    card. A figure the catalog does not state for one card is None, and `why` says which. `overhead_chunk`: the prefill
    chunk the overhead was measured at (None = not stated); `note`: what the fit says of the launch's own chunk where it
    is checked but not priced as itself — a smaller chunk, charged the measured overhead ("" otherwise)."""

    weights_gib: float
    overhead_gib: float | None
    kv_gib: float | None
    why: str
    budget_gib: float
    overhead_chunk: int | None = None
    note: str = ""
    #: The KV pool the launch PINS (`PIN`), GiB — then the budget is the whole card; None = sized from the fraction.
    pool_gib: float | None = None
    #: The KV tier in the host's RAM (`RAM_TIER`), GiB — on the fit line, never in the card's sum; None = none.
    ram_gib: int | None = None


def _chunk_terms(model: ClusterModel, over, chunk: int | None) -> tuple[str, str]:
    """(why, note) for a launch's prefill chunk against the one its overhead was measured at. The overhead holds vLLM's
    PEAK ACTIVATION, which grows with the chunk — 2.18 GiB of the 27B's 3.559 at vLLM's default on the 5090 — so it is
    a figure AT one chunk. vLLM's own default (None) is that one; a chunk up to it is charged the measured figure —
    conservative, a smaller chunk only lowers the activation, and no formula of ours credits it back — and said so; a
    larger one, or any chunk where the catalog names none, is not measured: refused, never guessed."""
    if chunk is None or over is None:
        return "", ""
    if over.chunk_tokens is None:
        return (f"the catalog states no prefill chunk {model.spec.id}'s memory.single_card_overhead was measured at, "
                f"to judge a {chunk:,}-token chunk against", "")
    if chunk > over.chunk_tokens:
        return (f"the catalog measured {model.spec.id}'s engine overhead on one card at a {over.chunk_tokens:,}-token "
                f"prefill chunk; a {chunk:,}-token chunk holds more activation, never measured", "")
    if chunk < over.chunk_tokens:
        return "", (f"engine overhead as measured at a {over.chunk_tokens:,}-token chunk: the {chunk:,}-token chunk's "
                    f"smaller activation is not credited")
    return "", ""


def launch_fit(model: ClusterModel, card: HardwareProfile, util: float, max_model_len: int,
               max_num_batched_tokens: int | None = None, kv_cache_memory: int | None = None,
               kv_offload_ram_gib: int | None = None) -> Fit:
    """The numbers `_fit` judges: the checkpoint's measured on-disk size (`size_gib`), all of which one card loads;
    what the engine holds beside weights and KV on one card (`memory.single_card_overhead`, from its own boot line, at
    the prefill chunk it names — `_chunk_terms` for `max_num_batched_tokens`, None being vLLM's own default); one
    request's KV pool by the engine's block rule ON ONE CARD (`memory.single_card_kv_blocks`, measured there — never
    the pair's per-rank rule scaled); and `util` of the card's memory as its family reads it.

    A PINNED pool (`kv_cache_memory`, bytes) is what vLLM allocates whatever the fraction, so it is priced on the WHOLE
    card: the catalog's single-card overhead was taken so that the fit at the whole card reproduces vLLM's own "to
    fully utilize gpu memory" figure (its source in library/measurements.json) — the card's free memory at start, as the engine
    measured it. The RAM tier (`kv_offload_ram_gib`) is carried for the fit line and is no part of the card's sum."""
    memory, capacity = model.spec.memory, card.gpu_memory()
    blocks = memory.single_card_kv_blocks if memory is not None else None
    over = memory.single_card_overhead if memory is not None else None
    missing = [k for k, v in (("single_card_kv_blocks", blocks), ("single_card_overhead", over)) if v is None]
    chunk_why, note = _chunk_terms(model, over, max_num_batched_tokens)
    return Fit(weights_gib=model.spec.size_gib, overhead_gib=over.gib if over is not None else None,
               kv_gib=blocks.min_pool_bytes(max_model_len) / GIB if blocks is not None else None,
               why=(f"the catalog states no {' or '.join(f'memory.{k}' for k in missing)} for {model.spec.id}"
                    if missing else chunk_why),
               budget_gib=(1.0 if kv_cache_memory is not None else util) * capacity.value if capacity.known else None,
               overhead_chunk=over.chunk_tokens if over is not None else None, note=note,
               pool_gib=kv_cache_memory / GIB if kv_cache_memory is not None else None, ram_gib=kv_offload_ram_gib)


def pin_ceiling(model: ClusterModel, card: HardwareProfile) -> int | None:
    """The largest KV pool (bytes) the fit takes PINNED for `model` on `card`: the whole card less the weights and the
    engine's one-card overhead — `_fit`'s own sum solved for the pool — or None where the catalog or the card states
    one of them not. At or under the measured "fully utilize" figure for the launch the overhead was taken at; more
    seats or a larger chunk than that hold more activation, and vLLM's own boot line says how much less is left."""
    memory, capacity = model.spec.memory, card.gpu_memory()
    over = memory.single_card_overhead if memory is not None else None
    if over is None or model.spec.size_gib is None or not capacity.known:
        return None
    return max(0, int((capacity.value - model.spec.size_gib - over.gib) * GIB))


#: Where vLLM refuses a fraction the card's free memory cannot meet — its start check, read at the image the node runs.
START_CHECK = "v1/worker/utils.py:761 @2eb491e"


def _start_check(w: str, card: HardwareProfile, util: float) -> None:
    """vLLM's START CHECK on the fraction: `request_memory` (v1/worker/utils.py:716-770 @2eb491e, the comparison at :761)
    runs at gpu_worker.py:521 for EVERY launch — a pinned pool too — before anything loads, and raises "Free memory on
    device … on startup is less than desired GPU memory utilization" unless util × the card's VISIBLE memory is within
    its FREE memory at start. Both are the card type's measured facts (`visible_gib`, `free_at_start_gib`: the free
    figure an idle card's with vLLM's own CUDA context already in it), as vLLM printed them, to 0.01 GiB. A type that
    states either not cannot be checked: refused naming the fact and its reason — never the spec's memory_gb in its
    place. The 5090 node, 2026-10-11 23:21Z: 0.99 priced fine on 32 GiB, and the node restart-looped on this check."""
    visible, free = card.visible_gib, card.free_at_start_gib
    missing = [(name, fact) for name, fact in (("visible_gib", visible), ("free_at_start_gib", free))
               if not fact.known]
    if missing:
        raise ValueError(f"{w}: a {card.key} states no {' or '.join(n for n, _ in missing)} ("
                         + "; ".join(f"{n}: {f.source}" for n, f in missing)
                         + f"), so vLLM's start check on gpu_memory_utilization {util:.2f} — its share of the card's "
                           f"visible memory within the memory free at start ({START_CHECK}) — cannot be checked")
    need = util * visible.value
    if need > free.value:
        raise ValueError(f"{w}.gpu_memory_utilization: GPU memory {util:.2f} × {visible.value:g} GiB = {need:.2f} GiB > "
                         f"{free.value:g} GiB free on an idle {card.key} at start: vLLM refuses before loading "
                         f"({START_CHECK})")


def _mfu_patch(w: str, model: ClusterModel, card: HardwareProfile) -> None:
    """A checkpoint whose quant method the MFU byte-size patch serves (`MFU_PATCHED_QUANTS`) runs WITH it, so its card's
    type must say the patch loads there (`mfu_patch_loads`) — false or not stated, the launch is refused naming the
    fact and its source, never rendered with the patch on (on ROCm it recursed until OOM) nor without it (the FFN would
    silently fall out of the FLOP/s and GB/s)."""
    quant = mfu_quant(model.spec)
    loads = card.mfu_patch_loads
    if quant in MFU_PATCHED_QUANTS and loads.value is not True:
        raise ValueError(f"{w}: {model.ref}: its quant method {quant} needs the MFU byte-size patch, and a {card.key} "
                         f"{'cannot load it' if loads.value is False else 'states no'} (mfu_patch_loads: {loads.source})")


def _fit(w: str, model: ClusterModel, card: HardwareProfile, util: float, max_model_len: int,
         max_num_batched_tokens: int | None, kv_cache_memory: int | None = None, *, box: Box) -> None:
    """THE FIT CHECK, one for a launch block, each of its choices and every intent: first vLLM's own start check on the
    fraction (`_start_check`: what it refuses before loading anything), then the model's weights, the engine's
    own overhead on one card (at the launch's prefill chunk: `_chunk_terms`) and ONE request's KV pool within `util` of
    the serving card's memory (`launch_fit`) — or, with the pool PINNED (`kv_cache_memory`), the pinned pool within the
    whole card, and no smaller than one request's, without which vLLM does not start ("To serve at least one request
    with the model's max seq len", v1/core/kv_cache_utils.py:1031 @2eb491e). ValueError with the numbers — and where a
    number is not stated (no size, no card memory, no single-card block rule or overhead, no overhead at the chunk
    asked, no measured start memory), refused, never guessed. Last, THE BOX: where the card's pool is the box's own
    RAM (its family's `pool_problem`), the pool the launch takes — `util` of the card's memory, or a pin's weights +
    overhead + pool — within the box's own pool (`Box.pool_gib`); vLLM's start check does not guard that there.
    Before all of it, the MFU byte-size patch the checkpoint needs, where the card's type says it loads (`_mfu_patch`)."""
    _mfu_patch(w, model, card)
    _start_check(w, card, util)
    memory = card.gpu_memory()
    if model.spec.size_gib is None:
        raise ValueError(f"{w}: {model.ref}: the catalog states no checkpoint size (size_gib), so its fit on a "
                         f"{card.key} cannot be checked")
    if not memory.known:
        raise ValueError(f"{w}: {model.ref}: a {card.key} states no memory to fit it in ({memory.source})")
    fit = launch_fit(model, card, util, max_model_len, max_num_batched_tokens, kv_cache_memory)
    problem = card.memory.pool_problem(box, _pool(fit))
    if problem:
        raise ValueError(f"{w}: {model.ref}: {problem}")
    head = f"{w}: {model.ref}: {fit.weights_gib:g} GiB of weights"
    tail = (f"{util:.2f} × {memory.value:g} GiB on {card.key} ({memory.source})" if fit.pool_gib is None else
            f"the whole {memory.value:g} GiB of {card.key}, a pinned pool being sized by no fraction ({memory.source})")
    if fit.weights_gib > fit.budget_gib:
        raise ValueError(f"{head} > {tail}")
    if fit.why:
        raise ValueError(f"{w}: {model.ref}: {fit.why}, so its launch on a {card.key} cannot be checked")
    if fit.pool_gib is not None:
        blocks = model.spec.memory.single_card_kv_blocks
        least = blocks.min_pool_bytes(max_model_len)
        if kv_cache_memory < least:
            raise ValueError(f"{w}.{PIN} {kv_cache_memory:,} B ({fit.pool_gib:.2f} GiB) < {least / GIB:.2f} GiB: one "
                             f"{max_model_len:,}-token request of {model.ref} needs {blocks.per_request(max_model_len)} "
                             f"blocks × {blocks.block_bytes:,} B, and vLLM does not start without them "
                             f"(v1/core/kv_cache_utils.py:1031 @2eb491e)")
        if fit.weights_gib + fit.overhead_gib + fit.pool_gib > fit.budget_gib:
            raise ValueError(f"{head} + {fit.overhead_gib:.1f} GiB of engine overhead + {fit.pool_gib:.2f} GiB of "
                             f"pinned KV pool > {tail}")
        return
    if fit.weights_gib + fit.overhead_gib + fit.kv_gib > fit.budget_gib:
        raise ValueError(f"{head} + {fit.overhead_gib:.1f} GiB of engine overhead + {fit.kv_gib:.1f} GiB of KV for "
                         f"one {max_model_len:,}-token request > {tail}")


def _pool(fit: Fit) -> float:
    """The GPU pool a vLLM launch takes: `util` of the card (its budget), or a pin's weights + overhead + pool."""
    return fit.budget_gib if fit.pool_gib is None else fit.weights_gib + (fit.overhead_gib or 0.0) + fit.pool_gib


@dataclass(frozen=True)
class Setting:
    """ONE LAUNCH SETTING as the panel offers it: its launch key (`MOVABLE`), its word, the node variable it reaches
    (`env_lines`, which its engine's compose override maps), the values the ENGINE states (empty: the panel's own editor
    bounds it by the fleet's limits and fit), and what null means (None: it is never null)."""

    key: str
    name: str
    env: str
    options: tuple = ()
    unset: str | None = None

    def view(self) -> dict:
        return {"key": self.key, "name": self.name, "env": self.env, "options": list(self.options), "unset": self.unset}


#: Every launch setting, once. An engine names which of them it reads (`NodeEngine.settings`).
SETTINGS = {s.key: s for s in (
    Setting("model", "model", "EDGE_NODE_MODEL"),
    Setting("max_num_seqs", "seats", "EDGE_NODE_MAX_NUM_SEQS"),
    Setting("max_model_len", "context", "EDGE_NODE_MAX_MODEL_LEN"),
    Setting("gpu_memory_utilization", "GPU memory", "EDGE_NODE_GPU_MEM_UTIL"),
    Setting(CHUNK, "prefill budget", "EDGE_NODE_MAX_NUM_BATCHED_TOKENS", unset="vLLM default"),
    Setting(PIN, "KV pool", "EDGE_NODE_KV_CACHE_MEMORY", unset="from GPU memory"),
    Setting(RAM_TIER, "KV offload", "EDGE_NODE_KV_OFFLOAD_RAM_GIB", unset="off"),
    Setting(KV_DTYPE, "KV type", "EDGE_NODE_KV_CACHE_DTYPE", unset="engine auto"),
)}

#: THE PANEL TILES a task's server publishes, by the panel's group names (static/gateway.js `TILE_GROUPS`).
#: A DECISION server generates no text, keeps no KV worth showing and streams nothing: its card is the queue, the prompt
#: tokens it reads a second and the requests it answers a minute (`decision` tiles, static/gateway.js).
TASK_TILES = {"chat": ("generated", "prefill", "prompt", "queue", "kv", "bandwidth", "compute", "saturation", "swarm"),
              "transcription": ("speech",),
              "decision": ("queue", "prompt", "requests")}


class NodeEngine:
    """THE SERVER A ONE-HOST NODE RUNS — one class per family (AGENTS.md: one base, one class per behaviour), and the ONE
    place it is declared: its name is the catalog's `node_engine` and the compose override that runs it
    (deploy/standalone/node-engine.<name>.yml, which up.sh picks by EDGE_NODE_ENGINE); the scrape vocabulary it writes
    (`vocabulary`, probe.py's adapter); per task, the settings it reads (`settings`) and the node lines they reach
    (`env_lines`), the tiles it publishes (`tiles`); its memory model (`fit`, `pool_gib`, `memory`); whether it
    runs a whole uploaded file its own way (`whole_file`: "engine" = its scheduler batches it, "lane" = a one-file lane). A launch naming a key its engine does not read is REFUSED,
    never accepted and dropped (catalog.ENGINE_REFUSES' lesson). /lb/status carries `view` (`engine_block`)."""

    name: str = ""
    label: str = ""
    vocabulary: str = ""
    memory: str = ""
    whole_file: str = ""
    #: Does its server load the MFU byte-size patch (deploy/standalone/vllm-mfu: a vLLM sitecustomize) — node-env turns
    #: it on only for an engine that does, and only for a checkpoint whose quant method needs it.
    mfu_patch: bool = False
    #: Does its server take a reasoning and a tool-call parser (vLLM's and SGLang's flags) — False where the server
    #: parses its own (TensorFold) or serves no turns (a transcription server).
    parsers: bool = False
    #: The launch keys it cannot start without beyond seats and context (`requires`): vLLM's memory fraction, TensorFold's
    #: pinned pool.
    _requires: tuple[str, ...] = ()

    def settings(self, task: str) -> tuple[Setting, ...]:
        raise NotImplementedError

    def reads(self, task: str) -> frozenset[str]:
        """EVERY LAUNCH KEY ITS SERVER READS for `task` — its settings but the model, and the parsers where it takes
        them: what a one-box recipe target states (recipes.NODE_KNOBS), null for every other key."""
        return frozenset({s.key for s in self.settings(task)} - {"model"}
                         | (set(OPTIONAL_FIXED) if self.parsers and task == "chat" else set()))

    def requires(self, task: str) -> frozenset[str]:
        """The keys it reads and cannot start without: seats, context, its own (`_requires`) and, for a chat server
        that takes parsers, the tool-call parser (`TASK_KEYS`: tools with tool_choice auto are refused without it)."""
        return frozenset(("max_model_len", "max_num_seqs", *self._requires,
                          *(TASK_KEYS[task] if self.parsers else ()))) & self.reads(task)

    def tiles(self, task: str) -> tuple[str, ...]:
        return TASK_TILES[task]

    def view(self, task: str) -> dict:
        return {"name": self.name, "label": self.label, "task": task, "vocabulary": self.vocabulary,
                "memory": self.memory, "whole_file": self.whole_file,
                "settings": [s.view() for s in self.settings(task)], "tiles": list(self.tiles(task))}

    def env_lines(self, launch: NodeLaunch) -> list[str]:
        """The node-env lines of what it reads — its settings but the model (`NodeLaunch.model_lines`)."""
        raise NotImplementedError

    def fit(self, w: str, model: ClusterModel, card: HardwareProfile, launch: NodeLaunch, *, box: Box) -> None:
        takes = {s.key for s in self.settings(model.spec.task)}
        refused = [k for k in OPTIONAL if getattr(launch, k) is not None and k not in takes]
        if refused:
            raise ValueError(f"{w}: {model.ref} runs on {self.name}, which takes no {', '.join(refused)}")
        self._fit(w, model, card, launch, box=box)

    def _fit(self, w: str, model: ClusterModel, card: HardwareProfile, launch: NodeLaunch, *, box: Box) -> None:
        raise NotImplementedError

    def pool_gib(self, model: ClusterModel, card: HardwareProfile, launch: NodeLaunch) -> float:
        """The GiB of its card's pool a launch takes — what its fit bounds by the box, and what clusters sharing one
        box sum (`pool_need`). ValueError where it is not stated."""
        raise NotImplementedError

    def fit_view(self, model: ClusterModel, cluster: "Server", overrides: Mapping[str, Any]) -> dict | None:
        """The panel's fit line for `model` launched by `cluster`'s boot launch moved by `overrides`, in this engine's
        memory model (topology.local_fit) — None where a figure it needs is not a number."""
        raise NotImplementedError

    #: ITS REFUSAL CLASS (node_applier.crash_guard): a pattern a line its engine prints when it gives up matches — an
    #: exception line (`…Error: …` / `…Exception: …`, under its module: torch.OutOfMemoryError) for every engine; a
    #: family whose fatal lines say otherwise extends it. A repeated line outside it never stops a node.
    refusal = r"\b(?:[a-z_]\w*\.)*[A-Z]\w*(?:Error|Exception): "

    def start_need_gib(self, model, card, launch):
        """What its START needs available on the box beyond what the fleet's bound holds — `(GiB, said)` for an engine
        whose start keeps memory free beside what it loads (TensorFold's startup reserve), None for one that keeps
        none: its start is not gated on the box's live memory (`start_memory_problem`)."""
        return None


def _one_batch(w: str, model: ClusterModel, launch: NodeLaunch, chunk_key: str = CHUNK) -> None:
    """A DECISION MODEL READS ITS WHOLE PROMPT IN ONE BATCH (bidirectional attention: every token attends to every
    other, so a prompt cut into chunks is a different read): the prefill chunk must be at least the window — vLLM's
    `--max-num-batched-tokens` is what a pass may take, and a window past it is a prompt the engine cannot read whole.
    ValueError naming both figures — never a chunk left to the engine's default, which is smaller than the window."""
    chunk = launch.max_num_batched_tokens
    if chunk is None:
        raise ValueError(f"{w}: {model.ref} is a decision model and reads its whole prompt in one batch: name the "
                         f"prefill budget ({chunk_key}) — at least the window, {launch.max_model_len:,} tokens — never "
                         f"vLLM's default, which is smaller")
    if chunk < launch.max_model_len:
        raise ValueError(f"{w}.{chunk_key} {chunk:,} < the window {launch.max_model_len:,}: {model.ref} is a decision "
                         f"model and reads its whole prompt in one batch (bidirectional attention), so a prompt past "
                         f"{chunk:,} tokens could not be read — raise the prefill budget to the window or lower the window")


class VllmEngine(NodeEngine):
    """vLLM: sizes its pool as a fraction of the card and its KV in blocks — the fit is `_fit`, its start check first.
    For a transcription model (Whisper, encoder-decoder) it keeps the knobs a speech launch was run with and drops the
    KV tier in host RAM and the KV type: neither was ever started under a Whisper checkpoint here — unmeasured, not
    offered. It batches whole files itself (its scheduler), so it declares no whole-file mode of its own."""

    name = "vllm"
    label = "vLLM"
    vocabulary = "vllm"
    memory = "gpu_memory_utilization × the card (or a pinned KV pool)"
    whole_file = "engine"
    mfu_patch = True
    parsers = True
    _requires = ("gpu_memory_utilization",)
    _CHAT = ("model", "max_num_seqs", "max_model_len", "gpu_memory_utilization", CHUNK, PIN, RAM_TIER, KV_DTYPE)
    _SPEECH = ("model", "max_num_seqs", "max_model_len", "gpu_memory_utilization", CHUNK, PIN)
    #: A DECISION model: its seats, its window, the memory fraction, the prefill chunk and a pinned pool — the
    #: same knobs a speech launch keeps. No parsers (it generates no text), no KV type and no RAM tier: neither was ever
    #: started under a decision checkpoint here, so none is offered.
    _DECISION = ("model", "max_num_seqs", "max_model_len", "gpu_memory_utilization", CHUNK)

    def settings(self, task):
        return tuple(SETTINGS[k] for k in {"transcription": self._SPEECH, "decision": self._DECISION}.get(task, self._CHAT))

    def requires(self, task):
        """Its base, and for a decision model the prefill chunk too: the whole read must fit in one batch (`_one_batch`),
        so a launch leaving the chunk to vLLM's default — smaller than the window — is never started."""
        return super().requires(task) | ({CHUNK} if task == DECISION else frozenset())

    def env_lines(self, launch):
        chunk = launch.max_num_batched_tokens
        return [f"EDGE_NODE_SERVED_NAME={launch.served_name}", f"EDGE_NODE_MAX_MODEL_LEN={launch.max_model_len}",
                f"EDGE_NODE_MAX_NUM_SEQS={launch.max_num_seqs}",
                # OPTIONAL_NODE_ENV: empty = vLLM's own (the node's entrypoint then passes no flag) — its default chunk,
                # the pool sized from the fraction, no RAM tier.
                f"EDGE_NODE_MAX_NUM_BATCHED_TOKENS={'' if chunk is None else chunk}",
                f"EDGE_NODE_KV_CACHE_MEMORY={'' if launch.kv_cache_memory is None else launch.kv_cache_memory}",
                f"EDGE_NODE_KV_OFFLOAD_RAM_GIB={'' if launch.kv_offload_ram_gib is None else launch.kv_offload_ram_gib}",
                f"EDGE_NODE_KV_CACHE_DTYPE={launch.kv_cache_dtype or ''}",
                f"EDGE_NODE_GPU_MEM_UTIL={launch.gpu_memory_utilization:g}",
                f"EDGE_NODE_REASONING_PARSER={launch.reasoning_parser or ''}",
                f"EDGE_NODE_TOOL_CALL_PARSER={launch.tool_call_parser or ''}"]

    def _fit(self, w, model, card, launch, *, box):
        if model.spec.task == DECISION:
            # A DECISION MODEL HAS NO KV CACHE ("the model has no KV cache", vLLM 0.35 start log, 2026-12-17): no pool, no
            # blocks, no per-request KV to size. The fraction only drives vLLM's own start check; the fit is the engine's
            # one measured memory, as a MeasuredEngine's.
            _one_batch(w, model, launch)
            _start_check(w, card, launch.gpu_memory_utilization)
            return _measured_fit(w, model, card, launch, box=box)
        _fit(w, model, card, launch.gpu_memory_utilization, launch.max_model_len, launch.max_num_batched_tokens,
             launch.kv_cache_memory, box=box)

    def pool_gib(self, model, card, launch):
        if model.spec.task == DECISION:
            return _measured_gib(model)
        return _pool(launch_fit(model, card, launch.gpu_memory_utilization, launch.max_model_len,
                                launch.max_num_batched_tokens, launch.kv_cache_memory))

    def fit_view(self, model, cluster, overrides):
        if model.spec.task == DECISION:
            return _measured_view(model, cluster)
        launch = cluster.launch
        util = overrides.get("gpu_memory_utilization", launch.gpu_memory_utilization)
        length = overrides.get("max_model_len", launch.max_model_len)
        chunk = overrides.get(CHUNK, launch.max_num_batched_tokens)
        pin = overrides.get(PIN, launch.kv_cache_memory)
        ram = overrides.get(RAM_TIER, launch.kv_offload_ram_gib)
        whole = isinstance(length, int) and not isinstance(length, bool) and length > 0
        number = isinstance(util, (int, float)) and not isinstance(util, bool) and util > 0
        counts = all(v is None or (isinstance(v, int) and not isinstance(v, bool) and v > 0) for v in (chunk, pin, ram))
        if not (whole and number and counts):
            return None
        f = launch_fit(model, cluster.serving_cards[0].type, float(util), length, chunk, pin, ram)
        return {"weights_gib": f.weights_gib, "overhead_gib": f.overhead_gib, "kv_gib": f.kv_gib, "why": f.why,
                "budget_gib": f.budget_gib, "overhead_chunk": f.overhead_chunk, "note": f.note,
                "pool_gib": f.pool_gib, "ram_gib": f.ram_gib}


def _measured_fit(w, model, card, launch, *, box) -> None:
    """THE FIT OF AN ENGINE WHOSE MEMORY IS ONE MEASURED FIGURE (catalog `engine_memory`: the whole engine's GPU memory at
    no more requests than it was measured at) within the card and the box's bound — refused, never scaled, where the
    catalog measured none. `MeasuredEngine`'s, and vLLM's for a model with no KV cache (a decision model)."""
    mem = model.spec.engine_memory
    if mem is None:
        raise ValueError(f"{w}: {model.ref}: the catalog states no engine_memory (the whole engine's GPU memory, "
                         f"measured), so its fit on a {card.key} cannot be checked")
    if launch.max_num_seqs > mem.max_num_seqs:
        raise ValueError(f"{w}.max_num_seqs {launch.max_num_seqs} > the {mem.max_num_seqs} concurrent requests "
                         f"{model.ref}'s {mem.gib:g} GiB was measured at ({mem.source[:60]}…): more is not measured")
    capacity = card.gpu_memory()
    if capacity.known and mem.gib > capacity.value:
        raise ValueError(f"{w}: {model.ref}: {mem.gib:g} GiB measured > {capacity.value:g} GiB on {card.key}")
    problem = card.memory.pool_problem(box, mem.gib)
    if problem:
        raise ValueError(f"{w}: {model.ref}: {problem}")


def _measured_view(model, cluster) -> dict | None:
    """The panel's line for a measured engine memory against the box's pool bound (or the card): what it is, said."""
    mem = model.spec.engine_memory
    if mem is None:
        return None
    box, card = cluster.boxes[0], cluster.serving_cards[0].type
    bound, _ = card.memory.shared_pool(box)
    capacity = card.gpu_memory()
    budget = bound if bound is not None else (capacity.value if capacity.known else None)
    return {"engine_gib": mem.gib, "measured_seats": mem.max_num_seqs, "budget_gib": budget,
            "text": f"{mem.gib:g} GiB measured whole engine @ {mem.max_num_seqs} requests"
                    + (f" {'≤' if mem.gib <= budget else '>'} {budget:g} GiB" if budget is not None else "")}


def _measured_gib(model) -> float:
    if model.spec.engine_memory is None:
        raise ValueError(f"{model.ref}: the catalog states no engine_memory (the whole engine's GPU memory, measured)")
    return model.spec.engine_memory.gib


class MeasuredEngine(NodeEngine):
    """An engine whose fit is the WHOLE ENGINE'S MEASURED MEMORY (catalog `engine_memory`), at no more requests than it
    was measured at, within the card and the box's bound — refused, never scaled, where the catalog measured none."""

    memory = "the catalog's measured engine_memory"

    def _fit(self, w, model, card, launch, *, box):
        _measured_fit(w, model, card, launch, box=box)

    def fit_view(self, model, cluster, overrides):
        return _measured_view(model, cluster)

    def pool_gib(self, model, card, launch):
        return _measured_gib(model)


class FasterWhisperEngine(MeasuredEngine):
    """faster-whisper (CTranslate2; a transcription server, docs/design/engines.md's contract): allocates what its
    model and its in-flight requests need — no fraction, no pool, no context window — so vLLM's figures are not its.
    It reads its seats (MAX_ACTIVE_REQUESTS), the realtime queue behind them and the compute type. Its fit is its
    measured engine memory (`MeasuredEngine`). A whole uploaded file is decoded in GPU batches (the service's tier "batch")."""

    name = "faster-whisper"
    label = "faster-whisper (CTranslate2)"
    vocabulary = "faster-whisper"
    whole_file = "lane"
    #: CTranslate2's compute types this engine is offered at: each measured on a faster-whisper ROCm build on a Radeon
    #: 8060S (2026-10-23, large-v3-turbo, one 137 s reading — process GPU memory off DRM fdinfo): float16 2.62 GiB,
    #: bfloat16 2.56, int8_float16 2.42, int8_bfloat16 2.41, int8 2.42 — none above the float16 figure the catalog's
    #: engine_memory was measured at. float32 (3.98 GiB) is above it, so the fit could not vouch for it: not offered.
    COMPUTE_TYPES = ("float16", "bfloat16", "int8_float16", "int8_bfloat16", "int8")
    QUEUE_STEPS = (2, 4, 8, 16, 32)

    def settings(self, task):
        return (SETTINGS["model"], SETTINGS["max_num_seqs"],
                Setting(QUEUE, "queue", "EDGE_NODE_MAX_QUEUE", self.QUEUE_STEPS, "none — busy answers 503"),
                Setting(COMPUTE, "compute type", "EDGE_NODE_COMPUTE_TYPE", self.COMPUTE_TYPES, "the image's own"))

    def env_lines(self, launch):
        return [f"EDGE_NODE_MAX_NUM_SEQS={launch.max_num_seqs}",
                f"EDGE_NODE_MAX_QUEUE={'' if launch.max_queue is None else launch.max_queue}",
                f"EDGE_NODE_COMPUTE_TYPE={launch.compute_type or ''}"]

    def _fit(self, w, model, card, launch, *, box):
        if launch.compute_type is not None and launch.compute_type not in self.COMPUTE_TYPES:
            raise ValueError(f"{w}.{COMPUTE} {launch.compute_type!r}: {self.name} is offered "
                             f"{', '.join(self.COMPUTE_TYPES)} — each measured within the catalog's engine_memory")
        super()._fit(w, model, card, launch, box=box)


class NemoEngine(FasterWhisperEngine):
    """NVIDIA NeMo ASR (a .nemo checkpoint: Parakeet TDT) behind the same transcription-server contract
    (docs/design/engines.md): its seats, its realtime queue, its one-file lane, its /metrics vocabulary and its measured
    whole-engine memory are the server's, as faster-whisper's. CTranslate2's compute type is not its: not offered."""

    name = "nemo"
    label = "NeMo (Parakeet TDT)"
    COMPUTE_TYPES = ()

    def settings(self, task):
        return tuple(s for s in super().settings(task) if s.key != COMPUTE)

    def env_lines(self, launch):
        return [f"EDGE_NODE_MAX_NUM_SEQS={launch.max_num_seqs}",
                f"EDGE_NODE_MAX_QUEUE={'' if launch.max_queue is None else launch.max_queue}"]


class LlamacppEngine(MeasuredEngine):
    """llama.cpp's server (`llama-server`, a GGUF checkpoint) on one card: the engine of a model no other engine of this
    fleet runs there (SGLang refuses ROCm; a Radeon 8060S). Here it answers `POST /v1/systemone` for a decision model
    (a non-causal one: the whole prompt is one batch, so the window is per SLOT and the batch is the window). It reads its
    seats (`--parallel`) and its window per seat — the server's context is the window times the seats
    (deploy/standalone/node-engine.llamacpp.yml) — and nothing of vLLM's: no memory fraction, chunk, pool, RAM tier, KV
    type or parser. It allocates what its model, its context and its batch need, so its fit is the catalog's measured
    engine memory (`MeasuredEngine`). It reads no integer X-Priority (catalog.ENGINE_DROPS_PRIORITY) and counts no finished
    request (engine_metrics.LLAMACPP_UNAVAILABLE)."""

    name = "llamacpp"
    label = "llama.cpp"
    vocabulary = "llamacpp"
    whole_file = "engine"

    def settings(self, task):
        return tuple(SETTINGS[k] for k in ("model", "max_num_seqs", "max_model_len"))

    def env_lines(self, launch):
        return [f"EDGE_NODE_SERVED_NAME={launch.served_name}", f"EDGE_NODE_MAX_MODEL_LEN={launch.max_model_len}",
                f"EDGE_NODE_MAX_NUM_SEQS={launch.max_num_seqs}"]


class SglangEngine(MeasuredEngine):
    """SGLang (`python -m sglang.launch_server`; the pair's engine since 2026-10-02, tp-rank's): takes a STATIC FRACTION
    of the card at start — weights, the KV pool and the GDN state slots — by ITS OWN rule for the card (the launch's
    gpu_memory_utilization is vLLM's, not read), so its fit is its measured engine memory (`MeasuredEngine`). It reads
    its seats (--max-running-requests), its context (--context-length) and the KV type (--kv-cache-dtype, one its
    image accepts: kv_cache_dtypes.json); vLLM's prefill chunk, pinned pool and RAM tier are not its — refused where
    named. The pair's DFlash2 drafter is the pair's launch (tp-rank); a node runs none."""

    name = "sglang"
    label = "SGLang"
    vocabulary = "sglang"
    whole_file = "engine"
    parsers = True

    def settings(self, task):
        return tuple(SETTINGS[k] for k in ("model", "max_num_seqs", "max_model_len", KV_DTYPE))

    def env_lines(self, launch):
        return [f"EDGE_NODE_SERVED_NAME={launch.served_name}", f"EDGE_NODE_MAX_MODEL_LEN={launch.max_model_len}",
                f"EDGE_NODE_MAX_NUM_SEQS={launch.max_num_seqs}",
                f"EDGE_NODE_KV_CACHE_DTYPE={launch.kv_cache_dtype or ''}",
                f"EDGE_NODE_REASONING_PARSER={launch.reasoning_parser or ''}",
                f"EDGE_NODE_TOOL_CALL_PARSER={launch.tool_call_parser or ''}"]


class TensorfoldEngine(MeasuredEngine):
    """TensorFold on one card (`tensorfold serve`; the MiaAI-Lab 27B recipe's image): PINS a KV pool
    at start and holds it (TENSORFOLD_KV_POOL_GIB, the recipe's patch 0005), so a launch names the pool
    (kv_cache_memory, whole GiB) — its `auto` is whatever happened to be free. Its fit is that pool plus the catalog's
    `engine_memory`: here what the engine holds BESIDE the pool. Its prompt chunk, drafter depth and parsers are its
    own; its KV is FP8 (the image's). An integer X-Priority is refused for it (catalog.ENGINE_DROPS_PRIORITY)."""

    name = "tensorfold"
    label = "TensorFold"
    vocabulary = "tensorfold"
    #: TensorFold prints a fatal refusal as `tensorfold: <why>` and exits 1 ("tensorfold: CUDA startup memory budget
    #: cannot fit …", "tensorfold: /models/x is neither a directory …"; both CLIs) — plus the exception lines.
    refusal = r"^tensorfold: |" + NodeEngine.refusal
    memory = "the pinned KV pool + the catalog's engine_memory"
    whole_file = "engine"
    _requires = (PIN,)

    def settings(self, task):
        return tuple(SETTINGS[k] for k in ("model", "max_num_seqs", "max_model_len", PIN))

    def env_lines(self, launch):
        return [f"EDGE_NODE_SERVED_NAME={launch.served_name}", f"EDGE_NODE_MAX_MODEL_LEN={launch.max_model_len}",
                f"EDGE_NODE_MAX_NUM_SEQS={launch.max_num_seqs}",
                f"EDGE_NODE_KV_POOL_GIB={launch.kv_cache_memory // GIB}",
                f"EDGE_NODE_DRAFT={launch.draft}", f"EDGE_NODE_VISION={'1' if launch.vision else ''}"]

    def _fit(self, w, model, card, launch, *, box):
        if launch.kv_cache_memory is None:
            raise ValueError(f"{w}: {model.ref} runs on tensorfold, which pins its KV pool: name it (kv_cache_memory, "
                             f"bytes) — never sized from what is free at the start")
        if launch.kv_cache_memory % GIB:
            raise ValueError(f"{w}.kv_cache_memory {launch.kv_cache_memory}: tensorfold pins a pool of whole GiB")
        super()._fit(w, model, card, launch, box=box)
        need = self.pool_gib(model, card, launch)
        capacity = card.gpu_memory()
        if capacity.known and need > capacity.value:
            raise ValueError(f"{w}: {model.ref}: {need:g} GiB (pool + engine) > {capacity.value:g} GiB on {card.key}")
        problem = card.memory.pool_problem(box, need)
        if problem:
            raise ValueError(f"{w}: {model.ref}: {problem}")
        # THE STARTUP RESERVE (2026-12-04): TensorFold's start keeps it FREE beside the pool and the engine,
        # and refuses itself ("CUDA startup memory budget cannot fit … 0 tokens") when it is not — under docker's
        # restart policy, a crash loop. So all three are held against the box's bound, and a refusal says each.
        from vllm_lb.images import startup_reserve_gib
        reserve, why = startup_reserve_gib(self.name, model.spec.architectures, card)
        bound = getattr(box, "pool_gib", None)
        total = need + reserve
        if bound is not None and total > bound + 1e-9:
            pool, engine = launch.kv_cache_memory / GIB, need - launch.kv_cache_memory / GIB
            raise ValueError(f"{w}: {model.ref}: {pool:g} GiB pool + {engine:g} GiB engine + {reserve:g} GiB startup "
                             f"reserve = {total:g} GiB > box {box.name}'s {bound:g} GiB ({box.pool_said}) — TensorFold's "
                             f"start keeps the reserve free beside what it loads ({why}; images/tensorfold.yml "
                             f"startup_reserve) and refuses itself without it: lower kv_cache_memory to at most "
                             f"{max(0.0, bound - engine - reserve):g} GiB")

    def pool_gib(self, model, card, launch):
        return super().pool_gib(model, card, launch) + launch.kv_cache_memory / GIB

    def start_need_gib(self, model, card, launch):
        """What its start needs AVAILABLE on the box: the pool, what the engine holds beside it, and the startup reserve
        it keeps free (`start_memory_problem`) — `(GiB, "<p> GiB pool + <e> GiB engine + <r> GiB startup reserve")`."""
        from vllm_lb.images import startup_reserve_gib
        pool = launch.kv_cache_memory / GIB
        engine = self.pool_gib(model, card, launch) - pool
        reserve, _ = startup_reserve_gib(self.name, model.spec.architectures, card)
        total = round(pool + engine + reserve, 2)
        return total, f"{pool:g} GiB pool + {engine:g} GiB engine + {reserve:g} GiB startup reserve"

    def fit_view(self, model, cluster, overrides):
        view, pin = super().fit_view(model, cluster, overrides), overrides.get(PIN, cluster.launch.kv_cache_memory)
        if view is None or not isinstance(pin, int) or isinstance(pin, bool) or pin <= 0:
            return None
        from vllm_lb.images import startup_reserve_gib
        try:
            reserve, _ = startup_reserve_gib(self.name, model.spec.architectures, cluster.serving_cards[0].type)
        except ValueError:
            return None                     # no fit line where the reserve is unknown: the fit itself refuses, saying why
        need, budget = view["engine_gib"] + pin / GIB + reserve, view["budget_gib"]
        return {**view, "engine_gib": need,
                "text": f"{need:.1f} GiB = {pin / GIB:g} pool + {view['engine_gib']:g} engine + {reserve:g} startup "
                        f"reserve" + (f" {'≤' if need <= budget else '>'} {budget:g} GiB" if budget is not None else "")}


#: engine name (catalog.NODE_ENGINES) → its class.
ENGINES: Mapping[str, NodeEngine] = MappingProxyType({e.name: e for e in (VllmEngine(), FasterWhisperEngine(),
                                                                         NemoEngine(), SglangEngine(),
                                                                         TensorfoldEngine(), LlamacppEngine())})


def _run_by(launch: NodeLaunch, engine: NodeEngine, task: str) -> NodeLaunch:
    """`launch` (a block's boot default) as a choice on `engine` starts from it. On the boot launch's own engine, the
    block as written — a key that engine does not read is refused by its fit. On ANOTHER engine, the block's optional
    settings it does not read are the boot engine's (a vLLM boot block's pinned pool is no SGLang setting): unset, as
    the LB's switch leaves a stored wish's behind (proxy `_read_by`). One an intent NAMES is judged as asked."""
    if engine.name == launch.engine:
        return launch
    reads = {s.key for s in engine.settings(task)}
    return replace(launch, **{k: None for k in OPTIONAL if k not in reads})


def _engine(where: str, model: ClusterModel) -> "NodeEngine":
    """The engine a node runs `model` on — its catalog row's `node_engine` — or ValueError: a row a node launches names
    it, never assumed."""
    name = model.spec.node_engine
    if name is None:
        raise ValueError(f"{where}: {model.ref} names no node_engine in the catalog ({', '.join(ENGINES)}): the server "
                         f"its node runs is the checkpoint's, never assumed")
    return ENGINES[name]


def _task(where: str, models) -> str:
    """The one task `models` (a cluster's model and choices) share — or ValueError: one node serves one API family."""
    tasks = sorted({m.spec.task for m in models})
    if len(tasks) != 1:
        raise ValueError(f"{where}: its models answer {' and '.join(tasks)} — "
                         + "; ".join(f"{m.ref} is {m.spec.task}" for m in models)
                         + ": one server serves one task (the router sends it that task's requests alone)")
    return tasks[0]


def _images(w: str, raw: Any, models: tuple[ClusterModel, ...]) -> dict[str, str]:
    """catalog row id → its pinned image, for every model a launch block launches (`models`: its model and choices),
    from the block's `image` (one engine, different images per model — the 27B and Inkling on TensorFold):

      image: <pinned>                          every model runs one engine, from this image
      image: {<engine>: <pinned>, ...}         each engine its models run, every model on it from that image
      image: {<engine>: {<row id>: <pinned>}}  an engine whose models run DIFFERENT images: one per model on it

    Per model it is keyed by the catalog ROW (no @variant): a row's checkpoints load into the same build. Every model
    must resolve to exactly one image — a choice whose model is not named is refused HERE, by name, never handed another
    model's image; a key that names nothing this block launches is refused too (a typo would otherwise sit unread)."""
    engines: dict[str, list[str]] = {}
    for m in models:
        rows = engines.setdefault(_engine(w, m).name, [])
        if m.spec.id not in rows:
            rows.append(m.spec.id)
    if isinstance(raw, str):
        if len(engines) != 1:
            raise ValueError(f"{w}.image names one image, but its models run {', '.join(engines)}: map each engine to "
                             f"its image ({{{', '.join(f'{e}: <image>' for e in engines)}}})")
        image = _text(f"{w}.image", raw, _DIGEST, _PINNED)
        return {row: image for rows in engines.values() for row in rows}
    if not isinstance(raw, dict):
        raise ValueError(f"{w}.image must be {_PINNED}, or a mapping of engine to such an image (or to a mapping of "
                         f"catalog row id to one)")
    missing, extra = [e for e in engines if e not in raw], [str(k) for k in raw if k not in engines]
    if missing or extra:
        raise ValueError(f"{w}.image maps the engines its models run ({', '.join(engines)})"
                         + (f"; missing {', '.join(missing)}" if missing else "")
                         + (f"; {', '.join(extra)} runs none of them" if extra else ""))
    out: dict[str, str] = {}
    for engine, rows in engines.items():
        we, per = f"{w}.image.{engine}", raw[engine]
        if not isinstance(per, dict):
            image = _text(we, per, _DIGEST, _PINNED)
            out.update({row: image for row in rows})
            continue
        variant = [str(k) for k in per if "@" in str(k)]
        if variant:
            raise ValueError(f"{we}: {', '.join(variant)}: an image per model is keyed by the catalog row id, without "
                             f"@<variant> — a row's checkpoints load into the same build")
        stray = [str(k) for k in per if k not in rows]
        if stray:
            raise ValueError(f"{we}: {', '.join(stray)} is no choice of this launch on {engine} "
                             f"(its models there: {', '.join(rows)})")
        for row in rows:
            if row not in per:
                raise ValueError(f"{we} names no image for {row}: each model this launch runs on {engine} names its "
                                 f"own ({', '.join(f'{r}: <image>' for r in rows)}) — never another model's")
            out[row] = _text(f"{we}.{row}", per[row], _DIGEST, _PINNED)
    return out


def _launch(where: str, raw: Any, model: ClusterModel, control: Control, models: tuple[ClusterModel, ...] = ()
            ) -> tuple[NodeLaunch, dict[str, str], str]:
    """(the boot launch, engine → image, the task) of a launch block whose models are `model` and its `models`
    (control local's choices)."""
    w = f"{where}.launch"
    _keys(w, raw, _launch_keys(control), OPTIONAL + OPTIONAL_FIXED)
    every = models or (model,)
    task = _task(f"{where}.launch.choices" if models else where, every)
    images = _images(w, raw["image"], every)
    needs = TASK_KEYS[task]
    for key in ("tool_call_parser",):
        if key in needs and key not in raw:
            raise ValueError(f"{w} needs {key}: a {task} node — vLLM refuses a turn with tools without it")
        if key not in needs and key in raw:
            raise ValueError(f"{w} takes no {key}: its models are {task}, not chat — the flag serves no request here")
    tokens = {k: _text(f"{w}.{k}", raw[k], _TOKEN, "one token (letters, digits, . _ : / + -)")
              for k in (() if control.selects else ("served_name",))}
    for k in OPTIONAL_FIXED:
        tokens[k] = _text(f"{w}.{k}", raw[k], _TOKEN, "one token (letters, digits, . _ : / + -)") if k in raw else None
    length, seqs, util = _figures(w, raw, model)
    chunk, pin, ram, dtype = _chunk(w, raw, seqs), _pin(w, raw), _ram(w, raw), raw.get(KV_DTYPE)
    own = {"max_queue": _queue(w, raw), "compute_type": _compute(w, raw)}
    engine = _engine(where, model).name
    image = images[model.spec.id]
    if control.selects:
        return SelectedLaunch(image=image, engine=engine, served_name=model.spec.served_name, max_model_len=length,
                              max_num_seqs=seqs, gpu_memory_utilization=util, max_num_batched_tokens=chunk,
                              kv_cache_memory=pin, kv_offload_ram_gib=ram, kv_cache_dtype=dtype, model=model.ref,
                              checkpoint=model.checkpoint, draft=model.spec.node_draft,
                              vision=model.spec.vision is True, **own, **tokens), images, task
    return NodeLaunch(image=image, engine=engine, max_model_len=length, max_num_seqs=seqs, gpu_memory_utilization=util,
                      max_num_batched_tokens=chunk, kv_cache_memory=pin, kv_offload_ram_gib=ram, kv_cache_dtype=dtype,
                      **own, **tokens), images, task


def _choices(where: str, raw: Any, boot: ClusterModel, catalog) -> tuple[ClusterModel, ...]:
    w = f"{where}.launch.choices"
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{w} must list the models the panel may select (<catalog id>[@<variant>]), the boot "
                         f"default among them")
    models = tuple(_model(f"{w}[{i}]", ref, catalog) for i, ref in enumerate(raw))
    refs = [m.ref for m in models]
    twice = sorted({r for r in refs if refs.count(r) > 1})
    if twice:
        raise ValueError(f"{w} names {', '.join(twice)} twice")
    if boot.ref not in refs:
        raise ValueError(f"{w}: the boot default {boot.ref} (the server's `model`) is not among them: "
                         f"{', '.join(refs)}")
    return models


def _idle_clear(where: str, raw: Mapping, engines) -> float | None:
    """`kv_idle_clear_hours` (kv_retention.py), or None — refused where every engine the cluster can run (`engines`, its
    launch block's) has no clear. A pair names none here: its Start chooses, and one that cannot is refused then."""
    if "kv_idle_clear_hours" not in raw:
        return None
    key, hours = f"{where}.kv_idle_clear_hours", raw["kv_idle_clear_hours"]
    # "Unused for N hours" is asked of an engine in whole minutes, a day back at most (kv_scope.IDLE_MIN_MAX).
    if (not isinstance(hours, (int, float)) or isinstance(hours, bool)
            or not 1 <= round(hours * 60) <= IDLE_MIN_MAX or hours > IDLE_MIN_MAX / 60):
        raise ValueError(f"{key} must be a number of hours from one minute to {IDLE_MIN_MAX // 60}, got {hours!r}")
    if engines and all(kv_cache(e).refused for e in engines):
        raise ValueError(f"{key}: " + "; ".join(f"{e}: {kv_cache(e).refused}" for e in engines))
    return float(hours)


def _server_boxes(where: str, raw: Mapping, boxes: Mapping[str, Box], groups: Mapping[str, BoxGroup]
                  ) -> tuple[list[Box], BoxGroup]:
    """A server's `boxes` (head first, each a box of the fleet, once) and the ONE group they lie in."""
    listed = raw["boxes"]
    if not isinstance(listed, list) or not listed or not all(isinstance(b, str) for b in listed):
        raise ValueError(f"{where}.boxes must list its boxes, head first, got {listed!r}")
    for b in listed:
        if b not in boxes:
            raise ValueError(f"{where}.boxes: {b!r} is no box of this fleet")
    twice = sorted({b for b in listed if listed.count(b) > 1})
    if twice:
        raise ValueError(f"{where}.boxes names {', '.join(twice)} twice: one rank a box")
    of = {b: next(g for g in groups.values() if b in g.boxes) for b in listed}
    if len({g.name for g in of.values()}) > 1:
        raise ValueError(f"{where}.boxes span " + ", ".join(f"{b} (box_groups.{g.name})" for b, g in of.items())
                         + ": a server's boxes lie in one group — the boxes connected together")
    return [boxes[b] for b in listed], of[listed[0]]


def _cluster(src: str, name: str, raw: Any, boxes: Mapping[str, Box], catalog,
             groups: Mapping[str, BoxGroup]) -> Server:
    where = f"{src}: servers.{name}"
    control = CONTROLS.get(raw.get("control")) if isinstance(raw, dict) and isinstance(raw.get("control"), str) else None
    if isinstance(raw, dict) and "control" in raw and control is None:
        raise ValueError(f"{where}.control {raw['control']!r} is no control method: {', '.join(CONTROLS)}")
    # A RECIPE SERVER (`_recipe`): its offers and its prefill budget are its recipe target's — one home, so the keys
    # that would state them again are refused beside `recipe`, never read.
    from_recipe = isinstance(raw, dict) and ("recipe" in raw or "target" in raw)
    if from_recipe:
        again = [k for k in (*RECIPE_OWNS, *RECIPE_DERIVES) if k in raw]
        if again:
            raise ValueError(f"{where}: a recipe server offers its recipe's model and runs its target's settings "
                             f"(library/recipes/<model-id>/recipe.yml targets.<target>.settings) from its node build's image "
                             f"on its boxes' address — {', '.join(again)} would say it a second time; remove "
                             f"{'them' if len(again) > 1 else 'it'}")
    offers_key = (("choices", "kv_cache_dtypes") if control is not None and control.offers == "optional"
                  and not from_recipe else ())
    budget_key = (("max_num_batched_tokens",) if control is not None and control.prefill_budget == "required"
                  and not from_recipe else ())
    board_keys = ("label",) + (("recipe", "target") if control is not None and control.recipes else ())
    # A ONE-BOX RECIPE SERVER'S PORT (`port`, inside its box's node_ports) — required of it, of nobody else.
    port_key = (PORT,) if from_recipe and control is not None and control.selects else ()
    # A RECIPE SERVER'S ADDRESS is derived like an ssh server's (its head box's api_address on its group's api_port).
    url_rule = "derived" if from_recipe else control.url if control is not None else "required"
    url_key = ("url",) if url_rule == "required" else ()
    if control is not None and control.url == "derived" and isinstance(raw, dict) and "url" in raw:
        raise ValueError(f"{where}.url: an {control.name} server's API is its head box's api_address "
                         f"(boxes.<head>.api_address) on its group's api_port (box_groups.<group>.api_port) — one "
                         f"home each, so no url here; {MIGRATE}")
    kv_key = ("kv_offload",) if control is not None and control.kv_offload == "optional" else ()
    spoken_key = ("protocols",) if control is not None and control.protocols == "required" and not from_recipe else ()
    if control is not None and control.protocols == "forbidden" and isinstance(raw, dict) and "protocols" in raw:
        raise ValueError(f"{where}: control {control.name} takes no protocols — {control.executor} launches it from "
                         f"the image matrix, whose build states them (vllm_lb/library/images/<engine>.yml); naming "
                         f"them here would be a second definition")
    if spoken_key and isinstance(raw, dict) and "protocols" not in raw:
        raise ValueError(f"{where}: control {control.name} needs protocols: the API families its server answers — "
                         f"its image is this deployment's own, so the fleet is the one place that says it. Add e.g. "
                         f"`protocols: [{', '.join(protocols.OF_TASK['chat'])}]` (of {', '.join(protocols.PROTOCOLS)}), "
                         f"or a mapping of catalog row id to such a list where its models run different images")
    if isinstance(raw, dict):
        _attached(where, raw)        # asked first: a file written before load balancers lacks it on every server
    # The prefill budget is listed OPTIONAL here and judged once the rows it offers are known (`_prefill_budget`): it is
    # required of a server that may run an engine taking one, refused for one whose every row chooses its own.
    _keys(where, raw, (ATTACH, "control", *url_key, "boxes", *spoken_key, *port_key),
          ("model", "launch", "reserve", "kv_idle_clear_hours", "translate", *offers_key, *kv_key, *budget_key,
           *board_keys))
    offers = None
    if "choices" in raw and offers_key:
        # WHAT THIS DEPLOYMENT OFFERS of the shared catalog (operator, 2026-10-26: "remove original censored from our
        # vllm setup"): each row once, as the panel keys it (`<id>` or `<id>@uncensored`).
        if not isinstance(raw["choices"], list) or not raw["choices"]:
            raise ValueError(f"{where}.choices must list the catalog rows its panel offers (<catalog id>[@<variant>]); "
                             f"leave the key out to offer every row")
        offers = tuple(_model(f"{where}.choices[{i}]", ref, catalog()).ref for i, ref in enumerate(raw["choices"]))
        twice = sorted({r for r in offers if offers.count(r) > 1})
        if twice:
            raise ValueError(f"{where}.choices names {', '.join(twice)} twice")
    budget = _prefill_budget(where, raw, offers, catalog) if budget_key else None
    kv_dtypes = None
    if "kv_cache_dtypes" in raw and offers_key:
        # THE KV ELEMENT TYPES THIS DEPLOYMENT RUNS (operator, 2026-10-26: "skip FP16 everywhere, FP8 is default unless
        # can run nvfp4"): each a dtype the library knows, once — and every offered row's OWN dtype among them, or
        # every Start of that row would be refused.
        listed, known = raw["kv_cache_dtypes"], kv_dtype.library().layouts
        if not isinstance(listed, list) or not listed:
            raise ValueError(f"{where}.kv_cache_dtypes must list the KV dtypes this server runs; leave the key out "
                             f"to run every one its images take")
        for d in listed:
            if d not in known:
                raise ValueError(f"{where}.kv_cache_dtypes: no KV dtype {d!r}; the library knows {', '.join(known)}")
        twice = sorted({d for d in listed if listed.count(d) > 1})
        if twice:
            raise ValueError(f"{where}.kv_cache_dtypes names {', '.join(twice)} twice")
        kv_dtypes = tuple(listed)
        from vllm_lb.catalog import CLUSTER_MODE                     # the catalog's mode name; imported where used
        rows = ([r.split("@")[0] for r in offers] if offers is not None
                else [s.id for s in catalog().for_mode(CLUSTER_MODE)])
        for spec_id in dict.fromkeys(rows):
            own = catalog().get(spec_id).profile(CLUSTER_MODE).kv_cache_dtype or "auto"
            if own not in kv_dtypes:
                raise ValueError(f"{where}: {spec_id} runs KV {own}, not one of kv_cache_dtypes "
                                 f"({', '.join(kv_dtypes)}): leave it out of `choices`, or list its dtype")
    control = CONTROLS.get(raw["control"]) if isinstance(raw["control"], str) else None
    if control is None:
        raise ValueError(f"{where}.control {raw['control']!r} is no control method: {', '.join(CONTROLS)}")
    # `reserve: false` — a node that shares its box with the broker's own lane there (allowed by broker_parrot's GPU
    # guard) instead of holding the box: the one word against its control's rule, so only `false`, only where it reserves.
    if "reserve" in raw and (raw["reserve"] is not False or not control.reserves):
        raise ValueError(f"{where}.reserve: only `reserve: false` is said, on a server whose control reserves its "
                         f"boxes (control {control.name} {'does' if control.reserves else 'reserves nothing'}); "
                         f"got {raw['reserve']!r}")
    for key, why in (("model", "what the node serves (<catalog id>[@<variant>])"),
                     ("launch", "how the node is launched (its boot default)")):
        rule = "forbidden" if from_recipe else getattr(control, key)
        if rule == "forbidden" and key in raw:
            raise ValueError(f"{where}: control {control.name} takes no {key} — the operator's Start on the panel "
                             f"names it and {control.executor} launches it; naming it here would be a second "
                             f"definition")
        if rule == "required" and key not in raw:
            raise ValueError(f"{where}: control {control.name} needs a {key}: {why} — the fleet is the one place "
                             f"that says it")
    if from_recipe and not control.recipes:
        raise ValueError(f"{where}: control {control.name} runs no recipe server — "
                         f"{', '.join(n for n, c in CONTROLS.items() if c.recipes)} do")
    model = _model(where, raw["model"], catalog()) if "model" in raw else None
    if "launch" in raw:
        _keys(f"{where}.launch", raw["launch"], _launch_keys(control), OPTIONAL + OPTIONAL_FIXED)
    choices = _choices(where, raw["launch"]["choices"], model, catalog()) if "launch" in raw and control.selects else ()
    launch, images, task = (_launch(where, raw["launch"], model, control, choices) if "launch" in raw
                            else (None, {}, _task(where, (model,)) if model is not None else "chat"))
    server_boxes, group = _server_boxes(where, raw, boxes, groups)
    if control.ranks is not None and len(server_boxes) != control.ranks:
        raise ValueError(f"{where}: control {control.name} ({control.executor}) runs {control.ranks} ranks, "
                         f"not {len(server_boxes)}")
    recipe_id = target_key = None
    spoken = None
    if from_recipe:
        recipe_id, target_key, offers, budget = _recipe(where, raw, server_boxes, group, catalog)
        if control.selects:
            # A ONE-BOX RECIPE SERVER (a local node): its model, its one choice, its boot launch and its protocols are
            # its recipe's and its target's (`recipe_launch`) — what a declared node writes by hand.
            model = _model(f"{where}.recipe", offers[0], catalog(), store=True)
            choices = (model,)
            from vllm_lb import recipes
            launch, images, task, spoken = recipe_launch(where, recipes.library()[recipe_id], target_key, model)
            offers, budget = None, None
    label = _text(f"{where}.label", raw["label"], _LABEL, "a short display name (up to 64 characters)") \
        if "label" in raw else None
    # WHAT ITS GROUP STATES FOR IT: the NIC, link and RoCE ports (where it binds a NIC), the RAM share and the API port
    # (where it says so) — read from the group, the one home, never restated on the server.
    gw = f"{src}: box_groups.{group.name}"
    binds = control.iface == "required"
    if binds and len(group.boxes) < 2:
        raise ValueError(f"{where}: control {control.name} binds a NIC across boxes, but box_groups.{group.name} is "
                         f"one box")
    if control.ram_usable == "required" and group.ram_usable_fraction is None:
        raise ValueError(f"{gw} runs {control.name} server {name!r}, so it states ram_usable_fraction (the share of "
                         f"each box's MemTotal a start may take, e.g. 0.98)")
    if url_rule == "derived" and port_key:
        # A ONE-BOX RECIPE SERVER is published on its own port of its box's range (`_node_port`), at the box's
        # api_address — never its group's api_port, which a pair's head rank holds.
        head = server_boxes[0]
        port = _node_port(where, raw[PORT], head)
        if head.api_address is None:
            raise ValueError(f"{src}: boxes.{head.name} runs one-box recipe server {name!r}, so it states api_address "
                             f"(the address the gateway dials its API at)")
        if head.storage is None:      # a stated storage block always names models (fleet.Storage takes both)
            # its node mounts the checkpoints from here (recipe_node_wiring EDGE_MODELS_DIR): said at load, never found
            # by the node loop on every cycle
            raise ValueError(f"{src}: boxes.{head.name} runs one-box recipe server {name!r}, so it states "
                             f"storage.models (boxes.{head.name}.storage.models: the folder its node mounts the "
                             f"checkpoints from, as {head.name} sees it)")
        needs = _runtime_groups(head)
        if needs and set(head.gpu_groups or ()) != set(needs):
            # its node joins them by number (recipe_node_wiring EDGE_NODE_<G>_GID; node-gpu.<runtime>.yml)
            raise ValueError(f"{src}: boxes.{head.name} runs one-box recipe server {name!r} on a card attached through "
                             f"the host's {' and '.join(needs)} groups, so it states {GPU_GROUPS}: "
                             f"{{{', '.join(f'{g}: <gid>' for g in needs)}}} (boxes.{head.name}.{GPU_GROUPS}; "
                             f"getent group <name> on the box)")
        url = f"http://{head.api_address}:{port}"
    elif url_rule == "derived":
        head = server_boxes[0]
        if group.api_port is None:
            raise ValueError(f"{gw} runs {control.name} server {name!r}, so it states api_port (the port its head "
                             f"rank's API listens on, e.g. 8100)")
        if head.api_address is None:
            raise ValueError(f"{src}: boxes.{head.name} heads {control.name} server {name!r}, so it states api_address "
                             f"(the address the gateway dials its API at)")
        url = f"http://{head.api_address}:{group.api_port}"
    else:
        url = _text(f"{where}.url", raw["url"], _URL, "an http(s) URL")
    offload = _kv_offloads(where, raw, server_boxes, boxes)
    ranks, cards = [], []
    for box in server_boxes:
        rw = f"{where}.boxes {box.name}"
        serving = box.serving_cards
        if not serving:
            raise ValueError(f"{rw}: box {box.name!r} has no card with serves: true for the rank to run on")
        if control.cards_per_rank is not None and len(serving) != control.cards_per_rank:
            raise ValueError(f"{rw}: control {control.name} ({control.executor}) runs a rank on "
                             f"{control.cards_per_rank} card; box {box.name!r} serves on {len(serving)}")
        for card in serving:
            if not control.runs(card.type):
                raise ValueError(f"{rw}: control {control.name} ({control.executor}) does not run a "
                                 f"{card.type.key} — its type lists controls {list(card.type.controls)}")
        if control.ssh == "required" and box.ssh is None:
            raise ValueError(f"{rw}: control {control.name} reaches box {box.name!r} over SSH, but the box names no "
                             f"ssh")
        if from_recipe and box.ssh is None:
            raise ValueError(f"{rw}: a recipe server is provisioned over its boxes' ssh (its checkpoints fetched "
                             f"into box {box.name!r}'s store, its image put in its docker), and the box names no ssh "
                             f"(boxes.{box.name}.ssh)")
        ranks.append(Rank(box=box.name, interconnect=box.interconnect if control.interconnect else None,
                          kv_offload=offload.get(box.name)))
        cards.extend(serving)
    disks = [r.kv_offload.disk for r in ranks if r.kv_offload]
    ranks = [replace(r, kv_offload=r.kv_offload and replace(r.kv_offload, disk_ranks=disks.count(r.kv_offload.disk)))
             for r in ranks]
    if control.contained:
        for r in ranks:
            if boxes[r.box].node_limits is None:
                raise ValueError(f"{where}: control {control.name} runs its node as a container on box {r.box!r}, "
                                 f"which states no {NODE_LIMITS} (memory_gib, cpus, pids, nice): a node on a shared "
                                 f"box runs bounded, never by a default")
    if launch is not None:
        # A RAM tier the block names, on the cards and boxes it would run on: their family's and the boxes' bound.
        _ram_tier(f"{where}.launch", launch.kv_offload_ram_gib, cards, boxes)
        _kv_dtype(f"{where}.launch", launch.kv_cache_dtype, launch.image, cards)
    unlaunchable, refused = "", {}
    if control.selects:
        # Every model the panel may select is fit to the card it serves on at the boot launch's memory fraction (or
        # pin). A refusal is KEPT PER CHOICE (`refused`: a row with no measured engine_memory is refused for
        # itself, never for the node's other choices); the boot default's makes the server `unlaunchable` —
        # declared, not run (cluster_run.py): it blocks only itself.
        for choice in choices:
            engine = _engine(where, choice)
            try:
                engine.fit(f"{where}.launch.choices", choice, cards[0].type, _run_by(launch, engine, task),
                           box=boxes[cards[0].box])
            except ValueError as exc:
                refused[choice.ref] = str(exc)
        unlaunchable = refused.get(model.ref, "")
    stated = (_protocols(where, raw["protocols"], (model, *choices), task) if spoken_key
              else MappingProxyType(spoken) if spoken is not None else None)
    return Server(name=name, control=control.name, url=url, ranks=tuple(ranks), serving_cards=tuple(cards),
                  protocols=stated,
                  translate=(protocols.read_translate(f"{where}.translate", raw["translate"], stated)
                             if "translate" in raw else ()),
                  model=model, launch=launch, choices=choices, boxes=tuple(boxes[r.box] for r in ranks),
                  unlaunchable=unlaunchable, task=task,
                  load_balancer=_attached(where, raw),
                  reserves=control.reserves and raw.get("reserve") is not False,
                  images=MappingProxyType(images), refused=MappingProxyType(refused),
                  ram_usable_fraction=group.ram_usable_fraction if control.ram_usable == "required" else None,
                  iface=group.iface if binds else None, offers=offers, group=group.name,
                  roce=group.roce if binds else None,
                  kv_dtypes=kv_dtypes, max_num_batched_tokens=budget, takes_prefill_budget=budget is not None,
                  # the ENGINES its models run, not the image map's keys: those are catalog rows since an engine may
                  # run a different image per model (`Server.engines` reads them the same way).
                  kv_idle_clear_hours=_idle_clear(where, raw, tuple(dict.fromkeys(
                      m.spec.node_engine for m in (model, *choices) if m is not None and m.spec.id in images))),
                  link=_link(gw, group.link if binds else None, binds, ranks, cards, boxes),
                  recipe=recipe_id, target=target_key, label=label)


#: What a recipe server's recipe target states, and so a key beside `recipe` may not (`_cluster`).
RECIPE_OWNS = ("choices", "kv_cache_dtypes", "max_num_batched_tokens")
#: What a recipe server's recipe, target and boxes derive — the model (and variant), the launch, the API families its
#: build answers and its address — so a key beside `recipe` may not state them either.
RECIPE_DERIVES = ("model", "launch", "protocols", "url")
#: A server's display name: printable, short.
_LABEL = re.compile(r"[^\x00-\x1f\x7f]{1,64}")


def target_fits(target, server_boxes, group: BoxGroup) -> str:
    """WHY recipe target `target` (recipes.Target) is NOT the shape of these boxes ("" when it is): its box count,
    each box's serving cards (how many, which hardware type) and, across boxes, the group's link among the links the
    target runs over. The one shape rule — the loader's (`_recipe`) and placement's (placement.py)."""
    if len(server_boxes) != target.boxes:
        return (f"target {target.key} runs on {target.boxes} box{'es' if target.boxes > 1 else ''}, not "
                f"{len(server_boxes)}")
    for b in server_boxes:
        serving = b.serving_cards
        if len(serving) != target.cards_per_box or any(c.type.key != target.type for c in serving):
            have = ", ".join(c.type.key for c in serving) or "no card"
            return (f"target {target.key} runs on {target.cards_per_box} {target.type} card a box; box {b.name} "
                    f"serves on {have}")
    if target.boxes > 1 and group.link not in (target.link or ()):
        return (f"target {target.key} runs over {', '.join(target.link or ()) or 'no link'}; box_groups."
                f"{group.name} is joined over {group.link or 'nothing'}")
    return ""


def _recipe(where: str, raw: Mapping, server_boxes, group: BoxGroup, catalog
            ) -> tuple[str, str, tuple[str, ...], int | None]:
    """A RECIPE SERVER's `recipe` and `target` (see the module): the recipe in the checked library, the target one of
    its targets that fits these boxes (`target_fits`) and states settings, its model (and variant) one the catalog
    launches here — staged, else refused in the catalog's words — and what follows from them: the offers (that one
    model) and the prefill budget (the target's, where its engine takes one; None where it chooses its own)."""
    from vllm_lb import recipes
    from vllm_lb.catalog import ENGINE_REFUSES
    for k in ("recipe", "target"):
        if k not in raw:
            raise ValueError(f"{where}: a recipe server states both `recipe` (a library/recipes/<model-id>/recipe.yml) and "
                             f"`target` (one of its <boxes>x-<type> targets) — {k} is missing")
    lib = recipes.library()
    rid, tkey = raw["recipe"], raw["target"]
    recipe = lib.get(rid) if isinstance(rid, str) else None
    if recipe is None or not recipe.startable:
        raise ValueError(f"{where}.recipe: no recipe {rid!r} a server can be started from in the library "
                         f"(vllm_lb/library/recipes): it has {', '.join(n for n, r in lib.items() if r.startable)}")
    target = recipe.targets.get(tkey) if isinstance(tkey, str) else None
    if target is None:
        raise ValueError(f"{where}.target: {recipe.file} has no target {tkey!r}; its targets are "
                         f"{', '.join(recipe.targets) or 'none'}")
    problem = target_fits(target, server_boxes, group)
    if problem:
        raise ValueError(f"{where}.target: {problem}")
    if target.settings is None:
        raise ValueError(f"{where}.target: {recipe.file} targets.{tkey} states no settings (nothing tested on it)")
    model = _model(f"{where}.recipe", rid + (f"@{target.variant}" if target.variant else ""), catalog(), store=True)
    if model.spec.in_store:
        # ITS MODEL IS PROVISIONED INTO THE BOXES' STORES (vllm_lb/provision.py) and launched from each box's own: a
        # box naming no store has nowhere to hold it or look for it.
        bare = [b.name for b in server_boxes if b.storage is None]
        if bare:
            raise ValueError(f"{where}: {rid} is not staged by hand (checkpoints.{rid}), so it is provisioned into "
                             f"its boxes' stores — box {bare[0]} names none: set boxes.{bare[0]}.storage")
    key = "max_num_batched_tokens"
    if target.boxes == 1 or key in ENGINE_REFUSES.get(recipe.cluster_engine, {}):
        # A one-box node's prompt chunk is its launch's own (the target's node knob), no server-wide budget.
        return rid, tkey, (model.ref,), None
    if target.settings[key] is None:
        raise ValueError(f"{where}.target: {recipe.file} targets.{tkey}.settings.{key} is null, but "
                         f"{recipe.cluster_engine} takes a prefill budget — state it there")
    return rid, tkey, (model.ref,), target.settings[key]


def recipe_launch(where: str, recipe, tkey: str, model: ClusterModel
                  ) -> tuple[SelectedLaunch, dict[str, str], str, dict[str, tuple[str, ...]]]:
    """A ONE-BOX RECIPE SERVER'S boot launch, its images, its task and its protocols — what a declared local node writes
    by hand, read from the library: the figures and parsers are the target's settings (recipes.NODE_KNOBS, held to
    the node engine's reading by the library check), the served name, checkpoint, drafter and vision the catalog row's,
    the image the node build's tag (recipes.image_tag; a Start runs the id the box holds it under) and the
    protocols that build's (library/images/<engine>.yml builds.<build>.protocols). Each figure passes the same
    validators as a launch block's (`_figures`, `_chunk`, `_pin`, `_ram`); the fit is judged by the caller as for any
    node (`refused` / `unlaunchable`). `recipe`: a checked recipes.Recipe — the gateway's from its recipes root, a
    recipe directory's render (vllm_lb/recipe_dirs.py) from the root it renders: one assembly of a one-box launch."""
    from vllm_lb import recipes
    from vllm_lb.images import build_of
    target = recipe.targets[tkey]
    w = f"{where}.target {tkey}: {recipe.file} targets.{tkey}.settings"
    engine = _engine(where, model)
    if engine.name != recipe.node_engine:
        raise ValueError(f"{w}: the catalog runs {model.ref} on {engine.name}, the recipe's node build is "
                         f"{recipe.node_engine}'s")
    task = model.spec.task
    s = dict(target.settings)
    reads = engine.reads(task)
    asked = {k: s[k] for k in _FIGURES}
    length, seqs, util = _figures(w, asked, model, fraction="gpu_memory_utilization" in reads)
    tag = recipes.image_tag(recipe, target)
    built = build_of(recipe.node_engine, recipe.node_build)
    if not built.protocols.known or not built.protocols.value:
        raise ValueError(f"{w}: {recipe.node_engine} build {recipe.node_build} states no protocols "
                         f"({built.protocols.source}): which API families its server answers is unknown")
    launch = SelectedLaunch(
        image=tag, engine=engine.name, served_name=model.spec.served_name, max_model_len=length, max_num_seqs=seqs,
        gpu_memory_utilization=util, max_num_batched_tokens=_chunk(w, s, seqs), kv_cache_memory=_pin(w, s),
        kv_offload_ram_gib=_ram(w, s), kv_cache_dtype=s[KV_DTYPE], reasoning_parser=s["reasoning_parser"],
        tool_call_parser=s["tool_call_parser"], model=model.ref, checkpoint=model.checkpoint,
        draft=model.spec.node_draft, vision=model.spec.vision is True, max_queue=_queue(w, s),
        compute_type=_compute(w, s))
    if task == DECISION and CHUNK in engine.reads(task):
        # an engine with a prefill budget of its own (vLLM) states it; llama.cpp's is the window itself (its compose)
        _one_batch(w, model, launch)
    return launch, {model.spec.id: tag}, task, {model.spec.id: tuple(built.protocols.value)}


def _prefill_budget(where: str, raw: Mapping, offers: tuple[str, ...] | None, catalog) -> int | None:
    """THE PREFILL BUDGET of a server whose control takes one (ssh: tp-rank's CLUSTER_MAX_NUM_BATCHED_TOKENS) — what its
    ranks launch with when neither the operator's knob nor the model's own says.

    The operator, 2026-10-29: the compose default CLUSTER_MAX_NUM_BATCHED_TOKENS=8192 was an env number standing in for
    the deployment's own. It is the server's, in tp-rank's own range; nothing defaults it.

    Since 2026-12-03 an engine that chooses its own prompt chunk (`catalog.ENGINE_REFUSES` naming
    max_num_batched_tokens — TensorFold) takes no budget, so a server whose offered rows (`choices`) ALL run such an
    engine states NONE: the key is REFUSED there with the engine's own reason — one place says it, the engine — and
    None is returned (tp_rank_env then sends none). A server that may run vLLM or SGLang — any such row among its
    choices, or no `choices` at all (every cluster row of the catalog) — must state it, as before."""
    from vllm_lb.catalog import CLUSTER_MODE, ENGINE_REFUSES, MAX_NUM_BATCHED_TOKENS_CAP   # imported where used
    key = "max_num_batched_tokens"
    rows = [r.split("@")[0] for r in offers] if offers is not None else None
    engines = (tuple(dict.fromkeys(catalog().get(r).profile(CLUSTER_MODE).engine for r in rows))
               if rows is not None else ())
    refusing = [e for e in engines if key in ENGINE_REFUSES.get(e, {})]
    if engines and len(refusing) == len(engines):
        if key in raw:
            raise ValueError(f"{where}.{key}: every row this server offers runs {', '.join(engines)}, which takes no "
                             f"prefill budget — {ENGINE_REFUSES[refusing[0]][key]}. Leave the key out")
        return None
    if key not in raw:
        needs = "its choices include rows of an engine that takes one" if rows is not None else \
            "it offers every cluster row (no `choices`), and vLLM / SGLang rows take one"
        raise ValueError(f"{where}: missing required key {key!r} — the prefill budget its ranks launch with (vLLM "
                         f"--max-num-batched-tokens, SGLang's chunk): {needs}")
    lo, hi = MAX_NUM_BATCHED_TOKENS_CAP
    budget = raw[key]
    if isinstance(budget, bool) or not isinstance(budget, int) or not lo <= budget <= hi:
        raise ValueError(f"{where}.{key} must be a whole number of prompt tokens in {lo}..{hi} "
                         f"(the prefill budget its ranks launch with: vLLM --max-num-batched-tokens, SGLang's "
                         f"chunk), got {budget!r}")
    return budget


def _protocols(where: str, raw: Any, models, task: str) -> Mapping[str, tuple[str, ...]]:
    """catalog row id → the protocols the server answers running it, for every model it serves (`models`: its model
    and choices), from the cluster's `protocols`:

      protocols: [<protocol>, ...]                  whatever it runs, its server answers these
      protocols: {<row id>: [<protocol>, ...]}      its models run DIFFERENT images (`_images`): one list per model

    Each a protocol of the cluster's task (protocols.OF_TASK). Per model every row is named and no other — a row left
    out would be routed on another row's word."""
    w = f"{where}.protocols"
    rows = list(dict.fromkeys(m.spec.id for m in models if m is not None))
    if not isinstance(raw, dict):
        spoken = protocols.read(w, raw, task)
        return MappingProxyType({row: spoken for row in rows})
    missing, stray = [r for r in rows if r not in raw], [str(k) for k in raw if k not in rows]
    if missing or stray:
        raise ValueError(f"{w} maps each model it serves ({', '.join(rows)}) to its protocols"
                         + (f"; missing {', '.join(missing)}" if missing else "")
                         + (f"; {', '.join(stray)} is no model of this server" if stray else ""))
    return MappingProxyType({row: protocols.read(f"{w}.{row}", raw[row], task) for row in rows})


def _kv_offloads(where: str, raw: Mapping, server_boxes, boxes: Mapping[str, Box]) -> dict[str, KvOffload]:
    """`kv_offload: {<box>: {dir, mount, disk, ram_gb?}}` — where each rank's disk tier is written, keyed by one of
    the server's own boxes (a rank is its box's: until 2026-12-03 it sat on `ranks[i]`); a box left out names none."""
    if "kv_offload" not in raw:
        return {}
    w = f"{where}.kv_offload"
    if not isinstance(raw["kv_offload"], dict) or not raw["kv_offload"]:
        raise ValueError(f"{w} must map a box of this server to where its rank's disk tier is written")
    own = [b.name for b in server_boxes]
    out = {}
    for box, d in raw["kv_offload"].items():
        if box not in own:
            raise ValueError(f"{w}.{box}: {box!r} is no box of this server ({', '.join(own)})")
        out[box] = _kv_offload(f"{w}.{box}", d, boxes)
    return out


def _kv_offload(where: str, raw: Any, boxes: Mapping[str, Box]) -> KvOffload:
    """Where a rank's disk tier is written. `mount` is what must be MOUNTED under `dir` (`/` for the box's own root): an
    NFS mount that dropped leaves an empty folder on the root disk, and a tier written there would fill it. `disk` is
    the box whose disk it is, so ranks sharing one are judged by the sum."""
    d = _keys(where, raw, ("dir", "mount", "disk"), ("ram_gb",))
    paths = {}
    for key in ("dir", "mount"):
        v = _text(f"{where}.{key}", d[key], _ABS_PATH, "an absolute path of [A-Za-z0-9._/-] on the rank's box")
        if v != posixpath.normpath(v):
            raise ValueError(f"{where}.{key} must be a plain absolute path ({posixpath.normpath(v)!r}), got {v!r}")
        paths[key] = v
    if not paths["dir"].startswith(paths["mount"].rstrip("/") + "/") or paths["dir"] == paths["mount"]:
        raise ValueError(f"{where}.dir {paths['dir']!r} is not under its mount {paths['mount']!r}")
    disk = _text(f"{where}.disk", d["disk"])
    if disk not in boxes:
        raise ValueError(f"{where}.disk {disk!r} is no box of this fleet")
    ram = d.get("ram_gb")
    if "ram_gb" in d and (isinstance(ram, bool) or not isinstance(ram, int) or not 1 <= ram <= 64):
        raise ValueError(f"{where}.ram_gb must be a whole number of GB in 1..64 (the RAM buffer SGLang's disk tier "
                         f"passes its pages through), got {ram!r}")
    return KvOffload(disk=disk, disk_ranks=1, ram_gb=ram, **paths)


def _link(where: str, link: str | None, binds: bool, ranks, cards, boxes: Mapping[str, Box]) -> str | None:
    """The server's link (its group's) — one its topology may name (executors.py) — or None where it binds none."""
    if not binds:
        return None
    from vllm_lb.executors import topology_of
    probe = topology_of(type("Probe", (), {"ranks": tuple(ranks), "serving_cards": tuple(cards), "link": link}),
                        boxes)
    why = probe.problem()
    if why:
        raise ValueError(f"{where}: {why}")
    return link


#: A server's key naming the load balancer it is attached to — or `none` (`DETACHED`): started, never routed.
ATTACH = "load_balancer"
DETACHED = "none"
#: `loose: refuse` — a load balancer that takes only a model one of its servers serves.
REFUSE = "refuse"


def _servers(source: str, raw: Any) -> tuple[dict, dict]:
    """The file's `servers:` split by who starts them: the engines the gateway starts or observes (`control` ssh, local,
    none — each a `Server`) and the CLASSIC servers the broker starts (`control: broker` — each a `Backend`)."""
    servers = _named(f"{source}: servers", raw["servers"])
    classic = {n: c for n, c in servers.items() if isinstance(c, dict) and c.get("control") == BROKER}
    return {n: c for n, c in servers.items() if n not in classic}, classic


def _attached(where: str, raw: Any) -> str | None:
    """The load balancer a server names (`load_balancer`) — None for `none` — or ValueError naming the line to add.
    Whether a load balancer of that name exists is the whole table's check (`_load_balancers`)."""
    if not isinstance(raw, dict) or ATTACH not in raw:
        raise ValueError(f"{where} names no {ATTACH}: the load balancer it is attached to (a key of `load_balancers:`) "
                         f"— or `{ATTACH}: {DETACHED}` for a server that is started and never routed. Add the line.")
    name = _text(f"{where}.{ATTACH}", raw[ATTACH], _NAME, f"a load balancer's name, or `{DETACHED}`")
    return None if name == DETACHED else name


def _classic(source: str, name: str, raw: Any, boxes: Mapping[str, Box]) -> Backend:
    """A CLASSIC server (`control: broker`): the broker starts it on its box's serving cards and names it by that box's
    label; the gateway leases it and dials `url`. It states its box (one rank) and nothing the broker decides — no
    model, no launch, no protocols (its build of the image matrix states those)."""
    where = f"{source}: servers.{name}"
    _keys(where, raw, (ATTACH, "control", "url", "boxes"))
    listed = raw["boxes"]
    if not isinstance(listed, list) or len(listed) != 1:
        raise ValueError(f"{where}.boxes must name its one box ([<box>]): a classic server runs on one box")
    box = boxes.get(listed[0]) if isinstance(listed[0], str) else None
    if box is None:
        raise ValueError(f"{where}.boxes: {listed[0]!r} is no box of this fleet")
    if not box.serving_cards:
        raise ValueError(f"{where}: box {box.name!r} has no card with serves: true for the server to run on")
    return Backend(box=box.name, url=_text(f"{where}.url", raw["url"], _URL, "an http(s) URL"), name=name,
                   load_balancer=_attached(where, raw))


def _load_balancers(source: str, raw: Any, clusters: Mapping[str, Server], backends: Mapping[str, Backend]
                    ) -> dict[str, LoadBalancer]:
    """THE GATEWAY'S ROUTES (`load_balancers:`, vllm_lb/load_balancers.py), every key said:

      task     chat | transcription — the one task it routes; its servers serve it
      default  true | false — does it take a request of its task naming no model, or a name nothing claims? At most
               one per task; none = such a request is refused 400 naming the live models
      names    extra names it claims, beyond what its servers serve: exact, or `prefix*`; [] = none
      loose    the ORDER a request with no served name walks its servers in — the first that is ready takes it. An
               entry is a server, or a list of servers walked as one. `refuse` = it takes served names only.
      port     its OWN ENDPOINT: the TCP port the gateway listens on for it alone — a request there is
               routed through it and nothing else; `none` = no endpoint of its own. Required, so "no endpoint" is
               a choice, never an omission. Inside LB_ENDPOINT_PORTS, not the main port, not LB_HW_PORT: env, checked
               where both are known (config.endpoint_refusal); two load balancers on one port: `load_balancers.check`.

    Held to the table's invariants with every server's attachment (`load_balancers.check`)."""
    where = f"{source}: load_balancers"
    out: dict[str, LoadBalancer] = {}
    for name, lb in _named(where, raw).items():
        w = f"{where}.{name}"
        if isinstance(lb, dict) and "port" not in lb:
            raise ValueError(f"{w} takes task, default, names, loose, port; missing port — the port it answers on "
                             f"alone (inside lb/.env LB_ENDPOINT_PORTS), or `port: {NO_PORT}` for no endpoint of its "
                             f"own (since 2026-12-04; {MIGRATE} with `port: {NO_PORT}` on each)")
        _keys(w, lb, ("task", "default", "names", "loose", "port"))
        if not isinstance(lb["default"], bool):
            raise ValueError(f"{w}.default must be true or false, got {lb['default']!r}")
        names, loose = lb["names"], lb["loose"]
        if not isinstance(names, list) or any(not isinstance(n, str) for n in names):
            raise ValueError(f"{w}.names must list the names it claims (exact, or prefix*; [] for none), got {names!r}")
        entries = None
        if loose != REFUSE:
            if not isinstance(loose, list) or any(
                    not (isinstance(e, str) or (isinstance(e, list) and e and all(isinstance(n, str) for n in e)))
                    for e in loose):
                raise ValueError(f"{w}.loose must be `{REFUSE}`, or the order a request with no served name walks its "
                                 f"servers in — each entry a server, or a list of servers walked as one — got {loose!r}")
            entries = tuple((e,) if isinstance(e, str) else tuple(e) for e in loose)
        port = lb["port"]
        if port != NO_PORT and (isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536):
            raise ValueError(f"{w}.port must be the TCP port this load balancer answers on alone (inside lb/.env "
                             f"LB_ENDPOINT_PORTS), or `{NO_PORT}` for no endpoint of its own; got {port!r}")
        out[name] = LoadBalancer(name, lb["task"] if isinstance(lb["task"], str) else repr(lb["task"]),
                                 lb["default"], tuple(names), entries, port=None if port == NO_PORT else port)
    check_table(routing_servers(out, clusters, backends), source)
    return out


def routing_servers(load_balancers: Mapping[str, LoadBalancer], clusters: Mapping[str, "Server"],
                    backends: Mapping[str, Backend], can_run=lambda name: frozenset(),
                    models=frozenset(), attachments: Mapping[str, str | None] | None = None,
                    classic_models=frozenset()) -> Table:
    """THE ROUTING TABLE of a fleet (load_balancers.Table): its load balancers, and every server as routing knows it —
    an engine by its task, attachment and declared model, a classic server as a chat server declaring the one classic
    model (`CLASSIC_REF`: classic servers answer as one). `can_run(name)`: the names that server can run, and
    `models`: every name the deployment declares, and `classic_models`: the names a classic server can run — the
    caller's, who holds the catalog (router.table_of).
    `attachments`: each server's load balancer AS IT STANDS IN THIS RUN (routes.py) — None = the file's own."""
    from vllm_lb.load_balancers import model_key
    at = (lambda name, file: file) if attachments is None else (lambda name, file: attachments.get(name))
    servers = {c.name: RoutedServer(c.name, c.task, at(c.name, c.load_balancer),
                                    c.model.ref if c.model is not None else None, frozenset(can_run(c.name)),
                                    model_key(c.recipe) if getattr(c, "recipe", None) else None)
               for c in clusters.values()}
    servers.update({b.name: RoutedServer(b.name, "chat", at(b.name, b.load_balancer), CLASSIC_REF,
                                         frozenset(classic_models)) for b in backends.values()})
    return Table(dict(load_balancers), servers,
                 frozenset(models) | frozenset(m for s in servers.values() for m in s.can_run))


def parse_fleet(text: str, source: str, library: Mapping[str, HardwareProfile] | None = None,
                catalog=None) -> Fleet:
    """The fleet `text` describes, validated against the hardware `library` (default: the shipped types) and, for a
    cluster that names its model, the model `catalog` (default: the shipped one, read only then) — or ValueError
    naming `source` and the value."""
    lib = types() if library is None else library
    loaded: list = []

    def models():
        if catalog is not None:
            return catalog
        if not loaded:
            # The shipped catalog RESOLVED AGAINST THIS FLEET (its own targets), not whichever file LB_FLEET names.
            from vllm_lb.catalog import ModelCatalog
            loaded.append(ModelCatalog.load(deployment=catalog_deployment(raw, source, lib)))
        return loaded[0]

    raw = yamlfile.parse(text, source)
    _top(source, raw)
    boxes_raw = _named(f"{source}: boxes", raw["boxes"])
    if not boxes_raw:
        raise ValueError(f"{source}: boxes must name at least one box")
    boxes = {name: _box(source, name, b, lib) for name, b in boxes_raw.items()}
    for attr in ("hostname", "label"):
        seen: dict[str, str] = {}
        for b in boxes.values():
            v = getattr(b, attr)
            if v is not None and v in seen:
                raise ValueError(f"{source}: boxes {seen[v]!r} and {b.name!r} share the {attr} {v!r}")
            if v is not None:
                seen[v] = b.name
    groups = _box_groups(source, raw["box_groups"], boxes)
    boxes = _pools(source, boxes, groups, _memory_free(f"{source}: {MEMORY_FREE}", raw[MEMORY_FREE]))
    gateway = _gateway(source, raw["gateway"], boxes)
    engines, classic = _servers(source, raw)
    clusters = {name: _cluster(source, name, c, boxes, models, groups) for name, c in engines.items()}
    # A box's ssh is for a cluster that reaches it over SSH: on a box a node without SSH runs on, an ssh no such
    # cluster uses is refused — a box that also carries a pair's rank (its ssh) may host a local node beside it. A
    # RECIPE server is itself reached over its box's ssh (node_remote.py; `_recipe` refuses one without it), so its
    # box's ssh is used whatever else runs there.
    for c in clusters.values():
        control = CONTROLS[c.control]
        if c.recipe is not None:
            continue
        for r in c.ranks:
            box = boxes[r.box]
            if control.ssh == "forbidden" and box.ssh is not None and not any(
                    (CONTROLS[o.control].ssh == "required" or o.recipe is not None)
                    and any(q.box == box.name for q in o.ranks) for o in clusters.values()):
                raise ValueError(f"{source}: servers.{c.name}: control {c.control} reaches nothing over SSH — "
                                 f"{control.executor} — but box {box.name!r} names ssh {box.ssh}; no server that "
                                 f"reaches it over SSH runs there, so nothing would use it")
    # THE SERVERS ARE A CATALOG (operator, 2026-10-17; worklog/parallel-clusters.md): what this fleet CAN run. Two
    # declared servers may share a box, and which of them RUN is their stored wishes' (cluster_run.py: a box held by a
    # server wanted up, or not off, blocks another's Start unless their memory needs fit its pool, `share_problem`).
    # Nothing is chosen here to start at boot (`run_at_boot`, retired 2026-12-03): every launchable server is in the
    # run, and one whose launch the fit refused (`unlaunchable`) is declared, not run — kept, never raised, so it
    # blocks only itself.
    backends: dict[str, Backend] = {}
    for name, b in classic.items():
        server = _classic(source, name, b, boxes)
        if server.box in backends:
            raise ValueError(f"{source}: servers.{name} and servers.{backends[server.box].name} are both classic "
                             f"servers on box {server.box!r}: one classic server a box (it is named by its box's "
                             f"label to the broker)")
        backends[server.box] = server
    _published_once(source, clusters, backends, boxes, groups)
    load_balancers = _load_balancers(source, raw["load_balancers"], clusters, backends)
    takes_loose = {n for lb in load_balancers.values() if lb.default for n in lb.listed}
    clusters = {n: replace(c, default=n in takes_loose) for n, c in clusters.items()}
    # A box whose card serves and that no server runs on yet is a FREE BOX — a drop target for recipes (Phase A F1,
    # 2026-12-04: a fleet of only its boxes, R10, must load). It still needs its label: the server a drop writes on it
    # is named by it.
    used = {r.box for c in clusters.values() for r in c.ranks} | set(backends)
    for b in boxes.values():
        if (b.serving_cards or b.name in used) and b.label is None:
            raise ValueError(f"{source}: boxes.{b.name} serves, so it needs a label (its GPU lane: what its servers "
                             f"are called)")
    return Fleet(source=source, boxes=MappingProxyType(boxes), servers=MappingProxyType(clusters),
                 backends=MappingProxyType(backends),
                 load_balancers=MappingProxyType(load_balancers),
                 health=parse_policy(f"{source}: health", raw["health"]) if "health" in raw else None,
                 box_groups=MappingProxyType(groups), gateway=gateway)


def start_checker(cluster: Server, catalog):
    """A cluster Start's own validator for `cluster` (`cluster.DesiredStore.check`), with the fleet's offers, KV dtypes
    and serving cards' arch — what the setup wizard (deploy/setup/render.py) holds a pair's first Start to before the
    gateway ever boots, so a prefilled or typed first Start is refused in the switch's own words at --check, not at
    Phase 4. Nothing is read or written."""
    from vllm_lb.cluster import DesiredStore
    return DesiredStore("", catalog=catalog, offers=cluster.offers, kv_dtypes=cluster.kv_dtypes,
                        archs=tuple(c.type.arch.value for c in cluster.serving_cards))


def catalog_targets(raw: Any, source: str, library: Mapping[str, HardwareProfile] | None = None) -> dict:
    """WHAT THE MODEL CATALOG'S PROFILES LAUNCH ONTO in this fleet (resolve.py): ServingMode → one `resolve.Target`
    (accelerator × platform × TP), or the reason there is none, as a string.

      cluster  the cards of every cluster whose Start names its model from the catalog's cluster profiles — a control
               whose `model` is "forbidden" (the ssh pair, lb/cluster/tp-rank): its ranks' serving cards
      classic  the serving cards of each box a classic server runs on (`control: broker`), one server a box

    Several such clusters (or servers) must make the SAME target — one catalog resolves one image a profile; a fleet
    whose two pairs differ is refused naming both (docs/design/engines.md, Open items). Read from the raw document so
    the catalog can be resolved before the fleet's own model references are checked against it (parse_fleet)."""
    from vllm_lb.catalog import CLASSIC, CLUSTER_MODE
    from vllm_lb.resolve import target_of
    lib = types() if library is None else library
    _top(source, raw)
    boxes = {name: _box(source, name, b, lib) for name, b in _named(f"{source}: boxes", raw["boxes"]).items()}

    def ranked(where: str, names) -> "object":
        unknown = [b for b in names if b not in boxes]
        if unknown:
            raise ValueError(f"{where}: no box {unknown[0]!r} in boxes")
        return target_of([c for b in names for c in boxes[b].serving_cards], [boxes[b].platform for b in names],
                         where=where)

    found: dict[str, list] = {CLUSTER_MODE: [], CLASSIC: []}
    engines, classic = _servers(source, raw)
    for name, c in engines.items():
        control = CONTROLS.get(c.get("control")) if isinstance(c, dict) else None
        if control is not None and control.model == "forbidden":
            found[CLUSTER_MODE].append(ranked(f"{source}: servers.{name}", _listed_boxes(c)))
    for name, b in classic.items():
        found[CLASSIC].append(ranked(f"{source}: servers.{name}", _listed_boxes(b)))
    out: dict = {}
    for mode, targets in found.items():
        keys_ = sorted({t.key for t in targets})
        if not targets:
            out[mode] = (f"{source} names no {'server the catalog' if mode == CLUSTER_MODE else 'classic server its'} "
                         f"{mode} profiles launch onto")
        elif len(keys_) > 1:
            raise ValueError(f"{source}: the catalog's {mode} profiles would launch onto {len(keys_)} different "
                             f"targets ({'; '.join(keys_)}): one catalog resolves one image a profile")
        else:
            out[mode] = targets[0]
    return out


def _listed_boxes(raw: Any) -> list:
    """A raw server's `boxes` as far as they are names — the loader proper (`_server_boxes`) refuses the rest."""
    listed = raw.get("boxes") if isinstance(raw, dict) else None
    return [b for b in listed if isinstance(b, str)] if isinstance(listed, list) else []


def catalog_targets_of(path: str | Path, library: Mapping[str, HardwareProfile] | None = None) -> dict:
    """`catalog_targets` of the fleet file at `path`."""
    p = Path(path)
    return catalog_targets(yamlfile.read(p), p.name, library)


#: A checkpoint entry's keys (`checkpoints.<id>`): where the model sits, its uncensored twin, its drafter checkpoint.
CHECKPOINT_KEYS = ("path", "uncensored", "draft")


def catalog_deployment(raw: Any, source: str, library: Mapping[str, HardwareProfile] | None = None):
    """WHAT THE MODEL CATALOG IS ASSEMBLED FOR in this fleet (`catalog.Deployment`): its targets (`catalog_targets`)
    and `checkpoints` — model id → the folders, relative to the models roots (MODELS_SEARCH_DIRS; a node's
    EDGE_MODELS_DIR), where THIS deployment staged it: `path`, its `uncensored` twin, its `draft` checkpoint. Where a
    checkpoint sits was a catalog row's `path` until 2026-10-30; it is the deployment's, so it lives here. A model the
    block does not name is not staged here: the catalog lists it as absent and refuses a Start of it, naming this key."""
    from vllm_lb.catalog import Checkpoint, Deployment
    targets = catalog_targets(raw, source, library)
    block = raw.get("checkpoints", {}) if isinstance(raw, dict) else {}
    if not isinstance(block, dict):
        raise ValueError(f"{source}: checkpoints must map a model id to {{path, uncensored, draft}}")
    out = {}
    for mid, c in block.items():
        w = f"{source}: checkpoints.{mid}"
        _keys(w, c, ("path",), ("uncensored", "draft"))
        for k in CHECKPOINT_KEYS:
            if k in c and (not isinstance(c[k], str) or not c[k].strip()):
                raise ValueError(f"{w}.{k} must be a folder relative to the models roots, got {c[k]!r}")
        out[str(mid)] = Checkpoint(c["path"], c.get("uncensored"), c.get("draft"))
    return Deployment(targets, MappingProxyType(out), source)


def catalog_deployment_of(path: str | Path, library: Mapping[str, HardwareProfile] | None = None):
    """`catalog_deployment` of the fleet file at `path`."""
    p = Path(path)
    return catalog_deployment(yamlfile.read(p), p.name, library)


def load_fleet(path: str | Path, library: Mapping[str, HardwareProfile] | None = None, catalog=None) -> Fleet:
    """The fleet file at `path`, validated — or ValueError naming the file and the value."""
    p = Path(path)
    return parse_fleet(yamlfile.read_text(p), p.name, library, catalog)


def validate_launch(cluster: Server, overrides: Mapping[str, Any], *, image_required: bool = True) -> NodeLaunch:
    """The launch an INTENT asks for: `cluster`'s launch block (its boot default) with `overrides` applied, validated
    by the SAME code as the block itself — the model one of its `choices`, the figures within that model's catalog
    limits (`_figures`), the prefill chunk within vLLM's own rules (`_chunk`; null gives it back to vLLM's default),
    its weights within the serving card's share (`_fit`; a pinned pool, `_pin`, within the whole card), a RAM tier
    within its family and its box's bound (`_ram_tier`) — what the LB's panel may request and what the host's
    applier checks before it runs anything. Only `MOVABLE` keys move; `{}` is the boot default; null gives an optional
    key back to vLLM. A RECIPE SERVER's intent carries its image (the box's docker id of its build's tag, resolved at
    its Start); `image_required` False only where no image is run — the memory a launch takes (`pool_need`), which no
    image changes — and then the launch names the build's tag.
    ValueError naming the key for a cluster this LB does not drive or that names no launch, an unknown, fixed or
    derived key, a model the fleet does not offer, a value out of bounds, or a launch that does not fit."""
    where = f"the intent for servers.{cluster.name}"
    control = CONTROLS[cluster.control]
    if not control.drives:
        raise ValueError(f"{where}: control {control.name} — this LB only observes it ({control.executor}), so no "
                         f"intent of the LB's moves it")
    launch = cluster.launch
    if not isinstance(launch, SelectedLaunch) or not cluster.choices:
        raise ValueError(f"{where}: the server names no launch block with choices — nothing to move from")
    if not isinstance(overrides, Mapping):
        raise ValueError(f"{where} must be a mapping of launch keys, got {type(overrides).__name__}")
    # A RECIPE SERVER'S IMAGE is resolved at its Start (the box's docker id of its build's tag): its intent carries it.
    from_recipe = cluster.recipe is not None
    carried = ("image",) if from_recipe else ()
    unknown = [str(k) for k in overrides if k not in (*MOVABLE, *_FIXED, *_DERIVED, "choices")]
    fixed = [k for k in overrides if k in (*_FIXED, "choices") and k not in carried]
    derived = [k for k in overrides if k in _DERIVED]
    if unknown or fixed or derived:
        raise ValueError(f"{where} moves only {', '.join(MOVABLE)}"
                         + (f"; {', '.join(unknown)} is no launch key" if unknown else "")
                         + (f"; {', '.join(fixed)} is the fleet file's alone" if fixed else "")
                         + (f"; {', '.join(derived)} follows the model (its catalog row's)" if derived else ""))
    ref = overrides.get("model", launch.model)
    model = next((m for m in cluster.choices if m.ref == ref), None)
    if model is None:
        raise ValueError(f"{where}.launch.model {ref!r} is not among the fleet's choices: "
                         f"{', '.join(m.ref for m in cluster.choices)}")
    w = f"{where}.launch"
    engine = _engine(w, model)
    base = _run_by(launch, engine, cluster.task)
    asked = {**{k: getattr(base, k) for k in (*_FIGURES, *OPTIONAL)},
             **{k: v for k, v in overrides.items() if k in (*_FIGURES, *OPTIONAL)}}
    length, seqs, util = _figures(w, asked, model, fraction=not from_recipe
                                  or "gpu_memory_utilization" in engine.reads(cluster.task))
    chunk, pin, ram = _chunk(w, asked, seqs), _pin(w, asked), _ram(w, asked)
    image = cluster.images[model.spec.id]
    dtype = _kv_dtype(w, asked.get(KV_DTYPE), image, cluster.serving_cards)        # the build's tag is what is recorded
    if from_recipe and (image_required or "image" in overrides):
        image = overrides.get("image")
        if image is None:
            raise ValueError(f"{w} names no image: a recipe server's intent carries the docker id its box holds "
                             f"{cluster.images[model.spec.id]} under (sha256:<64 hex>), resolved at its Start")
        if not isinstance(image, str) or not _IMAGE_ID.fullmatch(image):
            raise ValueError(f"{w}.image {image!r} must be a docker image id, sha256:<64 hex> — docker runs an image "
                             f"by its bare id, and a recipe server runs exactly the bits its box's inventory found")
    moved = SelectedLaunch(image=image, engine=engine.name, served_name=model.spec.served_name, max_model_len=length,
                           max_num_seqs=seqs, gpu_memory_utilization=util, max_num_batched_tokens=chunk,
                           kv_cache_memory=pin, kv_offload_ram_gib=ram, kv_cache_dtype=dtype,
                           reasoning_parser=launch.reasoning_parser, tool_call_parser=launch.tool_call_parser,
                           model=model.ref, checkpoint=model.checkpoint, draft=model.spec.node_draft,
                           vision=model.spec.vision is True, max_queue=_queue(w, asked),
                           compute_type=_compute(w, asked))
    engine.fit(w, model, cluster.serving_cards[0].type, moved, box=cluster.boxes[0])
    _ram_tier(w, ram, cluster.serving_cards, {b.name: b for b in cluster.boxes})
    return moved


def engine_block(cluster: Server, ref: str | None) -> dict:
    """WHAT /lb/status SAYS OF A CLUSTER'S SERVER, from the declarations alone: its task, the engine of the choice `ref`
    (else the boot launch's) with its settings and tiles, every engine its choices run, the tiles the panel draws, and
    the card it serves on as the fleet's hardware type names it — never the engine's own device string (CTranslate2's
    HIP build answers "cuda" on an AMD card). A cluster with no launch (the pair, an observed node) names no engine:
    its tiles are its task's."""
    choice = next((m for m in cluster.choices if m.ref == ref), None)
    name = (ENGINES[choice.spec.node_engine].name if choice is not None and choice.spec.node_engine
            else cluster.launch.engine if cluster.launch is not None else None)
    engine = ENGINES[name].view(cluster.task) if name else None
    card = cluster.serving_cards[0].type
    runtime = card.gpu_runtime
    return {"task": cluster.task, "engine": engine,
            "engines": {e: ENGINES[e].view(cluster.task) for e in cluster.engines},
            "tiles": engine["tiles"] if engine else list(TASK_TILES[cluster.task]),
            "hardware": f"{card.name} · {runtime.value}" if runtime.known else card.name}


def pool_need(cluster: Server, overrides: Mapping[str, Any] | None = None) -> float:
    """THE GiB OF ITS BOX'S GPU POOL a one-host node's launch takes — its launch block moved by an intent's `overrides`,
    judged first by `validate_launch` — what clusters sharing one box sum (`share_problem`). ValueError where it cannot
    be said: a cluster this LB does not drive, names no launch, or whose launch the fleet refuses."""
    launch = validate_launch(cluster, overrides or {}, image_required=False)
    model = next(m for m in cluster.choices if m.ref == launch.model)
    return ENGINES[launch.engine].pool_gib(model, cluster.serving_cards[0].type, launch)


def start_memory_problem(cluster: Server, overrides: Mapping[str, Any] | None, box_sample: Mapping[str, Any] | None,
                         *, held_gib: float = 0.0, no_report_why: str = "") -> str:
    """WHY A START OF one-host node `cluster` AT `overrides` CANNOT BE HAD ON ITS BOX NOW — "" when it can, or when its
    engine's start keeps nothing free beside what it loads (`NodeEngine.start_need_gib` None: no gate).

    THE BOX'S LIVE MEMORY (2026-12-04): TensorFold's start needs pool + engine + its startup reserve AVAILABLE (on a
    unified GPU its budget is MemAvailable less the reserve) and refuses itself otherwise — under docker's restart
    policy a crash loop. The fleet's bound (`_fit`) cannot see the box's other workers; MemAvailable can. `box_sample`:
    the box's latest hardware report as hw.HwCollector.snapshot gives it (`ram_total_mb`, `ram_used_mb` = MemTotal −
    MemAvailable, `age_s`; the live figures None once stale). A report missing or stale REFUSES, naming why — a figure
    nobody sent is never read as room. `held_gib`: what the node's OWN running engine holds now (its pool need at the
    launch it runs), which a relaunch frees before it starts and the report counts as used."""
    launch = validate_launch(cluster, overrides or {}, image_required=False)
    model = next(m for m in cluster.choices if m.ref == launch.model)
    card, box = cluster.serving_cards[0].type, cluster.boxes[0]
    need = ENGINES[launch.engine].start_need_gib(model, card, launch)
    if need is None:
        return ""
    total_gib, parts = need
    if box_sample is None or (box_sample.get("stale") and no_report_why):
        # `no_report_why`: the listener's own reason its datagrams are dropped (hw.HwCollector.dropped_why — a clock
        # off the gateway's), said instead of the guess that the sender is silent.
        return (f"{no_report_why}: whether it holds {total_gib:g} GiB ({parts}) now is unknown" if no_report_why
                else f"box {box.name}: no hardware report from it, so whether it holds {total_gib:g} GiB ({parts}) "
                     f"now is unknown — its sender (lb/hw_sender) is not reporting")
    total, used = box_sample.get("ram_total_mb"), box_sample.get("ram_used_mb")
    age = box_sample.get("age_s")
    if box_sample.get("stale") or (total is None and used is None and isinstance(age, (int, float))
                                   and not isinstance(age, bool) and "stale" not in box_sample):
        return (f"box {box.name}: its last hardware report is {age:g} s old, past the gateway's freshness limit "
                f"(LB_HW_MAX_AGE_S) — what it holds now is unknown")
    real = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0  # noqa: E731
    if not real(total) or not real(used) or total <= 0 or used > total:
        return (f"box {box.name}: its hardware report carries no valid RAM figures (ram_total_mb {total!r}, "
                f"ram_used_mb {used!r}: finite, not negative, used within total) — what it holds now is unknown")
    available = (total - used) / 1024 + held_gib
    if available + 1e-9 < total_gib:
        held = f", {held_gib:g} GiB of it what the running node frees" if held_gib else ""
        return (f"box {box.name} has {available:.1f} GiB available{held} (its sender, "
                f"{box_sample.get('age_s', 0):g} s ago) "
                f"and this start needs {parts} = {total_gib:g} GiB: TensorFold would refuse itself and restart in a "
                f"loop — free {total_gib - available:.1f} GiB on the box, or start it with a smaller kv_cache_memory")
    return ""


def measured_beside(starting: str, holder: str) -> bool:
    """Is a cluster of control `holder` on a box no obstacle to one of control `starting` — a ONE-HOST node (`none`,
    started by its own deployment, or `local`, by its host's applier) beside a pair (`ssh`), whose start measures the
    box's free memory itself (tp-rank's gate on MemAvailable), the node's use in it. Not the other way: a node starting
    beside a running pair has no such measurement, and beside anything sized from stated needs (`share_problem`) a node
    that states none still holds its box."""
    return holder in ("none", "local") and starting == "ssh"


def share_problem(box: Box, needs: Mapping[str, float | str]) -> str:
    """MAY THESE CLUSTERS HOLD `box` AT ONCE — "" when they may, else why, in their numbers. `needs`: each cluster's
    `pool_need` in GiB, or why it is unknown. A box is shared only where its memory is ONE pool the fleet bounds (its
    serving card's family: `shared_pool`, the box's memory less the fleet's memory_free), every need is known, and their sum is
    within the bound. Anything else holds the box whole (fail closed) — never an eviction, never a guessed need."""
    bound, why = box.serving_cards[0].type.memory.shared_pool(box)
    if bound is None:
        return f"{why}: one server holds it whole"
    unknown = [f"{name}'s memory need is unknown ({need})" for name, need in needs.items() if isinstance(need, str)]
    if unknown:
        return "; ".join(unknown) + f": box {box.name} is shared only by servers whose needs are known"
    total = sum(needs.values())
    if total > bound:
        return (" + ".join(f"{name} {need:.2f} GiB" for name, need in needs.items())
                + f" = {total:.2f} GiB > box {box.name}'s {bound:g} GiB ({box.pool_said})")
    return ""


def _served_spec(cluster: Server, launch: NodeLaunch):
    """The catalog row a node's launch serves: the selected choice's (`SelectedLaunch.model`), else the cluster's own."""
    ref = getattr(launch, "model", None)
    return next((m for m in cluster.choices if m.ref == ref), cluster.model).spec


def node_env(fleet: Fleet, name: str, overrides: Mapping[str, Any] | None = None) -> list[str]:
    """The KEY=VALUE lines a standalone node's compose reads (deploy/standalone), from cluster `name`'s launch block —
    moved by an intent's `overrides` (`validate_launch`) when given — its GPU the cluster's ONE serving card's
    nvidia-smi index, so no server file names the card again. ValueError for a cluster that does not exist, names no
    launch, serves on other than one card, or an intent `validate_launch` refuses."""
    cluster = fleet.servers.get(name)
    if cluster is None:
        raise ValueError(f"{fleet.source}: no server {name!r}; the servers are {', '.join(fleet.servers) or 'none'}")
    launch = cluster.launch
    if launch is None:
        raise ValueError(f"{fleet.source}: server {name!r} names no launch block — its node is not launched from "
                         f"this fleet file")
    if overrides is not None:
        launch = validate_launch(cluster, overrides)
    if len(cluster.serving_cards) != 1:
        raise ValueError(f"{fleet.source}: server {name!r} serves on {len(cluster.serving_cards)} cards; a "
                         f"standalone node runs on one")
    card = cluster.serving_cards[0]
    # HOW THE CONTAINER ATTACHES THE CARD is the card type's fact (`gpu_runtime`): up.sh runs the node with the compose
    # override of that name (deploy/standalone/node-gpu.<runtime>.yml) — selected by data, never by a vendor branch.
    limits = fleet.boxes[card.box].node_limits
    if limits is None:
        raise ValueError(f"{fleet.source}: box {card.box!r} states no {NODE_LIMITS} (memory_gib, cpus, pids, nice): "
                         f"its node container runs bounded, never by a default")
    if not card.type.gpu_runtime.known:
        raise ValueError(f"{fleet.source}: server {name!r} serves on a {card.type.key}, whose type states no "
                         f"gpu_runtime ({card.type.gpu_runtime.source}): no container recipe attaches it")
    return launch_lines(launch, quant_method=mfu_quant(_served_spec(cluster, launch)),
                        gpu_runtime=card.type.gpu_runtime.value,
                        platform=fleet.boxes[cluster.serving_cards[0].box].platform, gpu=card.index, limits=limits)


def mfu_quant(spec) -> str | None:
    """THE QUANT METHOD THE MFU PATCH IS JUDGED BY, for a catalog row: its own — except a DECISION model's, which gets none.
    The patch exists for the compute / bandwidth tiles (`TASK_TILES`), and a decision card draws neither; it is also
    written against the vLLM this project's chat nodes run, never read against the build a decision model needs, so a
    node that does not need it does not load it (PYTHONPATH replaces the image's own)."""
    return None if spec.task == DECISION else spec.quant_method


def mfu_patched(launch: NodeLaunch, quant_method: str | None) -> bool:
    """Does this launch load the MFU byte-size patch — an engine that loads it (`NodeEngine.mfu_patch`) serving a
    checkpoint whose quant method needs it (MFU_PATCHED_QUANTS)?"""
    return bool(ENGINES[launch.engine].mfu_patch and quant_method in MFU_PATCHED_QUANTS)


def launch_lines(launch: NodeLaunch, *, quant_method: str | None, gpu_runtime: str, platform: str,
                 gpu: int | None = None, limits: NodeLimits | None = None) -> list[str]:
    """THE NODE-ENV LINES OF ONE LAUNCH — the one renderer of what a standalone node's compose reads
    (deploy/standalone/node*.yml): a fleet node's (`node_env`, with its card's index and its box's limits) and a recipe
    directory's target file (vllm_lb/recipe_dirs.py, without them: the card and the limits are the box's own wiring,
    its .env). `gpu` / `limits` None leave their lines out — never a stand-in value. ValueError for a value holding a
    line break, whatever built the launch: it would add lines to the env file (EDGE_NODE_IMAGE, COMPOSE_FILE …)."""
    lines = _launch_lines(launch, quant_method=quant_method, gpu_runtime=gpu_runtime, platform=platform, gpu=gpu,
                          limits=limits)
    broken = [ln for ln in lines if "\n" in ln or "\r" in ln]
    if broken:
        raise ValueError(f"node-env line {broken[0].split('=', 1)[0]} holds a line break: {broken[0]!r} — a value is "
                         f"one line of an env file")
    return lines


def _launch_lines(launch: NodeLaunch, *, quant_method, gpu_runtime, platform, gpu, limits) -> list[str]:
    return [f"EDGE_NODE_IMAGE={launch.image}", *([f"EDGE_NODE_GPU={gpu}"] if gpu is not None else []),
            f"EDGE_NODE_GPU_RUNTIME={gpu_runtime}",
            *launch.model_lines(),
            # WHAT ITS ENGINE READS, and nothing another engine would: each line a setting it declares.
            *ENGINES[launch.engine].env_lines(launch),
            # THE MFU BYTE-SIZE PATCH, by the checkpoint's own quant method (the catalog's), on an engine that loads it
            # (`NodeEngine.mfu_patch`): on only where it is needed.
            f"EDGE_NODE_MFU_PATCH={'on' if mfu_patched(launch, quant_method) else 'off'}",
            # THE CONTAINER'S LIMITS, the box's (`node_limits`): memory (no swap), CPUs, processes, niceness.
            *(limits.lines() if limits is not None else []),
            # The CPU the image must be built for — compose's `platform:` refuses an image built for another.
            f"EDGE_NODE_PLATFORM={platform}",
            # THE SERVER IT RUNS (`ENGINES`, the choice's catalog `node_engine`): up.sh adds node-engine.<engine>.yml.
            f"EDGE_NODE_ENGINE={launch.engine}"]


#: A recipe node's compose project, container and network name: `catflops-node-<server>` — compose takes a project
#: name of lowercase letters, digits, `-` and `_` only.
NODE_PREFIX = "catflops-node-"
_COMPOSE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")


def lowest_unheld_node_port(fleet: Fleet, box: str) -> int:
    """THE PORT A NEW ONE-BOX RECIPE SERVER ON `box` IS GIVEN (the board's drop writes it as the entry's `port`): the
    lowest of the box's `node_ports` no server of the fleet is published on at the box's api_address — ValueError
    naming the key when the box states no range, or every port in it is taken. Never a port outside the range."""
    b = fleet.boxes[box]
    if b.node_ports is None:
        raise ValueError(f"{fleet.source}: box {box!r} states no {NODE_PORTS} ({{first, last}}: the ports its one-box "
                         f"recipe servers are published on, free on its api_address) — add it to run one there")
    held = {_address(s.url) for s in fleet.servers.values()} | {_address(c.url) for c in fleet.backends.values()}
    first, last = b.node_ports
    for port in range(first, last + 1):
        if (b.api_address, port) not in held:
            return port
    raise ValueError(f"{fleet.source}: every port of boxes.{box}.{NODE_PORTS} ({first}-{last}) is taken by a server "
                     f"of this fleet: widen the range (ports free on {b.api_address}) or remove a server there")


def recipe_node_wiring(fleet: Fleet, name: str, fleet_id: str, box_id: str) -> list[str]:
    """THE SERVER FILE THE GATEWAY WRITES FOR ITS ONE-BOX RECIPE SERVER `name` (node_remote.py) — what a declared local
    node's host states by hand in deploy/standalone/.env, derived here from the fleet, so a recipe server has no file
    of its own to keep: its compose project, container and network (`NODE_PREFIX` + its name: two nodes on one box are
    two projects), the address it is published at (its box's api_address on its `port`, a private address the gateway
    dials from its own box — `EDGE_NODE_PUBLISH_PRIVATE`), the checkpoint mount (its box's `storage.models`, as THAT box
    sees it: the recipe's checkpoints are fetched into it in the Hugging Face layout node_env names) and the four
    labels every container the fleet starts carries (box_setup.labels: fleet id, box id, role node, its server), so
    reconcile-by-label removes it once the server leaves the fleet. Its launch is `node_env`'s, a second file.
    ValueError for a server that is not a one-box recipe server, or a name compose cannot take."""
    from vllm_lb import box_setup
    cluster = fleet.servers.get(name)
    if cluster is None or cluster.recipe is None or cluster.control != "local":
        raise ValueError(f"{fleet.source}: server {name!r} is no one-box recipe server — a declared local node is "
                         f"applied by its own host (node_applier.py) from its own server file")
    if not _COMPOSE_NAME.fullmatch(name):
        raise ValueError(f"{fleet.source}: server {name!r}: a recipe node is the compose project {NODE_PREFIX}<name>, "
                         f"and compose takes lowercase letters, digits, - and _ only")
    box = cluster.boxes[0]
    host, port = _address(cluster.url)
    labels = box_setup.labels(fleet_id, box_id, "node", name)
    return [f"EDGE_NODE_PROJECT={NODE_PREFIX}{name}", f"EDGE_NODE_NAME={NODE_PREFIX}{name}",
            f"EDGE_NODE_NETWORK={NODE_PREFIX}{name}", f"EDGE_NODE_PUBLISH={host}:{port}",
            "EDGE_NODE_PUBLISH_PRIVATE=yes", f"EDGE_MODELS_DIR={box.storage.models}",
            f"EDGE_NODE_LABEL_FLEET={labels[box_setup.LABEL_FLEET]}", f"EDGE_NODE_LABEL_BOX={labels[box_setup.LABEL_BOX]}",
            f"EDGE_NODE_LABEL_SERVER={labels[box_setup.LABEL_SERVER]}",
            *(f"EDGE_NODE_{g.upper()}_GID={box.gpu_groups[g]}" for g in _runtime_groups(box))]


def _runtime_groups(box: Box) -> tuple[str, ...]:
    """The host groups `box`'s serving cards' runtime attaches them through (RUNTIME_GROUPS)."""
    return tuple(dict.fromkeys(g for c in box.serving_cards for g in RUNTIME_GROUPS[c.type.gpu_runtime.value]))


USAGE = ("usage: python -m vllm_lb.fleet node-env <fleet file> <server> [<intent.json>]\n"
         "       python -m vllm_lb.fleet migrate [--plain] <fleet file of an older shape>\n"
         "       python -m vllm_lb.fleet check <fleet file>")


def _intent(path: str) -> Any:
    """The overrides an intent file holds: one JSON object of launch keys — or ValueError naming the file."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{Path(path).name}: not a readable JSON intent: {exc}") from None


def main(argv: list[str]) -> int:
    """`node-env <fleet file> <cluster> [<intent.json>]`: print `node_env`'s lines — the intent's overrides applied
    when one is named, so the host's applier needs nothing but this image. `migrate <file>`: print a file written
    before load balancers in today's shape. `check <file>`: validate a fleet file as the boot would, booting nothing.
    64 (EX_USAGE) for anything else, 78 (EX_CONFIG) — one line naming the value on stderr, nothing on stdout — for a
    fleet or an intent that refuses."""
    if argv[:1] == ["migrate"] and len(argv) in (2, 3):
        # A fleet file of an older shape, rewritten (fleet_migrate.py: step 1 servers/load balancers where it states
        # clusters/backends, then step 2 box groups): printed, never written. Its comments are kept (the text is
        # edited); `--plain` re-emits it without them. 3: printed, and the loader will refuse it until the servers named
        # on stderr state `protocols` and every REQUIRED line is filled.
        from vllm_lb import fleet_migrate
        plain, path = argv[1] == fleet_migrate.PLAIN, Path(argv[-1])
        if len(argv) == 3 and not plain:
            print(USAGE, file=sys.stderr)
            return 64
        try:
            text = yamlfile.read_text(path)
            done = fleet_migrate.reemit(text, path.name) if plain else fleet_migrate.run(text, path.name)
        except (OSError, ValueError) as exc:
            print(f"fleet: refused: {exc}", file=sys.stderr)
            return 78
        print(done.text, end="")
        for key in done.ported:
            print(f"fleet: stated {key}: none — every load balancer states its own endpoint since 2026-12-04; set a "
                  f"port inside lb/.env LB_ENDPOINT_PORTS (or on the board) to give it one", file=sys.stderr)
        for key in done.dropped:
            if key in RETIRED_FLEET_KEYS:          # a top-level block (step 5): the boot's own words, said once
                why, since = RETIRED_FLEET_KEYS[key]
                print(f"fleet: dropped {key}: retired ({since}) — {why.split(' — delete the')[0]}", file=sys.stderr)
                continue
            print(f"fleet: dropped {key}: retired (2026-12-03) — {RUN_AT_BOOT_RETIRED.split('; ' + MIGRATE)[0]}",
                  file=sys.stderr)
        if done.needs_protocols:
            print(f"fleet: migrated, but the loader will refuse it until {', '.join(done.needs_protocols)} state "
                  f"`protocols` (the API families each one's image answers: the marked line under each) — add them, "
                  f"then run `python -m vllm_lb.fleet check <file>`", file=sys.stderr)
        if done.required:
            print(f"fleet: migrated, but the loader will refuse it until these are stated (each a REQUIRED line where "
                  f"it goes{'' if not plain else ' — --plain prints no comment, so add them by hand'}): "
                  f"{', '.join(done.required)} — then run `python -m vllm_lb.fleet check <file>`", file=sys.stderr)
        return fleet_migrate.NEEDS_PROTOCOLS if done.needs_protocols or done.required else 0
    if argv[:1] == ["check"] and len(argv) == 2:
        # THE BOOT'S VALIDATION WITHOUT A BOOT: the loader and the Config's own reading of it (config.topology_of),
        # so a deploy runs it against the file it is about to restart onto — in the gateway's image, with its env.
        from vllm_lb.config import topology_of
        try:
            fleet = load_fleet(argv[1])
            topology_of(fleet)
        except (OSError, ValueError) as exc:
            print(f"fleet: refused: {exc}", file=sys.stderr)
            return 78
        servers = (*fleet.servers, *(b.name for b in fleet.backends.values()))
        counted = [(len(fleet.boxes), "box", "boxes", ""), (len(servers), "server", "servers", servers),
                   (len(fleet.load_balancers), "load balancer", "load balancers", fleet.load_balancers)]
        print(f"fleet: ok: {Path(argv[1]).name}: " + ", ".join(
            f"{n} {one if n == 1 else more}" + (f" ({', '.join(names)})" if names else "")
            for n, one, more, names in counted))
        return 0
    if len(argv) not in (3, 4) or argv[0] != "node-env":
        print(USAGE, file=sys.stderr)
        return 64
    try:
        lines = node_env(load_fleet(argv[1]), argv[2], _intent(argv[3]) if len(argv) == 4 else None)
    except ValueError as exc:
        print(f"fleet: refused: {exc}", file=sys.stderr)
        return 78
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    # ONE COPY OF THIS MODULE: run as `python -m vllm_lb.fleet`, this file is `__main__`, and whatever imports
    # `vllm_lb.fleet` back gets a SECOND copy whose classes are not this one's — an `isinstance` across the two is
    # False. The CLI runs the imported module's main, so every object is built by the one copy the rest of the LB uses.
    from vllm_lb import fleet as _fleet
    sys.exit(_fleet.main(sys.argv[1:]))
