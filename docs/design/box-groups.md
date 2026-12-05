# Box groups: the topology, written by hand

The fleet file says what the fleet IS. Since 2026-12-03 that includes its topology: which boxes are connected
together, how, and which box the gateway runs on. Nothing detects it. The operator, 2026-12-03: "boxes and clusters
and fleet still has to be defined on yml file side … it can't be automated since each cluster is different".

## The keys

```yaml
gateway: {box: box-c}                 # the box the load balancers run on; its group is the board's root
memory_free: {ram_gib: 5, vram_gib: 0.5}   # GiB every box keeps free, never in a server's pool
boxes:
  box-a:
    interconnect: 198.51.100.1        # its address on its group's link (only in a group of two or more)
    api_address: 192.0.2.10           # where the gateway dials a server headed here
    storage: {models: /srv/models, images: /srv/images}   # OPTIONAL: the stores as THIS box sees them
    cards: [{index: 0, type: gb10, serves: true}]
  box-c:
    cards: []                         # a box with no GPU at all
box_groups:
  pair:
    boxes: [box-a, box-b]             # head first
    link: roce                        # roce | ethernet: checked against the serving cards' type `links`
    iface: bond0
    roce: {hcas: [mlx5_0, mlx5_1], gid_index: 3}   # required for link roce, refused otherwise
    ram_usable_fraction: 0.98
    api_port: 8100                    # one per group
  box-c: {boxes: [box-c], memory_free: {ram_gib: 20, vram_gib: 0.5}}   # a group's own wins for its boxes
servers:
  pair: {control: ssh, boxes: [box-a, box-b], kv_offload: {box-b: {dir: …, mount: …, disk: box-a}}, …}
```

| rule | why |
|---|---|
| Every box is in exactly one group, and a server's boxes lie in one group. | A server's link is its group's. A server across two groups would have no one link. |
| A box's **shared pool** is its memory less `memory_free` (the group's where it states one): a unified box's RAM (its card type's `memory_gb`; an APU whose type states none gives `boxes.<b>.ram_gib`) less `ram_gib`, a one-card discrete box's VRAM less `vram_gib`. A server starts beside others while the stated needs sum within it. `boxes.<b>.gpu_ram_max_gib` is refused at load (retired 2026-12-05). | One rule for every box (operator 2026-12-05): a GB10 at 128 GB = 119.21 GiB keeps 5 free → 114.21 GiB. Hand-set per-box caps went stale (95/97 GiB). |
| `link`, `iface`, `roce` and `ram_usable_fraction` belong to the group. A server that still states one is refused, naming `migrate`. | They are facts of the cabling. Stated per server, two servers on the same boxes could disagree. |
| `link` must be one the serving cards' type has run over (`hardware/types/<type>.yml` `links`, sourced). | A GB10 pair has run over RoCE only (its type's source). An `ethernet` on it is a claim nobody measured. |
| An ssh server's URL is `http://<head box api_address>:<group api_port>`. A `url` on an ssh server is refused. | One home for each value. The head's address belongs to the box, the port to the group. |
| One `api_port` per group: every ssh server of a group is in the run (each with its loop and view) over ONE backend at that address, owned by the one that holds the boxes (`cluster_run._own_addresses`, `hub.head_of`). One is up at a time: a sibling holding the boxes blocks the other's Start, naming it. | The gateway holds one backend per address, and one rank container per box. An off sibling never reads the holder's engine as its own head, never downs its ranks (they carry the holder's label). |
| `kv_offload` is the server's own, keyed by box: `servers.<n>.kv_offload.<box>`. | A disk tier belongs to one server on one box. A box may write over NFS to another box's disk (`disk`). |
| `storage` is parsed and validated (absolute or `~` paths). A recipe server's image is built once on its head, kept as an archive at its standard path in the head's images store, and sent from there into each other box's docker (docs/design/recipes.md). | Images are per box: every box runs its own docker copy, judged by id. Models are one shared store: two boxes on one drive see one checkpoint, never fetched twice. A declared server's checkpoints stay `checkpoints` + `MODELS_SEARCH_DIRS`. |
| The RoCE ports moved from env to the group. `CLUSTER_IB_HCA` and `CLUSTER_IB_GID_INDEX` in `lb/.env` are refused at boot (`config.RETIRED_KEYS`). | A fact of the boxes joined, so it is YAML (what the fleet is), never env (how it is wired). tp-rank still receives them as env, from the group. |

## Migration

```sh
docker run --rm -v "$PWD/lb":/app -w /app fleet-lb:dev python -m vllm_lb.fleet migrate fleet/fleet.yml > fleet/fleet.new.yml
```

One run rewrites any older file. It goes through `clusters`/`backends` → `servers`/`load_balancers` if needed, then
`ranks` → `box_groups` + `boxes`. It edits lines in place, so comments are kept, and then reads the result back
against its own plan.

- Each group is the union of the boxes its servers share, named after its first server. Every other box gets a
  one-box group named after itself.
- `link`, `iface` and `ram_usable_fraction` move from the servers to their group. When two servers disagree, the
  run is refused, naming both.
- Each rank's `interconnect` moves to its box.
- An ssh server's `url` splits into the head box's `api_address` and the group's `api_port`.
- `kv_offload` moves from each rank to the server, keyed by box.
- Some values it cannot derive: the gateway's box, the RoCE ports (they live in env, which `migrate` never
  reads), and a missing link, iface or interconnect. Each is written as a line marked
  `# REQUIRED before this file loads — …`. The command exits 3 while any of those lines remain, and the loader
  refuses the file until they are filled in.
- A file without `box_groups` is refused, naming `migrate`. So is a server that still has `ranks`.
