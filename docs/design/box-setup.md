# Box setup, box identity and reconcile-by-label (S20)

Code: `lb/vllm_lb/box_setup.py` (the gateway's side), `lb/cluster/box-setup` (the script it sends over ssh),
`lb/vllm_lb/hardware/runtimes.py` (how a GPU runtime is judged present). Tests: `lb/tests/test_box_setup.py`.

## Adding a box

One hand-written entry in the fleet file (the topology is written by hand, never detected — box-groups.md):

```yaml
boxes:
  box-c:
    hostname: box-c-host          # as its hardware sender reports it
    platform: linux/arm64
    ssh: operator@192.0.2.12      # how the gateway reaches it; its host key must already be in known_hosts
    cards:
      - {index: 0, type: gb10, serves: true}
```

The gateway's key and known_hosts are the ones its ssh servers already use (`LB_SERVER_SSH_KEY`,
`LB_SERVER_KNOWN_HOSTS`). A box without `ssh` (the gateway's own host, a box only observed) is `unmanaged`: nothing is
set up on it over ssh.

## What first contact does

On boot, after a live fleet swap, and again every 5 min (30 s while a step fails), each box with an `ssh` gets one
`box-setup probe`, and the gateway reports each step in `/lb/status` `box_setup.boxes.<box>.steps`:

| step | passes when | gates a rank start |
|---|---|---|
| ssh | the connection answers | yes |
| docker | a docker daemon answers | yes |
| gpu_runtime | each card's accelerator runtime is there (`nvidia`: docker lists an `nvidia` runtime; `rocm`: /dev/kfd and /dev/dri) | yes |
| storage | `boxes.<b>.storage` dirs exist as the box sees them | no |
| identity | `~/.catflops/box.json` is this fleet's and this box's (written on first contact) | yes |
| telemetry | the gateway hears the box's hardware sender | no |
| reconcile | our fleet's unwanted containers there are removed | no |

Box setup installs nothing — no package, no toolkit, no directory. A failed step names its fix. A Start of an ssh
server whose box has not passed the gating steps over its current connection is refused (409 `server_blocked`), naming
the box and the step; a join or a live swap is not (a swap may add a box and its server together).

## Identity

- Fleet id: 16 random hex, made once, `lb/state/boxes/fleet.json`.
- Box id: 16 random hex, made on first contact, written on the box as `~/.catflops/box.json`
  (`{"fleet": "<id>", "box": "<id>"}`) and recorded with the connection in `lb/state/boxes/known/<box>.json`.
- `ssh` changed in the fleet file: the identity there decides. Same box id → same box (the new connection is recorded,
  reconcile runs). Another id → refused: "this host is <id>, the fleet file's box <name> is <id>". No identity where
  one was given → refused (another machine answers at that address; remove `known/<box>.json` to set it up as new).
  Another fleet's identity → refused, left in place.
- tp-rank checks the identity file says the fleet and box id it is sent before it labels a rank.

## Labels

Every container the fleet starts on a box carries `catflops.fleet`, `catflops.box`, `catflops.role`
(`rank | node | telemetry | fetch | build`) and `catflops.server` where it serves one (`box_setup.labels`).

| role | started by | labelled today |
|---|---|---|
| rank | tp-rank (`up`), over ssh | yes |
| node | the host's node applier (compose) | not yet — it never touches a box over ssh; carries no fleet label, so reconcile never touches it |
| telemetry | lb/hw_sender compose, by hand | not yet — same |
| fetch, build | provisioning (S14/S15) | when those land: they take `box_setup.labels` |

S9's `lb.cluster.server` is folded into `catflops.server` and is neither written nor read: a rank carrying only it is
an unlabelled rank (`cluster.owned_rank`). The first deploy restarts every server, which relabels its ranks.

## Reconcile by label

On every (re)connect: `docker ps -a --filter label=catflops.fleet=<our id>` on the box, and each container
`box_setup.unwanted` names is removed — a box id that is not this box's, a role not in `ROLES`, a server not in the
fleet file / not on this box / of a control that runs no such role. Containers without our fleet label (another
fleet's, the operator's, a rank from before the labels) are never listed, inspected or removed; box-setup re-reads the
label on the box before each `docker rm -f`.

## A box removed from the fleet file

Its record moves to `lb/state/boxes/teardown/<box>.json` (last connection, box id). The gateway then runs
`box-setup teardown` over that connection. It reads that host's identity first: if the address now reaches another box
(of this fleet or another), the teardown is refused naming both and stays pending — nothing removed. Otherwise every
container labelled with our fleet id AND that box's id goes, and the identity file if it names that box. (Containers
labelled for a box the fleet no longer has, sitting on another box, are removed by that box's reconcile.) Unreachable → `/lb/status` `box_setup.teardown.<box>` shows the error, retried every 30 s until
reached. A box put back under its old name before that is set up again instead.
