"""A FLEET FILE OF AN OLDER SHAPE, REWRITTEN — `python -m vllm_lb.fleet migrate <file>`
(docs/design/load-balancers.md §4, Migration; docs/design/box-groups.md, Migration).

FIVE STEPS, the shape DETECTED (never a version number), run in order in one command (1 to 5):

  1. only where the file states `clusters:` / `backends:` (before 2026-12-02): servers and load balancers (below)
  2. on its output, or on a file of the 2026-12-02 shape (servers that state `ranks`, no `box_groups:`): BOX GROUPS
     (2026-12-03, `rewrite_groups`) — every server's `ranks` become `boxes: [...]` (each rank's interconnect moves to
     its box, its kv_offload to `servers.<name>.kv_offload.<box>`); the boxes servers share are ONE group, named after
     the first server across them, every other box a one-box group of its own name; an ssh server's iface, link and
     ram_usable_fraction move to its group (servers that disagree are refused, naming both), its url's port becomes the
     group's api_port and its host the head box's api_address. What the file cannot say — the gateway's box, a roce
     group's RoCE ports (lb/.env CLUSTER_IB_HCA / CLUSTER_IB_GID_INDEX: env, which this never reads) — is a marked
     REQUIRED comment where the line goes, named on stderr, and the command exits 3.
  3. on that output, or on a file already in box groups: RETIRED SERVER KEYS DROPPED (2026-12-03, `drop_retired`) —
     `run_at_boot` goes from every server (every launchable server is in the run; only a stored wish starts one), its
     trailing comment kept on a line of its own, each key dropped named on stderr.
  4. every load balancer states its `port` (2026-12-04, `state_ports`): `port: none` where a file states none.
  5. RETIRED TOP-LEVEL BLOCKS DROPPED (2026-12-05, `drop_top`): `panel:` (the panel's default style — the look is the
     gateway's Appearance now, runtime state, fleet.RETIRED_FLEET_KEYS) goes, its lines and only its lines; the
     operator's lines around it stay byte for byte; named on stderr.

STEP 1:

Until 2026-12-02 a fleet stated `clusters:` (one of a task's saying `default: true`) and `backends:` (the classic
servers, a box each). It now states `servers:` — every engine, each attached to a load balancer — and
`load_balancers:`, its routes. The gateway REFUSES the old shape at boot (fleet.RETIRED_FLEET_KEYS) and never reads
it; this prints the same deployment in the new one, for the operator to review and put in place. Nothing is written.

What it prints routes exactly as the old file did:

  load_balancers   ONE per task, named by the task, `default: true`, whose `loose` is one entry — the task's default
                   cluster and (chat) the classic servers, walked as one, as they always stood beside each other
  servers          every cluster under its own name with `load_balancer: <its task>`, its `default` flag gone; every
                   classic server as `<box>-classic` with `control: broker`

THE OPERATOR'S FILE IS EDITED, NOT RE-EMITTED (`rewrite`): a fleet file carries its deployment's history in comments
(dates, reasons, measured figures), and PyYAML — the one YAML reader this image has — drops every one on a dump. So
the old text is changed LINE BY LINE where the shape changed and nowhere else: `clusters:` becomes `servers:`, each
server gains its `load_balancer:` line, a `default:` line goes (its comment stays), the `backends:` block becomes
classic servers at the end of `servers:` (its comments above them), and `load_balancers:` follows. Every other line
is byte for byte the operator's. What comes out is then READ BACK and must be the very document the structural
migration (`_plan`) builds — or nothing is printed. A file whose `clusters:` is written in flow style has no lines to
edit: refused naming `migrate --plain`, which prints the document re-emitted (`reemit`: every key and value, no
comment) — the operator's choice, never this command's.

WHAT THE LOADER WILL STILL REFUSE IS SAID: a one-host server (control local, none) must state `protocols` — a fact of
ITS image, which no migration can know — so each one gets a marked comment line where the key goes, is named on
stderr, and the command exits 3 instead of 0. `python -m vllm_lb.fleet check <file>` is the loader's word on the
result.

It reads the file's STRUCTURE and the model library's tasks only — never the deployment's env — so it runs anywhere
the image does.
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass

import yaml

from vllm_lb import protocols, yamlfile
from vllm_lb.catalog import CHAT, library_tasks
from vllm_lb.fleet import ATTACH, BROKER, CONTROLS

OLD_KEYS = ("clusters", "backends")
HEADER = ("# Rewritten by `python -m vllm_lb.fleet migrate` from {source}: the same deployment, stated as servers and\n"
          "# load balancers (lb/fleet.example.yml documents every key). Review it, then put it in place of the old file.\n\n")


#: `migrate`'s exit status when it printed a file the loader will still refuse (servers that must state `protocols`,
#: REQUIRED lines it cannot fill).
NEEDS_PROTOCOLS = 3
PLAIN = "--plain"


@dataclass(frozen=True)
class Rewritten:
    """`rewrite`'s answer: the new file's `text`, and the servers that must still state `protocols` before the
    loader takes it."""

    text: str
    needs_protocols: tuple[str, ...]
    #: The values step 2 could not derive (`gateway.box`, `box_groups.<g>.roce`, …): a REQUIRED line marks each.
    required: tuple[str, ...] = ()
    #: The keys steps 3 and 5 dropped (`servers.<name>.run_at_boot`, `panel`), each named on stderr.
    dropped: tuple[str, ...] = ()
    #: The `load_balancers.<name>.port` keys step 4 stated as `none`, each named on stderr.
    ported: tuple[str, ...] = ()


def _plan(text: str, source: str) -> tuple[dict, dict, list, dict]:
    """(the new document, each cluster's task, the classic servers as (name, box, url), the load balancers) the old
    `text` amounts to — or ValueError naming `source` and why."""
    raw = yamlfile.parse(text, source)
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: a fleet file is a mapping, got {type(raw).__name__}")
    if "servers" in raw or "load_balancers" in raw:
        raise ValueError(f"{source} already states servers / load_balancers: there is nothing to migrate")
    clusters, backends = raw.get("clusters"), raw.get("backends")
    if not isinstance(clusters, dict) or not isinstance(backends, dict):
        raise ValueError(f"{source}: clusters and backends must each be a mapping (the fleet file's shape before "
                         f"load balancers), got {type(clusters).__name__} and {type(backends).__name__}")
    known = library_tasks()
    servers: dict = {}
    tasks: dict[str, str] = {}
    for name, c in clusters.items():
        if not isinstance(c, dict):
            raise ValueError(f"{source}: clusters.{name} must be a mapping")
        # ITS TASK is its declared model's (the library's); a cluster whose Start names its model (no `model`) is chat.
        model = c.get("model")
        row = model.split("@", 1)[0] if isinstance(model, str) else None
        if row is not None and row not in known:
            raise ValueError(f"{source}: clusters.{name}.model {model!r} is no model of the library "
                             f"(library/models.json): its task — which load balancer it belongs to — is unknown")
        tasks[name] = known[row] if row is not None else CHAT
        servers[name] = {ATTACH: tasks[name], **{k: copy.deepcopy(v) for k, v in c.items() if k != "default"}}
    classic = []
    for box, b in backends.items():
        if not isinstance(b, dict) or "url" not in b:
            raise ValueError(f"{source}: backends.{box} must be {{url: <url>}}")
        name = f"{box}-classic"
        if name in servers:
            raise ValueError(f"{source}: a cluster is already called {name}, the name backends.{box} would take")
        servers[name] = {ATTACH: CHAT, "control": BROKER, "url": b["url"], "ranks": [{"box": box}]}
        classic.append(name)
    load_balancers: dict = {}
    for task in dict.fromkeys([*tasks.values(), *([CHAT] if classic else [])]):
        group = [n for n, t in tasks.items() if t == task]
        said = [n for n in group if clusters[n].get("default") is True]
        if len(said) > 1 or (len(group) > 1 and not said):
            raise ValueError(f"{source}: the {task} clusters ({', '.join(group)}) name "
                             f"{'none' if not said else ', '.join(said)} as their default; the old shape said "
                             f"`default: true` on exactly one")
        beside = [*(said or group), *(classic if task == CHAT else [])]
        load_balancers[task] = {"task": task, "default": True, "names": [],
                                "loose": [beside] if len(beside) > 1 else beside}
    out = {k: copy.deepcopy(v) for k, v in raw.items() if k not in (*OLD_KEYS, "checkpoints")}
    out["load_balancers"], out["servers"] = load_balancers, servers
    if "checkpoints" in raw:
        out["checkpoints"] = copy.deepcopy(raw["checkpoints"])
    return out, tasks, [(n, servers[n]["ranks"][0]["box"], servers[n]["url"]) for n in classic], load_balancers


def _old(raw) -> bool:
    """Is `raw` the pre-2026-12-02 shape (step 1's)?"""
    return isinstance(raw, dict) and any(k in raw for k in OLD_KEYS)


def reemit(text: str, source: str) -> Rewritten:
    """`migrate --plain`: the new document RE-EMITTED — every key and value, no comment; what step 2 cannot derive is
    named (`required`), never written."""
    raw = yamlfile.parse(text, source)
    doc = _plan(text, source)[0] if _old(raw) else raw
    if _grouped(doc) and not _retired_on(doc) and not _portless(doc) and not _top_retired(doc):
        _group_plan(doc, source)                         # refuses: already in box groups, nothing to migrate
    grouped = None if _grouped(doc) else _group_plan(doc, source)
    doc = copy.deepcopy(grouped.doc if grouped else doc)
    dropped = tuple(_retired_on(doc)) + tuple(_top_retired(doc))
    for k in DROPPED_TOP:
        doc.pop(k, None)
    for c in doc["servers"].values():
        for k in DROPPED:
            if isinstance(c, dict):
                c.pop(k, None)
    ported = tuple(_portless(doc))
    for name in doc.get("load_balancers") or {}:
        if isinstance(doc["load_balancers"][name], dict):
            doc["load_balancers"][name].setdefault("port", NO_PORT)
    return Rewritten(HEADER.format(source=source) + _dump(doc), _needs_protocols(doc["servers"]),
                     tuple(r.key for r in grouped.required) if grouped else (), dropped, ported)


def _needs_protocols(servers: dict) -> tuple[str, ...]:
    """The servers of the new document the loader will refuse until they state `protocols` (fleet.CONTROLS)."""
    return tuple(n for n, c in servers.items()
                 if (control := CONTROLS.get(c.get("control"))) is not None and control.protocols == "required"
                 and "protocols" not in c)


def _last_line(node) -> int:
    """The last line holding content of `node` — a block collection's end mark is the NEXT token's, past any comment
    and blank line after it, so it is its last child's."""
    if isinstance(node, yaml.CollectionNode) and not node.flow_style and node.value:
        last = node.value[-1]
        return _last_line(last[1] if isinstance(node, yaml.MappingNode) else last)
    end = node.end_mark
    return end.line - 1 if end.column == 0 and end.line > node.start_mark.line else end.line


def _scalar(value) -> str:
    """`value` as a YAML scalar on one line: plain where it reads back as itself, quoted otherwise."""
    said = str(value)
    return said if isinstance(value, str) and yaml.safe_load(f"k: {said}") == {"k": value} else json.dumps(value)


def _flow(value) -> str:
    """A list (of names, of lists of names) in flow style on one line."""
    return yaml.safe_dump(value, default_flow_style=True, width=10**6, sort_keys=False).strip()


def rewrite(text: str, source: str) -> Rewritten:
    """The old fleet `text` EDITED into the new shape, its comments kept (module docstring) — or ValueError naming
    `source` and why, among them a file with no lines to edit (flow style), naming `migrate --plain`."""
    out, tasks, classic, load_balancers = _plan(text, source)
    cannot = (f"{source}: cannot be edited line by line keeping its comments ({{why}}); `python -m vllm_lb.fleet "
              f"migrate {PLAIN} <file>` prints it re-emitted instead — every key and value, no comment")
    top = {k.value: (k, v) for k, v in yaml.compose(text, Loader=yaml.SafeLoader).value}
    key, clusters = top["clusters"]
    lines = text.split("\n")
    if not isinstance(clusters, yaml.MappingNode) or clusters.flow_style or not clusters.value \
            or not lines[key.start_mark.line].startswith("clusters:"):
        raise ValueError(cannot.format(why="`clusters:` is not a block mapping with at least one cluster"))
    edits: dict[int, list[str] | None] = {}                  # line → what replaces it (None: removed)
    after: dict[int, list[str]] = {}                         # line → lines inserted after it
    edits[key.start_mark.line] = ["servers:" + lines[key.start_mark.line][len("clusters:"):]]
    needs = _needs_protocols(out["servers"])
    indent = name_indent = ""
    for name_node, body in clusters.value:
        name = name_node.value
        if not isinstance(body, yaml.MappingNode) or body.flow_style or not body.value \
                or body.value[0][0].start_mark.line == name_node.start_mark.line:
            raise ValueError(cannot.format(why=f"clusters.{name} is not a block mapping"))
        name_indent, indent = " " * name_node.start_mark.column, " " * body.value[0][0].start_mark.column
        added = [f"{indent}{ATTACH}: {tasks[name]}"]
        if name in needs:
            added.append(f"{indent}# REQUIRED before this file loads — protocols: [{', '.join(protocols.OF_TASK[tasks[name]])}] "
                         f"(the API families this server's image answers; keep only those it does)")
        after[name_node.start_mark.line] = added
        for k, v in body.value:
            if k.value != "default":
                continue
            at = k.start_mark.line
            if not isinstance(v, yaml.ScalarNode) or v.end_mark.line != at or lines[at][:k.start_mark.column].strip():
                raise ValueError(cannot.format(why=f"clusters.{name}.default does not stand on a line of its own"))
            said = lines[at][v.end_mark.column:].strip()
            edits[at] = [f"{indent}{said}"] if said.startswith("#") else None
    # THE CLASSIC SERVERS, at the end of `servers:`, under the comments their `backends:` block carried
    kept: list[str] = []
    back_key, backends = top["backends"]
    for at in range(back_key.start_mark.line, _last_line(backends) + 1):
        said = lines[at][lines[at].index("#"):] if "#" in lines[at] else ""
        if at == back_key.start_mark.line and not lines[at].startswith("backends:"):
            raise ValueError(cannot.format(why="`backends:` does not start a line"))
        if said and re.search(r"(^|\s)#", lines[at]):
            kept.append(f"{name_indent}{said}")
        edits[at] = None
    tail = list(kept)
    for name, box, url in classic:
        tail += [f"{name_indent}{name}:", f"{indent}{ATTACH}: {CHAT}", f"{indent}control: {BROKER}",
                 f"{indent}url: {_scalar(url)}", f"{indent}ranks:", f"{indent}  - {{box: {_scalar(box)}}}"]
    tail += ["", "load_balancers:"]
    for name, lb in load_balancers.items():
        tail += [f"{name_indent}{name}:", f"{indent}task: {lb['task']}", f"{indent}default: true",
                 f"{indent}names: []", f"{indent}loose: {_flow(lb['loose'])}"]
    end = _last_line(clusters)
    after[end] = after.get(end, []) + tail
    new: list[str] = []
    for at, line in enumerate(lines):
        new += [line] if at not in edits else (edits[at] or [])
        new += after.get(at, [])
    result = HEADER.format(source=source) + "\n".join(new)
    # READ BACK: what was edited is the very document the structural migration builds, or nothing is printed.
    if yamlfile.parse(result, source) != out:
        raise ValueError(cannot.format(why="the edited text does not read back as the migrated document"))
    return Rewritten(result, needs)


def migrate(text: str, source: str) -> str:
    """The fleet document `text` (an older shape) as today's shape's text, comments kept — both steps (`run`) — or
    ValueError naming `source` and why. REQUIRED lines may remain (`run(...).required`)."""
    return run(text, source).text


def run(text: str, source: str) -> Rewritten:
    """EVERY STEP `text` needs (module docstring): step 1 where the file is of the pre-2026-12-02 shape, step 2 on what
    that printed (or on the file itself) unless it is already in box groups, then step 3 — or ValueError naming
    `source` and why, among them a file no step changes ("nothing to migrate", step 2's words)."""
    raw = yamlfile.parse(text, source)
    first = rewrite(text, source) if _old(raw) else None
    text = first.text if first else text
    now = yamlfile.parse(text, source)
    grouped = _grouped(now)
    if grouped and not _retired_on(now) and not _portless(now) and not _top_retired(now):
        rewrite_groups(text, source)                     # refuses: already in box groups, nothing to migrate
    second = None if grouped else rewrite_groups(text, source)
    text = second.text if second else text
    third, dropped = drop_retired(text, source)
    fourth, ported = state_ports(third, source)
    fifth, gone = drop_top(fourth, source)
    return Rewritten(fifth, first.needs_protocols if first else _needs_protocols(
        yamlfile.parse(fifth, source)["servers"]), second.required if second else (), dropped + gone, ported)


def _grouped(raw) -> bool:
    """Is `raw` already in box groups — `box_groups:` and no server still stating `ranks` (step 2 refuses the half)?"""
    servers = raw.get("servers") if isinstance(raw, dict) else None
    return (isinstance(raw, dict) and "box_groups" in raw and isinstance(servers, dict)
            and not any(isinstance(c, dict) and "ranks" in c for c in servers.values()))


# ── step 3: retired server keys (2026-12-03) ─────────────────────────────────────────────────────────────────────────

#: The server keys step 3 drops: retired with nothing to move them to (fleet.RETIRED_CLUSTER_KEYS says why).
DROPPED = ("run_at_boot",)


def _retired_on(raw) -> list[str]:
    """`servers.<name>.<key>` for every DROPPED key a server of `raw` states, in the file's order."""
    servers = raw.get("servers") if isinstance(raw, dict) else None
    return [f"servers.{n}.{k}" for n, c in (servers.items() if isinstance(servers, dict) else ())
            if isinstance(c, dict) for k in DROPPED if k in c]


def drop_retired(text: str, source: str) -> tuple[str, tuple[str, ...]]:
    """Step 3: `text` with every DROPPED server key removed, line by line — a block mapping's key line goes, its
    trailing comment kept as a line of its own (the deployment's history); in a one-line flow mapping only the key's
    span goes — then READ BACK: it must be the document with exactly those keys gone, or ValueError naming
    `migrate --plain`. Returns the text and the keys dropped."""
    raw = yamlfile.parse(text, source)
    dropped = _retired_on(raw)
    if not dropped:
        return text, ()
    cannot = (f"{source}: cannot be edited line by line keeping its comments ({{why}}); `python -m vllm_lb.fleet "
              f"migrate {PLAIN} <file>` prints it re-emitted instead — every key and value, no comment")
    top = {k.value: (k, v) for k, v in yaml.compose(text, Loader=yaml.SafeLoader).value}
    _, servers_node = top["servers"]
    lines = text.split("\n")
    edits: dict[int, list[str] | None] = {}
    for name_node, body in servers_node.value:
        if not isinstance(body, yaml.MappingNode):
            continue
        for k, v in body.value:
            if k.value not in DROPPED:
                continue
            at = k.start_mark.line
            if not isinstance(v, yaml.ScalarNode) or v.end_mark.line != at:
                raise ValueError(cannot.format(why=f"servers.{name_node.value}.{k.value} does not stand on one line"))
            if body.flow_style:
                if body.start_mark.line != body.end_mark.line:
                    raise ValueError(cannot.format(why=f"servers.{name_node.value} is a flow mapping over several lines"))
                line = edits.get(at, [lines[at]])[0]
                span = re.compile(rf",?\s*{re.escape(k.value)}\s*:\s*[^,}}]+")
                edits[at] = [span.sub("", line, count=1).replace("{, ", "{")]
                continue
            note = _comment(lines[at], v.end_mark.column)
            edits[at] = [" " * k.start_mark.column + note] if note else None
    new: list[str] = []
    for at, line in enumerate(lines):
        new += [line] if at not in edits else (edits[at] or [])
    result = "\n".join(new)
    want = copy.deepcopy(raw)
    for c in want["servers"].values():
        for k in DROPPED:
            if isinstance(c, dict):
                c.pop(k, None)
    if yamlfile.parse(result, source) != want:
        raise ValueError(cannot.format(why="the edited text does not read back as the migrated document"))
    return result, tuple(dropped)


# ── step 5: retired top-level blocks (2026-12-05) ────────────────────────────────────────────────────────────────

#: The top-level keys step 5 drops: retired with nothing in the fleet file to move them to (fleet.RETIRED_FLEET_KEYS
#: says why). `panel` held the panel's default style; the look is the gateway's Appearance (appearance.py) now.
DROPPED_TOP = ("panel",)


def _top_retired(raw) -> list[str]:
    """Every DROPPED_TOP key `raw` states, in the file's order."""
    return [k for k in (raw if isinstance(raw, dict) else ()) if k in DROPPED_TOP]


def drop_top(text: str, source: str) -> tuple[str, tuple[str, ...]]:
    """Step 5: `text` without each DROPPED_TOP block — its key line through the last line of its value (a comment
    inside the block goes with it: it described the retired key), every other line the operator's, byte for byte —
    then READ BACK: it must be the document with exactly those keys gone, or ValueError naming `migrate --plain`.
    Returns the text and the keys dropped."""
    raw = yamlfile.parse(text, source)
    dropped = _top_retired(raw)
    if not dropped:
        return text, ()
    cannot = (f"{source}: cannot be edited line by line keeping its comments ({{why}}); `python -m vllm_lb.fleet "
              f"migrate {PLAIN} <file>` prints it re-emitted instead — every key and value, no comment")
    lines = text.split("\n")
    gone: set[int] = set()
    for k, v in yaml.compose(text, Loader=yaml.SafeLoader).value:
        if k.value not in DROPPED_TOP:
            continue
        if k.start_mark.column != 0:
            raise ValueError(cannot.format(why=f"`{k.value}:` does not start its line"))
        # a block value ends at the start of the next line (column 0); a flow or scalar value on its last line
        last = v.end_mark.line - 1 if v.end_mark.column == 0 else v.end_mark.line
        gone.update(range(k.start_mark.line, last + 1))
    result = "\n".join(line for at, line in enumerate(lines) if at not in gone)
    want = {k: v for k, v in raw.items() if k not in DROPPED_TOP}
    if yamlfile.parse(result, source) != want:
        raise ValueError(cannot.format(why="the edited text does not read back as the migrated document"))
    return result, tuple(dropped)


# ── step 2: box groups (2026-12-03) ──────────────────────────────────────────────────────────────────────────────────

GROUPS_HEADER = ("# Box groups added by `python -m vllm_lb.fleet migrate` from {source} (docs/design/box-groups.md): every\n"
                 "# server names its boxes, each group of connected boxes states its interconnect once. Fill every REQUIRED\n"
                 "# line, run `python -m vllm_lb.fleet check <file>`, then put it in place of the old file.\n\n")
#: An ssh server's keys that move to its group.
MOVED = ("link", "iface", "ram_usable_fraction")
#: The marked line step 2 writes where a value it cannot derive goes.
REQUIRED_MARK = "# REQUIRED before this file loads — "


@dataclass(frozen=True)
class Required:
    """A value step 2 cannot derive: its fleet key, and the line (comment text) that says what goes there."""

    key: str
    line: str


@dataclass(frozen=True)
class GroupPlan:
    """Step 2 structurally: the new document, and what goes where in the text (`rewrite_groups`)."""

    doc: dict
    #: server → (its boxes, its kv_offload by box or None)
    servers: dict
    #: box → the keys added to it, in order
    box_adds: dict
    #: group name → its keys, in order
    groups: dict
    #: group name → the REQUIRED lines inside it
    group_required: dict
    required: tuple[Required, ...]


def _url_parts(where: str, url) -> tuple[str, int]:
    """(host, port) of an ssh server's url — plain http on a port, no path: the shape a head box's api_address and its
    group's api_port rebuild exactly."""
    from urllib.parse import urlsplit
    parts = urlsplit(url) if isinstance(url, str) else None
    if parts is None or parts.scheme != "http" or not parts.hostname or parts.path not in ("", "/") \
            or parts.query or parts.fragment:
        raise ValueError(f"{where}.url {url!r}: an ssh server's API is http://<head api_address>:<api_port>; this url "
                         f"is not of that shape, so it cannot be split — set them by hand")
    return parts.hostname, parts.port or 80


def _group_plan(raw, source: str) -> GroupPlan:
    """What step 2 makes of the 2026-12-02 document `raw` — or ValueError naming `source` and why."""
    if not isinstance(raw, dict) or not isinstance(raw.get("servers"), dict) or not isinstance(raw.get("boxes"), dict):
        raise ValueError(f"{source}: step 2 reads a fleet with boxes and servers mappings")
    boxes, servers = raw["boxes"], raw["servers"]
    ranked = [n for n, c in servers.items() if isinstance(c, dict) and "ranks" in c]
    if "box_groups" in raw:
        if ranked:
            raise ValueError(f"{source} states box_groups and servers that still state ranks "
                             f"({', '.join(ranked)}): half-migrated by hand — move each one's ranks to boxes: [...] "
                             f"(docs/design/box-groups.md), or migrate the file as it was before box_groups")
        raise ValueError(f"{source} already states box_groups: there is nothing to migrate")
    listed: dict[str, list] = {}
    for name, c in servers.items():
        w = f"{source}: servers.{name}"
        if not isinstance(c, dict) or not isinstance(c.get("ranks"), list) or not c["ranks"] or not all(
                isinstance(r, dict) and isinstance(r.get("box"), str) for r in c["ranks"]):
            raise ValueError(f"{w} must state its ranks ([{{box: <box>, …}}, …]) — the shape step 2 reads")
        listed[name] = [r["box"] for r in c["ranks"]]
        for b in listed[name]:
            if b not in boxes:
                raise ValueError(f"{w}.ranks: {b!r} is no box of this fleet")
    # THE BOXES SERVERS SHARE are one group (union over every server across two or more boxes).
    parent = {b: b for b in boxes}

    def root(b):
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b
    for bs in listed.values():
        for b in bs[1:]:
            parent[root(b)] = root(bs[0])
    members: dict[str, list] = {}
    for b in boxes:
        members.setdefault(root(b), []).append(b)
    groups: dict[str, dict] = {}
    of_box: dict[str, str] = {}
    for bs in members.values():
        if len(bs) == 1:
            name, order = bs[0], bs
        else:
            first = next(n for n, l in listed.items() if len(l) > 1 and l[0] in bs)
            name, order = first, [*listed[first], *(b for b in bs if b not in listed[first])]
        if name in groups:
            raise ValueError(f"{source}: two groups would be called {name!r} (a server and a box share the name) — "
                             f"rename one, then migrate")
        groups[name] = {"boxes": order}
        of_box.update((b, name) for b in order)
    # WHAT AN SSH SERVER STATED moves to its group and its boxes; servers that disagree are refused, naming both.
    said: dict[tuple[str, str], tuple[str, object]] = {}
    box_adds: dict[str, dict] = {b: {} for b in boxes}

    def put(where: tuple[str, str], server: str, value, into: dict, key: str) -> None:
        if where in said and said[where][1] != value:
            raise ValueError(f"{source}: servers {said[where][0]} and {server} disagree on {where[0]}'s {key} "
                             f"({said[where][1]!r} vs {value!r}): one group, one value — make them agree, then migrate")
        said[where] = (server, value)
        into[key] = value
    for name, c in servers.items():
        if c.get("control") != "ssh":
            continue
        g = of_box[listed[name][0]]
        for key in MOVED:
            if key in c:
                put((f"box_groups.{g}", key), name, c[key], groups[g], key)
        if "url" in c:
            host, port = _url_parts(f"{source}: servers.{name}", c["url"])
            put((f"box_groups.{g}", "api_port"), name, port, groups[g], "api_port")
            put((f"boxes.{listed[name][0]}", "api_address"), name, host, box_adds[listed[name][0]], "api_address")
        for r in c["ranks"]:
            if "interconnect" in r:
                put((f"boxes.{r['box']}", "interconnect"), name, r["interconnect"], box_adds[r["box"]], "interconnect")
    for b, adds in box_adds.items():
        for key in list(adds):
            if isinstance(boxes[b], dict) and key in boxes[b]:
                raise ValueError(f"{source}: boxes.{b} already states {key}: half-migrated by hand")
        # api_address first is the order the box's lines read best in: interconnect, then api_address
        box_adds[b] = {k: adds[k] for k in ("interconnect", "api_address") if k in adds}
    required: list[Required] = []
    group_required: dict[str, list[str]] = {g: [] for g in groups}
    if "gateway" not in raw:
        required.append(Required("gateway.box", "gateway: {box: <the box the load balancers run on: "
                                 + " | ".join(boxes) + ">}"))
    if "memory_free" not in raw:
        required.append(Required("memory_free", "memory_free: {ram_gib: <GiB of RAM every unified box keeps free>, "
                                 "vram_gib: <GiB of each serving card's VRAM kept free>}"))
    for g, keys in groups.items():
        if len(keys["boxes"]) > 1:
            for key, what in (("link", "roce | ethernet"), ("iface", "<the NIC its ranks bind, e.g. bond0>")):
                if key not in keys:
                    required.append(Required(f"box_groups.{g}.{key}", f"{key}: {what}"))
                    group_required[g].append(f"{key}: {what}")
            for b in keys["boxes"]:
                if "interconnect" not in box_adds[b]:
                    required.append(Required(f"boxes.{b}.interconnect",
                                             f"boxes.{b}.interconnect: <its address on the group's link>"))
                    group_required[g].append(f"boxes.{b}.interconnect: <its address on the group's link> (under boxes.{b})")
        if keys.get("link") == "roce":
            line = ("roce: {hcas: [<NCCL_IB_HCA devices>], gid_index: <their RoCE v2 GID index>} — copy lb/.env "
                    "CLUSTER_IB_HCA (comma-split) and CLUSTER_IB_GID_INDEX here, then remove both from lb/.env")
            required.append(Required(f"box_groups.{g}.roce", line))
            group_required[g].append(line)
    new_servers: dict = {}
    server_plan: dict = {}
    for name, c in servers.items():
        ssh = c.get("control") == "ssh"
        offload = {r["box"]: copy.deepcopy(r["kv_offload"]) for r in c["ranks"] if "kv_offload" in r}
        out: dict = {}
        for k, v in c.items():
            if k == "ranks":
                out["boxes"] = list(listed[name])
                if offload:
                    out["kv_offload"] = offload
            elif not (ssh and (k in MOVED or k == "url")):
                out[k] = copy.deepcopy(v)
        new_servers[name] = out
        server_plan[name] = (list(listed[name]), offload or None)
    doc = {k: copy.deepcopy(v) for k, v in raw.items()}
    for b, adds in box_adds.items():
        if adds:
            doc["boxes"][b] = {**doc["boxes"][b], **adds}
    doc["box_groups"] = copy.deepcopy(groups)
    doc["servers"] = new_servers
    return GroupPlan(doc, server_plan, box_adds, groups, group_required, tuple(required))


def _comment(line: str, column: int) -> str:
    """The comment that ends `line` after `column` ("" if none)."""
    rest = line[column:].strip()
    return rest if rest.startswith("#") else ""


def _flow_line(indent: str, name: str, value, comment: str) -> str:
    """`name: {…}` on one line, flow style, its old trailing comment kept."""
    return f"{indent}{name}: {_flow(value)}" + (f"   {comment}" if comment else "")


def rewrite_groups(text: str, source: str) -> Rewritten:
    """Step 2: the 2026-12-02 fleet `text` EDITED to box groups, its comments kept — moved keys' trailing comments go
    with them — then READ BACK: it must be the very document `_group_plan` builds, or nothing is printed."""
    raw = yamlfile.parse(text, source)
    plan = _group_plan(raw, source)
    cannot = (f"{source}: cannot be edited line by line keeping its comments ({{why}}); `python -m vllm_lb.fleet "
              f"migrate {PLAIN} <file>` prints it re-emitted instead — every key and value, no comment")
    top = {k.value: (k, v) for k, v in yaml.compose(text, Loader=yaml.SafeLoader).value}
    lines = text.split("\n")
    edits: dict[int, list[str] | None] = {}
    after: dict[int, list[str]] = {}
    moved_comments: dict[tuple[str, str], str] = {}
    boxes_key, boxes_node = top["boxes"]
    servers_key, servers_node = top["servers"]
    for node, what in ((boxes_node, "boxes"), (servers_node, "servers")):
        if not isinstance(node, yaml.MappingNode) or node.flow_style or not node.value:
            raise ValueError(cannot.format(why=f"`{what}:` is not a block mapping"))
    group_of = {b: g for g, keys in plan.groups.items() for b in keys["boxes"]}
    # THE SERVERS: ranks → boxes (+ kv_offload), an ssh server's moved keys and url gone (their comments kept for later)
    for name_node, body in servers_node.value:
        name = name_node.value
        boxes, offload = plan.servers[name]
        indent = " " * name_node.start_mark.column
        if isinstance(body, yaml.MappingNode) and body.flow_style:
            if body.start_mark.line != body.end_mark.line:
                raise ValueError(cannot.format(why=f"servers.{name} is a flow mapping over several lines"))
            at = name_node.start_mark.line
            ranks = next(((k, v) for k, v in body.value if k.value == "ranks"), None)
            simple = not offload and ranks is not None and set(plan.doc["servers"][name]) == (
                set(raw["servers"][name]) - {"ranks"}) | {"boxes"}
            if simple:
                # ONLY ranks → boxes: that span of the line is replaced, every other character is the operator's
                k, v = ranks
                line = lines[at]
                edits[at] = [line[:k.start_mark.column] + f"boxes: {_flow(boxes)}" + line[v.end_mark.column:]]
            else:
                edits[at] = [_flow_line(indent, name, plan.doc["servers"][name],
                                        _comment(lines[at], body.end_mark.column))]
            continue
        if not isinstance(body, yaml.MappingNode) or not body.value:
            raise ValueError(cannot.format(why=f"servers.{name} is not a mapping"))
        child = " " * body.value[0][0].start_mark.column
        ssh = raw["servers"][name].get("control") == "ssh"
        group = group_of[boxes[0]]
        for k, v in body.value:
            at = k.start_mark.line
            if k.value == "ranks":
                end = _last_line(v)
                # every comment inside the old block is kept, as a line of its own under `boxes:` (the history)
                kept = [f"{child}{m.group(1)}" for l in lines[at + 1:end + 1] if (m := re.search(r"(?:^|\s)(#.*)$", l))]
                if v.end_mark.line == at or (isinstance(v, yaml.SequenceNode) and v.flow_style):
                    note = _comment(lines[at], v.end_mark.column) if v.end_mark.line == at else ""
                else:
                    note = _comment(lines[at], k.end_mark.column + 1)
                new = [f"{child}boxes: {_flow(boxes)}" + (f"   {note}" if note else ""), *kept]
                if offload:
                    new += [f"{child}kv_offload:"] + [f"{child}  {b}: {_flow(d)}" for b, d in offload.items()]
                edits[at] = new
                for line in range(at + 1, end + 1):
                    edits[line] = None
            elif ssh and (k.value in MOVED or k.value == "url"):
                if not isinstance(v, yaml.ScalarNode) or v.end_mark.line != at:
                    raise ValueError(cannot.format(why=f"servers.{name}.{k.value} does not stand on one line"))
                note = _comment(lines[at], v.end_mark.column)
                key = "api_port" if k.value == "url" else k.value
                if note and (group, key) not in moved_comments:
                    moved_comments[(group, key)] = note
                edits[at] = None
    # THE BOXES: interconnect / api_address added to each that gets one
    for name_node, body in boxes_node.value:
        name = name_node.value
        adds = plan.box_adds.get(name)
        if not adds:
            continue
        indent = " " * name_node.start_mark.column
        if isinstance(body, yaml.MappingNode) and body.flow_style:
            if body.start_mark.line != body.end_mark.line:
                raise ValueError(cannot.format(why=f"boxes.{name} is a flow mapping over several lines"))
            at = name_node.start_mark.line
            line, close = lines[at], body.end_mark.column - 1          # the column of its closing brace
            added = "".join(f", {k}: {_scalar(v)}" for k, v in adds.items())
            edits[at] = [line[:close].rstrip() + added + line[close:]]
            continue
        if not isinstance(body, yaml.MappingNode) or not body.value:
            raise ValueError(cannot.format(why=f"boxes.{name} is not a mapping"))
        child = " " * body.value[0][0].start_mark.column
        end = _last_line(body)
        after.setdefault(end, []).extend(f"{child}{k}: {_scalar(v)}" for k, v in adds.items())
    # THE GATEWAY and THE GROUPS, right after the boxes
    name_indent = " " * boxes_node.value[0][0].start_mark.column
    child = " " * (2 * len(name_indent) or 2)
    block = [""]
    for r in plan.required:
        if r.key in ("gateway.box", "memory_free"):
            block += [REQUIRED_MARK + r.line]
    block.append("box_groups:")
    for g, keys in plan.groups.items():
        if len(keys) == 1 and not plan.group_required[g]:
            block.append(f"{name_indent}{g}: {_flow(keys)}")
            continue
        block.append(f"{name_indent}{g}:")
        for k, v in keys.items():
            note = moved_comments.get((g, k), "")
            block.append(f"{child}{k}: {_flow(v) if isinstance(v, list) else _scalar(v)}" + (f"   {note}" if note else ""))
        block += [f"{child}{REQUIRED_MARK}{line}" for line in plan.group_required[g]]
    end = _last_line(boxes_node)
    after.setdefault(end, []).extend(block)
    new: list[str] = []
    for at, line in enumerate(lines):
        new += [line] if at not in edits else (edits[at] or [])
        new += after.get(at, [])
    result = GROUPS_HEADER.format(source=source) + "\n".join(new)
    if yamlfile.parse(result, source) != plan.doc:
        raise ValueError(cannot.format(why="the edited text does not read back as the migrated document"))
    return Rewritten(result, (), tuple(r.key for r in plan.required))


def _dump(doc: dict) -> str:
    return yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, allow_unicode=True, width=110)


if __name__ == "__main__":
    # ONE MIGRATE: `python -m vllm_lb.fleet_migrate <file>` once printed nothing and exited 0 (no __main__) — a no-op
    # that read as success. It runs the fleet command's own `migrate` (`python -m vllm_lb.fleet migrate`): the same
    # arguments, output, refusals and exit codes, a usage line naming that command when the arguments are wrong. Through
    # the IMPORTED `vllm_lb.fleet`, never this `__main__` copy (fleet.py's own last lines say why).
    import sys

    from vllm_lb import fleet as _fleet
    sys.exit(_fleet.main(["migrate", *sys.argv[1:]]))


# ── step 4: every load balancer states its port (2026-12-04) ─────────────────────────────────────────────

#: What a load balancer with no endpoint of its own states (fleet.NO_PORT): step 4 writes it, never a number — which
#: port a load balancer answers on is the operator's choice (the board, or this line), inside lb/.env LB_ENDPOINT_PORTS.
NO_PORT = "none"


def _portless(raw) -> list[str]:
    """`load_balancers.<name>.port` for every load balancer of `raw` that states no `port`, in the file's order."""
    lbs = raw.get("load_balancers") if isinstance(raw, dict) else None
    return [f"load_balancers.{n}.port" for n, lb in (lbs.items() if isinstance(lbs, dict) else ())
            if isinstance(lb, dict) and "port" not in lb]


def state_ports(text: str, source: str) -> tuple[str, tuple[str, ...]]:
    """Step 4: `text` with `port: none` stated on every load balancer that states no port (the key is required since
    2026-12-04, so "no endpoint" is written down, never an omission) — line by line: a one-line flow mapping gains
    `port: none, ` after its `{`, a block mapping a `port: none` line first under its name — then READ BACK: it must
    be the document with exactly those keys added, or ValueError naming `migrate --plain`. Returns the text and the
    keys stated."""
    raw = yamlfile.parse(text, source)
    missing = _portless(raw)
    if not missing:
        return text, ()
    cannot = (f"{source}: cannot be edited line by line keeping its comments ({{why}}); `python -m vllm_lb.fleet "
              f"migrate {PLAIN} <file>` prints it re-emitted instead — every key and value, no comment")
    top = {k.value: (k, v) for k, v in yaml.compose(text, Loader=yaml.SafeLoader).value}
    _, lbs_node = top["load_balancers"]
    lines = text.split("\n")
    after: dict[int, list[str]] = {}
    for name_node, body in lbs_node.value:
        if not isinstance(body, yaml.MappingNode) or f"load_balancers.{name_node.value}.port" not in missing:
            continue
        if body.flow_style:
            at = body.start_mark.line
            if at != body.end_mark.line:
                raise ValueError(cannot.format(why=f"load_balancers.{name_node.value} is a flow mapping over several "
                                                   f"lines"))
            col = body.start_mark.column
            lines[at] = lines[at][:col + 1] + f"port: {NO_PORT}, " + lines[at][col + 1:]
            continue
        first = body.value[0][0]
        after.setdefault(name_node.start_mark.line, []).append(" " * first.start_mark.column + f"port: {NO_PORT}")
    new: list[str] = []
    for at, line in enumerate(lines):
        new += [line, *after.get(at, [])]
    result = "\n".join(new)
    want = copy.deepcopy(raw)
    for lb in want["load_balancers"].values():
        if isinstance(lb, dict) and "port" not in lb:
            lb["port"] = NO_PORT
    if yamlfile.parse(result, source) != want:
        raise ValueError(cannot.format(why="the edited text does not read back as the migrated document"))
    return result, tuple(missing)
