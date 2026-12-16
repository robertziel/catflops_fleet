"""THE CONTEXT WINDOW IS THE LOAD BALANCER'S, AND IT IS READ, NOT CONFIGURED (operator, 2026-12-05: "ensure load
balancer model has always same context, so new scaled server doesn't scale with smaller context accidentally, so
context is per load balancer, not per server"; then: "Can't we use context from API based on model loaded?").

WHY. A load balancer spreads ONE client conversation over its servers: turn 1 may land on one replica and turn 9 on
another. The client sizes itself to the window /v1/models states (fullclaudevllm refuses to start Claude Code without
`data[0].max_model_len`; the chat budgets an unnamed turn by it). Every server carried its own window — its recipe
target's, its box's fit, an override in the settings editor — so the board's "+ / Scale" could bring up a replica at
131,072 beside one at 262,144, and a conversation grown past 131,072 failed on whichever turn landed on the small one.

WHERE IT COMES FROM — the API fact, nowhere typed, then RECORDED. PER (LOAD BALANCER, MODEL): a request naming a
model reaches only that model's servers, so two models on one load balancer never share a conversation — each holds
its own window (the default model's is what unnamed traffic gets). `<id>` and `<id>@variant` are one model, and a
server the catalog knows only by its served name is its row's model (load_balancers.model_key, router._canonical).

STICKY (review 3, 2026-12-05: a window carried by start-time seniority moved when its holder restarted or crashed).
Each (load balancer, model) has ONE RECORDED WINDOW (`WindowRecords`, `<state>/context-windows.json`, written whole):
  SET     by the first server of that model to serve a readable window (`how: served` — among several first servers,
          the longest-serving by its engine's start, router._started: /metrics `process_start_time_seconds`, else its
          view's `up_since`, else name; served_window.py resolves what it serves); by a start onto a model with nothing
          live (`how: start`, PENDING while it comes up); or by the operator's explicit "Set window" (`how: operator`,
          POST /lb/load-balancers/<lb>/window, admin-only, no dialog).
  KEPT    while ANY live, on-its-way-up or NOT YET OBSERVED (just booted, never probed) server of that model is
          attached there, whatever it serves: a holder's restart, crash, probe blip or this gateway's restart never
          moves it (`reconcile`, the keeper, every probe interval and after every start).
  MOVES   only when no such server is left for DROP_PASSES keeper passes and DROP_AFTER_S seconds (the next server's
          window becomes it), or by the operator. `how: operator` is NEVER dropped by the keeper — only the operator
          sets another or clears it (POST .../window/clear). A broker's server (fleet `control: broker`) never sets or
          keeps it; an observed one (`control: none`) does — this gateway routes it as its own. Records are keyed by
          load balancer NAME: a renamed load balancer re-derives its window (the old name's record is dropped).

WHAT IT DOES:
  LAUNCH  EVERY start — the holder's own included — is judged against the record (`assess`; none recorded yet: what the
          keeper records next). ITS OWN VALUE IS NEVER OVERWRITTEN (one place per value): the window it would run of
          its own — the start's body, else its stored settings, else its fleet launch / recipe target
          (Proxy._own_window; a pair's stored selection) — is compared, and a different one is refused 409
          `context_window_fixed` naming both and where its own is stated (`start_refusal`; held by a start still on
          its way up: "or stop <it>"). It states none: it runs the window. A drop (servers_api) states the window in
          its switch settings. A STOP and a stored wish are never judged: they launch nothing.
  RACES   every start runs under Proxy._window_lock (a Stop never waits on it). EVERY start on its way up is PENDING
          (Proxy._pending_by_model, oldest first), read from STORED state so a gateway restart keeps it: an attached
          server not live whose stored up-wish has not ended, a drop still provisioning (its job file), a start just
          written (until its view shows it). It keeps its model's record alive; with none, it sets it.
  UNKNOWN with nothing recorded, a live server whose window nobody can know (served_window's `window_why`) serving
          longest keeps the window unknown: a junior never takes it over, no start of that model may go on (409
          `context_window_unknown`), and juniors that DISAGREE with each other are all held out (routing one would
          pick a window no rule chose — load_balancers.disagreement). An unreadable stored wish refuses the start
          (409 `intent_unreadable`); an unreadable records file refuses every start and is said in /lb/status.
  REFUSE  a start or a scale that cannot hold the window, BEFORE anything is written or started — 409
          `context_window_unfit` naming the server, its box, the load balancer, its window and what fits there
          (`node_problem`, `recipe_problem`, `pair_problem`): the model's max (library), the recipe's tested max
          (`recipe_ceiling`, a pair's by `pair_ceiling`: one source), the engine's own fit at that window. A pair whose
          model no catalog row states is refused (nothing to check it against). NO CLAMP.
  VERIFY  a live server serving another window than its model's record — or one nobody can know — is not routed to
          (load_balancers.off_window, held_like: against each model it serves): the refusal, /lb/status, /lb/board
          and the grid say both numbers and who established it, and the way back (start it at the window; a
          broker's: relaunch it there, or detach it). Never "route anyway".
  SAY     /v1/models states the window (source `load_balancer`, models_view.py); /lb/status each load balancer's
          (`windows`: one {model, context_length, server, how, pending, pending_age_s, why} per model — why none:
          nothing live, only broker servers live, a window nobody can know) and each server's (`window.unfit`,
          `window.fixed`, `pending`); the grid's row head, pill and hovers say them; "Start at W" / "Restart at W"
          (its stored settings become W) and "Set window to W" are the operator's explicit, labelled choices.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_lb.load_balancers import Window

#: `/v1/models` `max_model_len_source` of a model routed by a load balancer holding a window.
SOURCE = "load_balancer"
#: The refusals' machine types.
UNFIT = "context_window_unfit"
FIXED = "context_window_fixed"
UNKNOWN = "context_window_unknown"
RECORDS_UNREADABLE = "window_records_unreadable"


def fixed_refusal(server: str, lb: str, window: int, own: int, whose: str, by: str, stop: str = "") -> str:
    """Why a start of `server` at its own window `own` (stated by `whose`) is refused: (load balancer `lb`, its model)
    holds `window`, recorded by `by`. Never overwritten in silence — the operator starts it at the window ("Start at
    W", the settings editor), changes where its own value is stated, or sets the window ("Set window"). `stop`: the
    server whose start still on its way up holds it — stopping that frees it."""
    return (f"{server} would run a {own:,}-token window ({whose}), and load balancer {lb}'s for this model is "
            f"{window:,} (established by {by}): a server joining it runs exactly that — start it at {window:,} (\"Start "
            f"at {window:,}\", or the settings editor), change {whose}, or set the window to its own (\"Set window to "
            f"{own:,}\")"
            + (f", or stop {stop}" if stop else "") + "; never overwritten in silence")


def unknown_refusal(server: str, lb: str, unknowns) -> str:
    """Why nothing may start onto `lb` now: no window is established and a live server's cannot be known."""
    said = "; ".join(f"{n}: {why}" for n, why in unknowns)
    return (f"{server} cannot start onto load balancer {lb}: its window cannot be established — the live "
            f"{'server' if len(unknowns) == 1 else 'servers'} on it serve a window that cannot be known ({said}). "
            f"A start now would pick its own; once the window is known (or those are stopped) it can start — or set "
            f"the window (the grid's \"window\" control on the model's row, \"Set window\")")


def _said(server: str, box: str, lb: str, window: int, why: list[str], fits: int | None) -> str:
    return (f"{server} on {box} cannot run load balancer {lb}'s context window of {window:,} tokens: "
            + "; ".join(why)
            + (f" — what fits there: {fits:,}" if fits else " — no window fits there")
            + (f". Set {lb}'s window for this model to at most {fits:,} (the grid's \"Set window\"), or run it where "
               f"{window:,} fits" if fits else f". Set {lb}'s window for this model lower (the grid's \"Set window\"), "
                                               f"or run it where {window:,} fits"))


def pair_ceiling(model_id: str, card_type: str | None, boxes: int) -> tuple[int | None, str]:
    """THE RECIPE'S TESTED MAX FOR A PAIR: the target of model `model_id`'s recipe on `boxes` boxes of `card_type` —
    (its max_model_len, "<recipe>/<target>"), or (None, "") when no recipe states one. The same source as a node's
    (`recipe_ceiling`): one place a recipe's window is read."""
    from vllm_lb import recipes
    for rid, recipe in recipes.library().items():
        if getattr(recipe, "model", rid) != model_id:
            continue
        for key, t in recipe.targets.items():
            if t.boxes == boxes and (card_type is None or getattr(t, "type", None) == card_type):
                n = recipe_ceiling(rid, key)
                if n is not None:
                    return n, f"{rid} on {key}"
    return None, ""


def recipe_ceiling(recipe_id: str | None, target_key: str | None) -> int | None:
    """THE RECIPE'S TESTED MAX: its target's `max_model_len` (library/recipes/<id>/recipe.yml targets.<t>.settings) —
    the window that recipe was run at on that target. None for a server written by hand (no recipe states one)."""
    if recipe_id is None or target_key is None:
        return None
    from vllm_lb import recipes
    recipe = recipes.library().get(recipe_id)
    target = recipe.targets.get(target_key) if recipe is not None else None
    settings = target.settings if target is not None else None
    n = (settings or {}).get("max_model_len")
    return n if isinstance(n, int) and not isinstance(n, bool) else None


def _fit_ceiling(cluster, launch: dict, window: int) -> tuple[str, int | None]:
    """(why the engine's fit refuses `window` — "" when it takes it, the largest window it takes below — None when none
    does) for one-box node `cluster` at the launch keys `launch`. The same validator as every launch (`fleet.
    validate_launch`), on the server as if it held no window, so the length asked is what is judged."""
    from vllm_lb.fleet import validate_launch
    free = cluster

    def why(n: int) -> str:
        try:
            validate_launch(free, {**launch, "max_model_len": n}, image_required=False)
        except ValueError as exc:
            return str(exc)
        return ""
    refused = why(window)
    if not refused or why(1):
        # it takes the window — or refuses even the smallest one: then the refusal is not the window's, and the launch's
        # own validator says it in its words (a seat count out of range, a model not among the choices, …)
        return "", window
    lo, hi, best = 1, window - 1, None
    while lo <= hi:                                       # the fit is monotone in the window: bisect the largest
        mid = (lo + hi) // 2
        if why(mid):
            hi = mid - 1
        else:
            best, lo = mid, mid + 1
    return refused, best


def node_problem(cluster, launch: dict, lb: str, window: int) -> str:
    """WHY ONE-BOX NODE `cluster` CANNOT RUN load balancer `lb`'s `window` at the launch keys `launch` (its stored wish
    moved by the start, the window put in) — "" when it can. Each limit named, and what fits: the smallest of the model
    library's max, the recipe's tested max and the largest the engine's fit takes."""
    ref = launch.get("model") or (cluster.launch.model if cluster.launch is not None else None)
    model = next((m for m in cluster.choices if m.ref == ref), cluster.model)
    why, caps = [], []
    if model is not None:
        top = model.spec.limits.max_model_len
        caps.append(top)
        if window > top:
            why.append(f"{model.spec.id}'s max_model_len is {top:,} (the model library)")
    tested = recipe_ceiling(cluster.recipe, cluster.target)
    if tested is not None:
        caps.append(tested)
        if window > tested:
            why.append(f"recipe {cluster.recipe} was run at {tested:,} on {cluster.target} (its target's max_model_len)")
    refused, fit = _fit_ceiling(cluster, launch, min([window, *caps]))
    if refused:
        why.append(f"the fit refuses it: {refused}")
    if fit is not None:
        caps.append(fit)
    if not why:
        return ""
    fits = min(caps) if fit is not None else None
    return _said(cluster.name, cluster.boxes[0].name, lb, window, why, fits)


def pair_problem(name: str, boxes, spec, lb: str, window: int, choice: str | None = None) -> str:
    """WHY PAIR `name` (on `boxes`, its fleet Boxes) CANNOT START model row `spec` at load balancer `lb`'s `window` — ""
    when it can: the model's max (library) and its recipe's tested max on these cards (`pair_ceiling`, the node path's
    source too). No catalog row for the choice: REFUSED — a window nothing states cannot be checked, never passed. The
    pool's floor for one request of that window is the Start's own check (cluster.DesiredStore)."""
    where = "+".join(b.name for b in boxes)
    if spec is None:
        return (f"{name} on {where} cannot be checked against load balancer {lb}'s context window of {window:,} "
                f"tokens: no catalog row for {choice or 'its model'} states the model's window")
    why, caps = [], [spec.limits.max_model_len]
    if window > spec.limits.max_model_len:
        why.append(f"{spec.id}'s max_model_len is {spec.limits.max_model_len:,} (the model library)")
    card = next((c.type for c in boxes[0].serving_cards), None) if boxes else None
    tested, which = pair_ceiling(spec.id, card, len(boxes))
    if tested is not None:
        caps.append(tested)
        if window > tested:
            why.append(f"recipe {which} was run at {tested:,} (its target's max_model_len)")
    if not why:
        return ""
    return _said(name, where, lb, window, why, min(caps))


def recipe_problem(server, lb: str, window: int) -> str:
    """WHY A DROP of a recipe would not hold load balancer `lb`'s `window` — `server` the would-be fleet Server
    (placement.candidate). A one-box node: `node_problem` at its target's launch; a pair: the model's max and the
    target's tested max (its Start's own pool check follows at the switch)."""
    if server.launch is not None:
        return node_problem(server, {}, lb, window)
    why, caps = [], []
    tested = recipe_ceiling(server.recipe, server.target)
    if tested is not None:
        caps.append(tested)
        if window > tested:
            why.append(f"recipe {server.recipe} was run at {tested:,} on {server.target} (its target's max_model_len)")
    if not why:
        return ""
    return _said(server.name, "+".join(b.name for b in server.boxes), lb, window, why, min(caps))


RECORDS_FILE = "context-windows.json"


def records_path(cfg) -> str:
    """Where the recorded windows live: one JSON file in the LB's state directory, beside the default-model tags."""
    import os
    return os.path.join(os.path.dirname(cfg.state_root or cfg.cluster_state_path), RECORDS_FILE)


class WindowRecords:
    """THE RECORDED WINDOW of each (load balancer, model) — STICKY (operator decision via review 3, 2026-12-05: a
    window carried by start-time seniority moves when its holder restarts or crashes). One JSON file, written whole
    (atomic.write_json): {"<lb>\t<model>": {context_length, established_by, how, at}}. Set when the first server of a
    model serves a readable window (`how: served`), or by a start onto a model with nothing live (`how: start`), or by
    the operator's explicit "Set window" (`how: operator`); it stays while ANY live or on-its-way-up server of that
    model is attached — a holder's restart, crash, probe blip or this gateway's restart never moves it — and goes only
    when none is (`reconcile`), so the next server's window becomes it. AN UNREADABLE FILE is `error`: never guessed
    back and never written over (no fallbacks) — every start onto a chat load balancer is refused naming it, and
    /lb/status says it, until it is fixed or removed; the gateway itself still boots (nothing above proxy.start may
    fail)."""

    def __init__(self, path: str) -> None:
        import json
        import threading
        self.path = path
        self._lock = threading.Lock()
        self.records: dict = {}
        self.error = ""
        try:
            with open(path, encoding="utf-8") as fh:
                raw = json.load(fh)
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            self.error = (f"{path} (the recorded context windows) cannot be read: {exc} — fix it, or remove it to have "
                          f"each (load balancer, model) record the window its servers serve next")
            return
        self.records = self._parse(raw)

    def _parse(self, raw) -> dict:
        from vllm_lb.load_balancers import Window, model_key
        if not isinstance(raw, dict):
            self.error = f"{self.path} (the recorded context windows) is not a JSON object — fix it, or remove it"
            return {}
        out = {}
        for key, r in raw.items():
            lb, _, model = key.partition("\t")
            ok = (isinstance(r, dict) and isinstance(r.get("context_length"), int)
                  and not isinstance(r.get("context_length"), bool) and model
                  and isinstance(r.get("established_by"), str))
            if not ok:
                self.error = (f"{self.path}: record {key!r} is not {{context_length, established_by, how, at}} — fix "
                              f"it, or remove the file")
                return {}
            # a record of a recipe VERSION is its recipe's (load_balancers.model_key): the earliest stands
            w = Window(r["context_length"], r["established_by"], how=r.get("how"), at=r.get("at"))
            k = (lb, model_key(model))
            if k not in out or (w.at or 0) < (out[k].at or 0):
                out[k] = w
        return out

    def replace(self, records: dict) -> bool:
        """Make `records` the recorded windows — written whole when they changed. True when they did."""
        from vllm_lb.atomic import write_json
        if self.error:
            raise RuntimeError(self.error)               # never written over: what it held is not known
        with self._lock:
            same = {k: (w.tokens, w.server, w.how) for k, w in records.items()} == {
                k: (w.tokens, w.server, w.how) for k, w in self.records.items()}
            if same:
                return False
            write_json(self.path, {f"{lb}\t{m}": {"context_length": w.tokens, "established_by": w.server,
                                                   "how": w.how, "at": w.at} for (lb, m), w in records.items()})
            self.records = dict(records)
            return True


#: A RECORD IS DROPPED only after "nothing of its model left" held for this many consecutive keeper passes AND this
#: long (review 4): one missed probe, a gateway restart (nothing probed yet), a container recreated between two passes
#: must never hand the window to whichever server answers next. Three passes beat a blip; thirty seconds beats a burst
#: of failed probes on a busy box (the probe interval is ~1 s) — and stays short next to a deliberate "stop them all".
DROP_PASSES = 3
DROP_AFTER_S = 30.0


def reconcile(records: dict, table, cands, pending: dict, now: float, gone: dict | None = None) -> dict:
    """THE RECORDED WINDOWS, KEPT (`WindowRecords`): for each chat (load balancer, model) — `pending`: (lb, model) ->
    Windows of starts on their way up, by their start —
      a record stays while any live or pending server of that model is attached there, whatever window it serves (a
        server off it is held out; the record never follows it) — and while any attached server that could serve it is
        NOT YET OBSERVED (`Candidate.probed` False: this gateway just booted, nothing is known of it yet);
      none left: the record goes only once that held for DROP_PASSES passes and DROP_AFTER_S seconds (`gone`: the
        caller's memory between passes, (lb, model) -> (passes, since)) — the next server's window becomes it;
      `how: operator` never goes here: only the operator moves or clears it;
      no record: the window of the longest-serving live server sets it (`served`) — unless that one's window cannot be
        known (the window stays unknown, `unknown`); nothing live but a start on its way up: its window (`start`)."""
    from vllm_lb.load_balancers import CHAT, Window, established, model_key, models_of, primary_model
    gone = {} if gone is None else gone
    out = {}
    lbs = [n for n, r in table.load_balancers.items() if r.task == CHAT]
    for lb in lbs:
        mine = [c for c in cands if not c.broker
                and (s := table.servers.get(c.server)) is not None and s.load_balancer == lb]
        attached = [c for c in mine if c.live]

        def unseen(m: str) -> bool:
            # an attached server not observed yet whose fleet entry could run `m` (or states no model: it could)
            for c in mine:
                if c.probed:
                    continue
                srv = table.servers.get(c.server)
                runs = {model_key(r) for r in (srv.can_run or ())} | ({model_key(srv.ref)} if srv.ref else set())
                if not runs or m in runs:
                    return True
            return False
        models = ({m for c in attached if (m := primary_model(c))} | {m for (l_, m) in pending if l_ == lb}
                  | {m for (l_, m) in records if l_ == lb})
        for m in models:
            key = (lb, m)
            rec = records.get(key)
            serving = any(m in models_of(c) for c in attached)
            alive = serving or bool(pending.get(key)) or unseen(m)
            if rec is not None and (alive or rec.how == "operator"):
                out[key] = rec
                gone.pop(key, None)
                continue
            if rec is not None:
                passes, since = gone.get(key, (0, now))
                passes += 1
                if passes < DROP_PASSES or now - since < DROP_AFTER_S:
                    gone[key] = (passes, since)
                    out[key] = rec                           # not yet: a blip or a restart must not move it
                    continue
                gone.pop(key, None)                          # gone long enough: dropped
                continue
            if not (serving or pending.get(key)):
                continue
            w = established(table, lb, cands, m)
            if w is not None:
                out[key] = Window(w.tokens, w.server, how="served", at=now)
            elif not serving and pending.get(key):
                p = pending[key][0]
                out[key] = Window(p.tokens, p.server, how="start", at=now)
    for key in [k for k in gone if k not in records]:
        gone.pop(key, None)
    return out


class Verdicts:
    """FIT VERDICTS, remembered by WHAT WAS JUDGED — never by an object's address (CPython reuses a swapped-out fleet's
    `id`): the key is a digest of every input (`key`), so a changed server, launch or window is a new key; bounded
    (least recently used out first), so neither fleet swaps nor window values grow it."""

    def __init__(self, size: int = 256) -> None:
        import collections
        import threading
        self._seen: "collections.OrderedDict[str, str]" = collections.OrderedDict()
        self._size = size
        self._lock = threading.Lock()

    @staticmethod
    def key(*parts) -> str:
        import hashlib
        import json
        return hashlib.sha256(json.dumps([repr(p) if not isinstance(p, (str, int, float, type(None))) else p
                                          for p in parts], sort_keys=True, default=repr).encode()).hexdigest()

    def get(self, key: str, judge) -> str:
        with self._lock:
            if key in self._seen:
                self._seen.move_to_end(key)
                return self._seen[key]
        verdict = judge()
        with self._lock:
            self._seen[key] = verdict
            while len(self._seen) > self._size:
                self._seen.popitem(last=False)
        return verdict

    def __len__(self) -> int:
        return len(self._seen)


@dataclass(frozen=True)
class Assessment:
    """A (load balancer, model)'s window as a START onto it sees it: `window` — the established one, or the window a
    start still on its way up holds (`pending`); `unknown` — (server, why) live with a window nobody can know;
    `holds` — whether the load balancer holds a window at all (chat)."""

    window: "Window | None"
    unknown: tuple = ()
    holds: bool = False
    pending: bool = False
    #: the recorded windows' file cannot be read (WindowRecords.error): every start refused, naming it
    records_error: str = ""


def assess(table, lb: str | None, cands, model: str | None, *, records: dict | None = None,
           pending=(), error: str = "") -> Assessment:
    """THE WINDOW ANY START OF A SERVER SERVING `model` ONTO LOAD BALANCER `lb` MUST RUN — its holder's start too (a
    restart of the holder never re-picks it; review 3): the (load balancer, model)'s RECORD; none recorded yet: what
    the keeper records next (`reconcile`) — the longest-serving live server's, else a start of that model on its way
    up (`pending`, the oldest), else none (its own applies — and the start records it). A live server whose window
    cannot be known, serving longest, keeps it unknown: nothing may start; so does an unreadable records file
    (`error`, WindowRecords)."""
    from vllm_lb.load_balancers import CHAT, established, model_key, unknown
    rule = table.load_balancers.get(lb) if lb is not None else None
    if rule is None or rule.task != CHAT or model is None:
        return Assessment(None)
    if error:
        return Assessment(None, holds=True, records_error=error)
    rec = (records or {}).get((lb, model_key(model)))
    if rec is not None:
        live = {c.server for c in cands if c.live}
        return Assessment(rec, holds=True, pending=rec.how == "start" and rec.server not in live)
    w = established(table, lb, cands, model)
    if w is not None:
        return Assessment(w, holds=True)
    unknowns = unknown(table, lb, cands, model)
    if unknowns:
        return Assessment(None, unknowns, holds=True)
    if pending:
        return Assessment(pending[0], holds=True, pending=True)
    return Assessment(None, holds=True)


def start_refusal(server: str, lb: str, a: Assessment, own: int | None, whose: str) -> tuple[str, str] | None:
    """(type, message) refusing a start of `server` at its own window `own` onto `lb` as `a` sees it — None when it
    may start: nothing held and nothing unknown (its own window applies), or its own window IS the held one (or it
    states none: then it runs the held one)."""
    if a.records_error:
        return RECORDS_UNREADABLE, (f"{server} cannot start onto load balancer {lb}: the recorded context windows "
                                    f"cannot be read, so the window it must run is not known — {a.records_error}")
    if a.window is None:
        return (UNKNOWN, unknown_refusal(server, lb, a.unknown)) if a.unknown else None
    if own is not None and own != a.window.tokens:
        by = a.window.server + (" — a start still on its way up" if a.pending else "")
        stop = a.window.server if a.pending and a.window.server != server else ""
        return FIXED, fixed_refusal(server, lb, a.window.tokens, own, whose, by, stop)
    return None


def model_view(table, lb: str, cands, model: str, pending=(), records: dict | None = None, now: float | None = None,
               error: str = "") -> dict:
    """`_model_view`, and while the recorded windows cannot be read (`error`, WindowRecords) its `why` says so: routing
    holds each server to the DERIVED window (the longest-serving's) meanwhile, and every start is refused."""
    v = _model_view(table, lb, cands, model, pending, records, now)
    v["records_error"] = error
    if error:
        v["why"] = ((v["why"] + " · ") if v["why"] else "") + (
            f"the recorded windows cannot be read ({error}): routing uses the derived window (the longest-serving "
            f"server's) meanwhile, and every start is refused")
    return v


def _model_view(table, lb: str, cands, model: str, pending=(), records: dict | None = None,
                now: float | None = None) -> dict:
    """WHAT /lb/status AND THE GRID SAY OF (load balancer `lb`, `model`)'s WINDOW: {model, context_length, server, how,
    pending, pending_age_s, why} — its RECORD (`how`: served / start / operator) or, none recorded yet, the
    longest-serving live server's (`how` null: the keeper records it next); `pending` when it is held by a start still
    on its way up (with how long: `pending_age_s`, so a start that never comes up is seen pinning it); with none, `why`
    says what is live: nothing; only broker servers (which never establish it); a longest-serving server whose window
    cannot be known (the window IS unknown — never handed to a junior), and whether the others disagree."""
    from vllm_lb.load_balancers import disagreement, established, models_of, model_key, unknown
    key = model_key(model)
    live = {c.server for c in cands if c.live}
    rec = (records or {}).get((lb, key))
    if rec is not None:
        pend = rec.how == "start" and rec.server not in live
        age = round(now - rec.at, 1) if pend and now is not None and rec.at is not None else None
        return {"model": key, "context_length": rec.tokens, "server": rec.server, "how": rec.how, "pending": pend,
                "pending_age_s": age,
                "why": (f"held by {rec.server}, a start still on its way up"
                        + (f" for {age:,.0f} s" if age is not None else "") + f" — stop it to free {key}'s window"
                        if pend else "")}
    w = established(table, lb, cands, model)
    if w is not None:
        return {"model": key, "context_length": w.tokens, "server": w.server, "how": None, "pending": False,
                "pending_age_s": None, "why": ""}
    unknowns = unknown(table, lb, cands, model)
    if unknowns:
        split = disagreement(table, lb, cands, model, records)
        return {"model": key, "context_length": None, "server": None, "how": None, "pending": False,
                "pending_age_s": None,
                "why": split or ("the window cannot be known while " + "; ".join(
                    f"{n} (serving longest): {y}" for n, y in unknowns)
                    + " — no start of this model until it is readable, stopped, or a window is set")}
    if pending:
        p = pending[0]
        return {"model": key, "context_length": p.tokens, "server": p.server, "how": None, "pending": True,
                "pending_age_s": None, "why": f"held by {p.server}, a start still on its way up — nothing of {key} "
                                              f"is live yet (stop it to free the window)"}
    brokers = [c.server for c in cands if c.live and c.broker and key in models_of(c)
               and (s := table.servers.get(c.server)) is not None and s.load_balancer == lb]
    why = (f"only broker servers are live ({', '.join(brokers)}): a broker's server never establishes it"
           if brokers else f"nothing of {key} on it is live — the first start sets it")
    return {"model": key, "context_length": None, "server": None, "how": None, "pending": False,
            "pending_age_s": None, "why": why}


def lb_view(table, lb: str, cands, pending: dict | None = None, records: dict | None = None,
            now: float | None = None, error: str = "") -> list | None:
    """WHAT /lb/status SAYS OF LOAD BALANCER `lb`'s WINDOWS: one `model_view` per model (by `model_key`, never twice)
    its live servers serve, a start is bringing up (`pending`: model -> its Windows) or a record holds — [] when none;
    None for a load balancer holding no window (transcription)."""
    from vllm_lb.load_balancers import CHAT, primary_model
    rule = table.load_balancers.get(lb)
    if rule is None or rule.task != CHAT:
        return None
    pending = pending or {}
    models = sorted({m for c in cands if c.live and (m := primary_model(c)) is not None
                     and (s := table.servers.get(c.server)) is not None and s.load_balancer == lb}
                    | set(pending) | {m for (l_, m) in (records or {}) if l_ == lb})
    return [model_view(table, lb, cands, m, pending.get(m, ()), records, now, error) for m in models]


def server_view(name: str, lb: str | None, table, cands, model: str | None, unfit=None, pending=(),
                records: dict | None = None, now: float | None = None, error: str = "") -> dict | None:
    """WHAT /lb/status AND /lb/board SAY OF SERVER `name`'s WINDOW on load balancer `lb`, serving (or about to serve)
    `model`: `context_length` — the window a start of it must run (`assess`: the record, for its holder too; none
    recorded, the other live servers' or a start on its way up — `established_by` names who, `pending` whether it is
    that start), None when none is (its own applies: the settings editor leaves the field editable); `serves`, what it
    serves now; `problem`, while it is live off its model's window, the routing refusal's own words (load_balancers.
    off_window / disagreement); `unfit`, why it could not start at that window (`unfit(name, tokens)`); `model_window`
    — the (load balancer, model)'s window itself (`model_view`), what its grid row says. None for a server on no load
    balancer, or on one holding no window (transcription)."""
    from vllm_lb.load_balancers import CHAT, disagreement, held_like, model_key, models_of, off_window
    rule = table.load_balancers.get(lb) if lb is not None else None
    if rule is None or rule.task != CHAT:
        return None
    c = next((x for x in cands if x.server == name), None)
    a = assess(table, lb, cands, model, records=records, pending=pending, error=error)
    problem = ""
    if c is not None:
        problem = next((why for w in held_like(table, lb, cands, c, records) if (why := off_window(lb, w, c))), "")
        if not problem and c.live and c.window is not None:
            problem = next((d for m in sorted(models_of(c)) if (d := disagreement(table, lb, cands, m, records))), "")
    return {"load_balancer": lb, "model": model_key(model) if model else None,
            "context_length": a.window.tokens if a.window else None,
            "established_by": a.window.server if a.window else None, "pending": a.pending,
            "serves": c.window if c is not None and c.live else None, "problem": problem,
            "unfit": (unfit(name, a.window.tokens) or "") if a.window is not None and unfit is not None else "",
            "model_window": model_view(table, lb, cands, model, pending, records, now, error) if model else None}
