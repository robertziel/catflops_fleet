"""How the routing tests ask "who may answer" — `router.route` (load_balancers.resolve), in the two shapes the tests
written before load balancers ask it in: the backends a request is offered, and the refusal for a fleet model nobody
serves. One resolver; these only spell the question."""
from __future__ import annotations

from types import SimpleNamespace

from vllm_lb.catalog import ModelCatalog
from vllm_lb.router import CHAT, offered, route


def serving(snap, cfg, model=None, *, exact: bool = False, task: str = CHAT, protocol=None, catalog=None):
    """The backends a request naming `model` is offered."""
    return offered(snap, cfg, route(snap, cfg, model=model, task=task, protocol=protocol, exact=exact, catalog=catalog))


def eligible(snap, cfg, *, model=None, catalog=None):
    """`.backends` a request naming `model` is offered and `.why` it is `model_not_served` ("" otherwise), against the
    shipped catalog unless one is given."""
    found = route(snap, cfg, model=model, catalog=ModelCatalog.load() if catalog is None else catalog)
    return SimpleNamespace(backends=offered(snap, cfg, found), why=found.message if found.error == "model_not_served" else "")
