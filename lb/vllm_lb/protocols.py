"""THE PROTOCOLS — which API family a request speaks, and which a server answers (docs/design/load-balancers.md §5).

The gateway is one port for four API families. A request's PATH says which it speaks; a server answers the ones
its BUILD implements — a fact, never assumed of an engine: one engine's two builds differ (TensorFold's Python 0.6.6
serves OpenAI chat only, its native build Anthropic messages too), and an Anthropic turn relayed to a build without
`/v1/messages` came back as that engine's bare 404.

  the words     `anthropic_messages`, `openai_chat`, `openai_transcriptions`, `systemone` (`PROTOCOLS`), each with
                its paths (`PATHS`). `systemone` is the decision task's API: POST /v1/systemone, a state and
                typed questions in, a probability per option out, no text. ONLY that path is stated: the model card also
                names /v1/decisions, but neither build we run (the vLLM image, llama.cpp) was checked to serve it, so no
                path is invented for it. The task of a request is read through this table (`task_of_path`), never from a
                second list of paths. A path of no protocol (`/v1/completions`, `/v1/embeddings`) is not filtered: nothing
                states who answers it, so it is relayed as it always was.
  the fact      a build of the image matrix states its list with a source (library/images/<engine>.yml
                `builds.<build>.protocols`, images.py). A one-host server's image is the FLEET's own (its
                `launch.image`, or none at all where the gateway only observes it), so the fleet states what that
                image answers (`protocols`, fleet.py) — one place per image.
  the use       `speaks`: a server whose protocols are stated and lack the request's is no candidate. A request
                NAMING a model only such servers serve is refused 400 `protocol_not_served` (`refusal`), with the
                paths that model does answer; a loose request skips them. Never sent to be 404ed.
  translated    ONLY where the FLEET opts a server in (2026-12-04: the operator chose to focus on TensorFold,
                whose Qwen3.8 27B build has no /v1/messages, and Claude Code and the web chat speak only
                /v1/messages): `translate: [anthropic_messages]` on a server (fleet.py) says the gateway gives it
                Anthropic turns translated to its OpenAI chat API (messages_via_chat.py) — the SAME request to the SAME
                model, every field mapped exactly or refused naming it. Turning it on is a deployment's choice, so it
                lives in the fleet file; the build's protocols stay its facts. The loader refuses the opt-in unless
                the server's protocols list `openai_chat` (what it translates TO) for every model it serves, and where
                one lists `anthropic_messages` (it answers that itself). It is not a fallback: nothing is substituted,
                and a server not opted in is refused exactly as before. `effective` adds the translation's word
                (`anthropic_messages_via_openai_chat`) to a server's facts, so routing — named or loose — takes it;
                `translation` says, per request, which family the chosen server is asked in instead.

A server nothing states protocols for (a Config built with no fleet: tests) has none KNOWN (`None`) and is not
filtered — the same rule as an engine nobody names (`router.priority_refusal`).
"""
from __future__ import annotations

from typing import Iterable, Mapping

ANTHROPIC_MESSAGES = "anthropic_messages"
OPENAI_CHAT = "openai_chat"
OPENAI_TRANSCRIPTIONS = "openai_transcriptions"
SYSTEMONE = "systemone"
#: protocol → the request paths that speak it.
PATHS: Mapping[str, tuple[str, ...]] = {
    ANTHROPIC_MESSAGES: ("/v1/messages", "/v1/messages/count_tokens"),
    OPENAI_CHAT: ("/v1/chat/completions",),
    OPENAI_TRANSCRIPTIONS: ("/v1/audio/transcriptions", "/v1/audio/translations"),
    SYSTEMONE: ("/v1/systemone",),
}
PROTOCOLS = (ANTHROPIC_MESSAGES, OPENAI_CHAT, OPENAI_TRANSCRIPTIONS, SYSTEMONE)
#: What a server's fleet `translate` may name: the family a request speaks → the family its server is asked in instead
#: (messages_via_chat.py).
TRANSLATIONS: Mapping[str, str] = {ANTHROPIC_MESSAGES: OPENAI_CHAT}
#: The families a fleet `translate` may name, in order (deploy/setup offers these).
TRANSLATED = (ANTHROPIC_MESSAGES,)
#: The word a translated family adds to a server's EFFECTIVE protocols (`effective`) — never a build's or a fleet
#: `protocols` fact (`read` refuses it there).
ANTHROPIC_MESSAGES_VIA_OPENAI_CHAT = "anthropic_messages_via_openai_chat"
#: translation word → (the family a request speaks, the family the server is asked in).
VIA: Mapping[str, tuple[str, str]] = {ANTHROPIC_MESSAGES_VIA_OPENAI_CHAT: (ANTHROPIC_MESSAGES, OPENAI_CHAT)}
#: The protocols of each task (catalog.TASKS): a server of a task answers at least one of them, and no other task's.
OF_TASK: Mapping[str, tuple[str, ...]] = {
    "chat": (ANTHROPIC_MESSAGES, OPENAI_CHAT),
    "transcription": (OPENAI_TRANSCRIPTIONS,),
    "decision": (SYSTEMONE,),
}
#: The task each protocol belongs to — OF_TASK read the other way (a protocol is one task's, see `read`).
TASK_OF: Mapping[str, str] = {p: task for task, ps in OF_TASK.items() for p in ps}


def task_of_protocol(protocol: str | None) -> str:
    """The task a request of `protocol` asks of a model; a path of no protocol (/v1/completions, /v1/embeddings: the
    engine's own routes) is the chat task's, as it always was."""
    return TASK_OF.get(protocol, "chat") if protocol is not None else "chat"


def of_path(path: str) -> str | None:
    """The protocol a request to `path` speaks — None for a path of none (never filtered)."""
    bare = path.split("?", 1)[0]
    return next((p for p, paths in PATHS.items() if bare in paths), None)


def read(where: str, raw, task: str | None = None) -> tuple[str, ...]:
    """`raw` as a list of protocols, each once — and, with `task`, each one of that task's — or ValueError naming
    `where` and the value."""
    if (not isinstance(raw, list) or not raw or any(not isinstance(p, str) for p in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError(f"{where} must list the protocols it answers, each once ({', '.join(PROTOCOLS)}), "
                         f"got {raw!r}")
    unknown = [p for p in raw if p not in PROTOCOLS]
    if unknown:
        raise ValueError(f"{where}: {', '.join(unknown)} is no protocol: the protocols are {', '.join(PROTOCOLS)}"
                         + (" — a translation is a deployment's choice: the fleet's `translate` on the server"
                            if any(p in VIA for p in unknown) else ""))
    if task is not None:
        other = [p for p in raw if p not in OF_TASK[task]]
        if other:
            raise ValueError(f"{where}: {', '.join(other)} is no {task} protocol — a {task} server answers "
                             f"{' or '.join(OF_TASK[task])}")
    return tuple(raw)


def speaks(stated: Iterable[str] | None, protocol: str | None) -> bool:
    """May a server whose stated protocols are `stated` (None: nothing states them) take a request of `protocol`
    (None: its path is of none)?"""
    return protocol is None or stated is None or protocol in stated or translation(stated, protocol) is not None


def read_translate(where: str, raw, spoken: Mapping[str, tuple[str, ...]] | None) -> tuple[str, ...]:
    """A server's fleet `translate` (`raw`), checked against the protocols it answers per model (`spoken`; None: its
    build is chosen at Start, unknown at load) — or ValueError naming `where` and why."""
    if (not isinstance(raw, list) or not raw or any(not isinstance(p, str) for p in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError(f"{where} must list the families the gateway translates for it, each once "
                         f"({', '.join(TRANSLATIONS)}), got {raw!r}")
    unknown = [p for p in raw if p not in TRANSLATIONS]
    if unknown:
        raise ValueError(f"{where}: {', '.join(unknown)} is not translated: the gateway translates "
                         f"{', '.join(f'{a} to {t}' for a, t in TRANSLATIONS.items())}")
    if spoken is None:
        raise ValueError(f"{where}: its build is chosen at its Start (the image matrix), so whether it answers "
                         f"{', '.join(TRANSLATIONS[p] for p in raw)} is unknown at load — translate only a server whose "
                         f"protocols the fleet file or its recipe states")
    for asked in raw:
        target = TRANSLATIONS[asked]
        for row, listed in spoken.items():
            if target not in listed:
                raise ValueError(f"{where}: {asked} is translated to {target}, and running {row} it answers "
                                 f"{', '.join(listed)} — no {target}")
            if asked in listed:
                raise ValueError(f"{where}: running {row} it answers {asked} itself — nothing to translate")
    return tuple(raw)


def effective(stated: tuple[str, ...] | None, translate: Iterable[str]) -> tuple[str, ...] | None:
    """A server's facts (`stated`) plus the word of each family its fleet entry translates — what routing reads."""
    if stated is None:
        return None
    words = tuple(w for w, (asked, target) in VIA.items() if asked in translate and target in stated
                  and asked not in stated)
    return stated + tuple(w for w in words if w not in stated)


def translation(stated: Iterable[str] | None, protocol: str | None) -> str | None:
    """The family a server whose stated protocols are `stated` is asked in for a request of `protocol`, where the
    gateway translates it (a `VIA` word stated, the family itself not) — None where it is relayed as it is."""
    if stated is None or protocol is None or protocol in stated:
        return None
    return next((target for word, (asked, target) in VIA.items() if asked == protocol and word in stated), None)


def path_of(word: str) -> str:
    """How a protocols word is reached, for a refusal's words: a family's first path; a translation's path and the
    one it is translated to."""
    if word in VIA:
        asked, target = VIA[word]
        return f"{PATHS[asked][0]}, translated to {PATHS[target][0]}"
    return PATHS[word][0]


def refusal(model: str, protocol: str, servers: Mapping[str, tuple[Iterable[str], str | None]],
            path: str | None = None) -> str:
    """The 400's words: `model` is served only by `servers` ({name: (its protocols, its build — None: nothing states
    it)}), none of which answers `protocol` — naming each server, its build and the paths it does answer, and the
    `path` that was asked (None: the protocol's first)."""
    asked = (path or PATHS[protocol][0]).split("?", 1)[0]
    answers = "; ".join(
        f"{name}{f' (build {build})' if build else ''} "
        + (f"answers {', '.join(f'{p} ({path_of(p)})' for p in ps)}" if ps
           else "states no protocol for the model it serves now")
        for name, (ps, build) in ((n, (tuple(v[0]), v[1])) for n, v in servers.items()))
    return (f"model {model!r} is not served over {protocol} ({asked}): {answers} — its build has no "
            f"{asked}; the gateway translates no protocol, so ask on a path it answers")
