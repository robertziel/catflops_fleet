"""ANTHROPIC MESSAGES THROUGH AN OPENAI CHAT BUILD — the gateway's one protocol translation, given only to a server the
FLEET opts in (`translate: [anthropic_messages]`, fleet.py / protocols.py; docs/design/load-balancers.md §5, option B).

WHY IT EXISTS (2026-12-04). The operator's key model is Qwen3.8 27B on TensorFold build mia27b (TensorFold
v0.6.0, whose server/http.py routes /v1/chat/completions, /v1/completions and the Responses API and answers any other
path 404). Claude Code and the operator's other services speak Anthropic `POST /v1/messages`, so every one of their
turns was refused 400 `protocol_not_served`. The design (§5) had kept this as "only as an explicit per-server opt-in,
own slice, own goldens"; this module is that slice.

IT IS NOT A FALLBACK. A fallback substitutes something else when the asked-for thing is down. This is the SAME
request to the SAME model, re-spelled in the API its server answers — and only for a server the fleet file opts in
(a deployment's choice; the loader refuses it unless the server answers openai_chat); every other server is refused
exactly as before. A loose request (no model: the web chat) that the load balancer gives such a server is
translated the same way. Within it the rule is FAITHFUL OR
REFUSED: each Anthropic field either maps to an exact OpenAI equivalent, or the request is refused 400 naming the
field (`Refused`). Nothing is dropped silently, and nothing the backend says is guessed at on the way back
(`BackendShape`).

THE REQUEST (`translate_request`), Anthropic → OpenAI chat:

  model, max_tokens, stream                         the same names (`stream` adds `stream_options.include_usage`,
                                                    the only way an OpenAI stream reports usage)
  temperature, top_p (0-1), top_k (an integer ≥ 0)   the same names, type- and range-checked as Anthropic checks
                                                    them (top_k: the OpenAI-dialect extension vLLM, SGLang and
                                                    TensorFold read — TensorFold server/request_options.py)
  priority                                          ONLY from the X-Priority header (router.priority_of), passed
                                                    apart; a `priority` in the body is refused
  metadata.user_id                                  `user`, OpenAI's end-user id
  stop_sequences                                    [] maps; any stop is REFUSED: an OpenAI answer says finish
                                                    `stop` but never WHICH stop matched (TensorFold's has no
                                                    matched-stop field), so stop_reason `stop_sequence` and
                                                    `stop_sequence` could not be stated
  system (string or text blocks)                    the leading system message: a string, or the blocks as text
                                                    parts — the backend joins parts as it does for its own clients
  messages, role system (mid-conversation, beta)    a system message in place
  messages, user: text / image                      text / image_url parts: a base64 image of png, jpeg, gif or
                                                    webp, its data checked as base64, → a data: URL. A url image is
                                                    REFUSED: Anthropic fetches it on its side; handed on, the engine
                                                    would fetch a caller-chosen address inside the fleet (SSRF). A
                                                    build without vision refuses the image itself (TensorFold: "this
                                                    server accepts text parts only"), relayed as a 400
  tool names, tool_choice.name, strict, input_schema, output_config.effort, metadata.user_id
                                                    type-checked (names: 1-128 of A-Z a-z 0-9 _ -), else refused
  messages, user: tool_result                       a `tool` message, `tool_call_id` = `tool_use_id` unchanged; its
                                                    content a string or text parts. They must come first in the
                                                    message (Anthropic's own rule): the OpenAI tool messages follow
                                                    the assistant's calls directly
  messages, assistant: text / thinking / tool_use   content parts / `reasoning_content` (what Qwen's template renders
                                                    for a past turn) / `tool_calls` with the id unchanged and `input`
                                                    as JSON arguments. One thinking block per message; text after a
                                                    tool_use is refused (an OpenAI assistant message holds its text
                                                    before its calls, so the order could not be kept)
  tools (custom)                                    functions: name, description, input_schema → parameters, strict
  tools[].defer_loading (Claude Code's tool search) a deferred tool is NOT in the model's context until loaded, so
                                                    it is left out of the OpenAI tools until a `tool_reference` in a
                                                    tool_result loads it; from then on it is in them (callable). A
                                                    tool_reference reads as the loaded tools' definitions, one
                                                    <function>{description, name, parameters}</function> line each
                                                    in a <functions> block — what Anthropic expands it into, and the
                                                    form Claude Code's own ToolSearch tool promises its result in
                                                    (captured 2026-12-04: ToolSearch is a client tool; it answers
                                                    with tool_reference blocks; deferred tools carry defer_loading)
  tool_choice auto / any / tool / none              "auto" / "required" / a named function / "none";
  disable_parallel_tool_use                         `parallel_tool_calls` = its negation
  thinking enabled / adaptive / disabled            `chat_template_kwargs.enable_thinking` true / true / false (the
                                                    template's own switch); enabled's `budget_tokens` →
                                                    `thinking_budget` (TensorFold's budget field). Adaptive is
                                                    thinking on with the engine's own budget: the model decides how
                                                    long it thinks
  thinking absent                                   no effort either: `enable_thinking` false — Anthropic's default is
                                                    no thinking, Qwen's template's is thinking. With an effort (the
                                                    web chat): the effort alone, its level decides (TensorFold
                                                    thinking_fields). Claude Code states `thinking` when it wants it
  thinking.display                                  `omitted` returns thinking blocks without their text (exactly);
                                                    `summarized`, `updates`, `highlights` return the FULL reasoning —
                                                    more than asked, nothing dropped: the fleet's SGLang adapter does
                                                    the same (deploy/images/sglang/test_anthropic_thinking_display.py)
  output_config.effort                              `reasoning_effort` (after the gateway's own effort ladder,
                                                    router.rewrite_effort)
  context_management                                only `clear_thinking_20251015` with `keep: "all"` — Claude Code's
                                                    default, which clears nothing — maps (to nothing to do); any
                                                    other edit would change the prompt server-side: refused
  cache_control (anywhere it may stand)             accepted with no field: a prompt-caching hint. The engine's
                                                    prefix cache is automatic, and what it reused is reported back
                                                    (`cache_read_input_tokens`)
  thinking.signature (in history)                   accepted with no field: it is Anthropic's integrity token for its
                                                    own thinking; the translation emits "" and the backend has no use
                                                    for it
  tool_result.is_error                              accepted with no field: OpenAI tool messages carry no error flag,
                                                    and the template renders the result text alone — the error is in
                                                    that text (Claude Code wraps it in <tool_use_error>)
  a final assistant message (a prefill)             REFUSED: Anthropic continues it; an OpenAI chat server answers
                                                    after it as a new turn (TensorFold has no continue-final-message)
  anything else                                     REFUSED, naming it: server tools (web_search when the gateway
                                                    does not answer it itself, bash, text_editor, …), documents,
                                                    citations, redacted thinking, file sources, service_tier,
                                                    container, mcp_servers, output_config.format, unknown keys

THE REPLY: a completion → a message (`message_reply`): the backend's id with Anthropic's `msg_` prefix (its
`chatcmpl-` dropped) and its model; content = a thinking block from
`reasoning_content`, a text block from `content`, a tool_use block per tool call (id and name unchanged, arguments
parsed); finish_reason stop / length / tool_calls / content_filter → stop_reason end_turn / max_tokens / tool_use /
refusal; usage → input_tokens (prompt − cached), cache_read_input_tokens (cached), output_tokens. A stream is
translated CHUNK BY CHUNK as it arrives (`StreamTranslator`) — nothing is held for the end: the first chunk opens
`message_start`, each delta becomes a content_block_start/delta/stop, and `[DONE]` closes with `message_delta`
(stop_reason, usage) and `message_stop`. `message_start` states `input_tokens: null`: an OpenAI stream says its
prompt size only at its end, so it is said there (message_delta's usage), never invented at the start. A backend
error — a status, or an error chunk mid-stream — becomes Anthropic's error shape, keeping the status
(`error_reply`). A stream cut before `[DONE]` ends without `message_stop`, as the relay presents any cut answer.

`TranslatedResponse` puts all of it behind the http.client response interface the relay reads, so the relay's own
machinery — keepalives through silence, the kill, the usage tap, the mid-stream error event — runs unchanged.

`/v1/messages/count_tokens` is NOT translated: OpenAI chat has no token-count route, and the 27B's build has no
/tokenize either; it is refused naming why (proxy.py).

THE BACKEND IS NOT TRUSTED EITHER: every field read off its answer is shape-checked (`BackendShape`: a 502, or an
`error` event mid-stream — never an exception in the relay); one non-streamed body or one stream event may hold at
most MAX_BACKEND_BYTES; after `[DONE]` or a translated error its response is closed and not read again.

Stdlib only.
"""
from __future__ import annotations

import base64
import binascii
import json
import re
from dataclasses import dataclass


#: What the backend's error text is followed by, so a client reading it knows whose words they are.
BACKEND_SAYS = "the backend's /v1/chat/completions answer, translated by the gateway"
STREAM_SAYS = "the backend's /v1/chat/completions stream, translated by the gateway"


class Refused(ValueError):
    """An Anthropic field with no exact OpenAI mapping: the request is refused 400, naming `field`."""

    def __init__(self, field: str, why: str) -> None:
        self.field = field
        super().__init__(f"{field}: {why} — this server answers openai_chat and is reached by the gateway's "
                         f"translation (fleet `translate: [anthropic_messages]`), which maps every field exactly or "
                         f"refuses it")


class BackendShape(ValueError):
    """A backend answer the translation cannot state in Anthropic terms without guessing."""


@dataclass(frozen=True)
class Translation:
    """`translate_request`'s answer: the OpenAI chat body, and whether thinking text is withheld (display omitted)."""

    chat: dict
    omit_thinking: bool
    #: `chat` encoded once — the bytes sent (bounded by MAX_TRANSLATED_BYTES)
    body: bytes = b""


#: The most bytes one backend answer — a non-streamed body, or one stream event — may hold (`BackendShape` past it):
#: a reply is text, and a backend that sends more than this is broken or hostile; the relay never holds it unbounded.
MAX_BACKEND_BYTES = 8 * 1024 * 1024
#: The most characters of a backend's error text reflected to the client (`_cut`), whichever shape it came in — a JSON
#: error's message, a stream chunk's error, a body that is no JSON: enough to diagnose, never the backend's whole body.
MAX_ERROR_CHARS = 2000
#: The most bytes a TRANSLATED request may hold (`Refused` past it) — the request side's MAX_BACKEND_BYTES. A
#: translation re-spells a request, so its body is about the client's; the one place it can grow is a tool_reference
#: expanding to its tool's definition, rendered once per request (`_Refs`) — this bounds what is left, whatever a
#: body tries: the gateway holds the translated body (and the prompt count's copy of it) in memory per turn.
MAX_TRANSLATED_BYTES = 16 * 1024 * 1024
#: The most tools one request may carry, and the most bytes one tool's input_schema may hold — each refused by name.
#: Claude Code with many MCP servers sends a few hundred; a schema is a page of JSON.
MAX_TOOLS = 1024
MAX_SCHEMA_BYTES = 1024 * 1024

_TOP = ("model", "max_tokens", "messages", "system", "metadata", "stop_sequences", "stream", "temperature", "top_p",
        "top_k", "tools", "tool_choice", "thinking", "output_config", "context_management")
#: Anthropic's ranges for the sampling fields (its Messages API), each passed under the same OpenAI name.
_RANGES = {"temperature": (0.0, 1.0), "top_p": (0.0, 1.0)}
#: The effort words a request may carry after the gateway's own ladder (router.rewrite_effort) — Anthropic's and the
#: chat templates' (TensorFold request_options.EFFORTS).
_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
#: Anthropic's tool-name rule; a tool_choice names one the same way.
_TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,128}")
#: The image types Anthropic takes, and so the only ones a data: URL is built for.
_IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")
_BASE64 = re.compile(rb"[A-Za-z0-9+/]*={0,2}")
_STOPS = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use", "function_call": "tool_use",
          "content_filter": "refusal"}
_DISPLAYS = ("summarized", "omitted", "updates", "highlights")


def _keys(where: str, obj: dict, allowed: tuple[str, ...]) -> None:
    extra = next((k for k in obj if k not in allowed), None)
    if extra is not None:
        raise Refused(f"{where}.{extra}" if where else extra, "no OpenAI chat field carries it")


def _dict(where: str, v) -> dict:
    if not isinstance(v, dict):
        raise Refused(where, f"must be an object, got {type(v).__name__}")
    return v


def _text_part(where: str, block: dict) -> dict:
    _keys(where, block, ("type", "text", "cache_control", "citations"))
    if block.get("citations"):
        raise Refused(f"{where}.citations", "OpenAI chat has no citations")
    if not isinstance(block.get("text"), str):
        raise Refused(f"{where}.text", "must be a string")
    return {"type": "text", "text": block["text"]}


def _image_part(where: str, block: dict) -> dict:
    _keys(where, block, ("type", "source", "cache_control"))
    source = _dict(f"{where}.source", block.get("source"))
    kind = source.get("type")
    if kind != "base64":
        # a url image is fetched by ANTHROPIC on its side; handed on, the ENGINE would fetch an address the caller
        # chose, from inside the fleet (SSRF) — not the same request, so refused
        raise Refused(f"{where}.source.type", f"{kind!r}: only a base64 image is carried (a url image would be "
                                             f"fetched by the engine, inside the fleet)")
    _keys(f"{where}.source", source, ("type", "media_type", "data"))
    media = source.get("media_type")
    if media not in _IMAGE_TYPES:
        raise Refused(f"{where}.source.media_type", f"{media!r}: the image types are {', '.join(_IMAGE_TYPES)}")
    data = source.get("data")
    if not isinstance(data, str) or not data or len(data) % 4 or not _BASE64.fullmatch(data.encode("ascii", "replace")):
        raise Refused(f"{where}.source.data", "must be base64 (A-Z a-z 0-9 + / and = padding)")
    try:
        base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise Refused(f"{where}.source.data", "must be base64 (A-Z a-z 0-9 + / and = padding)") from exc
    return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}


class _Refs:
    """A request's tools by name (deferred ones included), and the ones a tool_reference has already rendered: each
    tool's definition is shown ONCE per request — a later reference names it (`_references`), so a body of many
    small references cannot expand into many copies of a large schema."""

    def __init__(self, defs: dict) -> None:
        self.defs, self.rendered = defs, set()


def _texts(where: str, content, defs: "_Refs | None" = None) -> str | list:
    """A system message's or a tool result's content: a string, or text blocks as text parts. In a tool result
    (`defs`: the request's tools, `_Refs`) a run of `tool_reference` blocks is the referenced tools' definitions,
    one <function> line each inside a <functions> block (`_references`)."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise Refused(where, "must be a string or a list of text blocks")
    parts, refs = [], []
    for i, block in enumerate(content):
        block = _dict(f"{where}[{i}]", block)
        if defs is not None and block.get("type") == "tool_reference":
            _keys(f"{where}[{i}]", block, ("type", "tool_name", "cache_control"))
            if block.get("tool_name") not in defs.defs:
                raise Refused(f"{where}[{i}].tool_name", f"{block.get('tool_name')!r} is none of the request's tools")
            refs.append(block["tool_name"])
            continue
        if refs:
            parts.append(_references(refs, defs))
            refs = []
        if block.get("type") != "text":
            raise Refused(f"{where}[{i}]", f"a {block.get('type')!r} block: only text is carried here")
        parts.append(_text_part(f"{where}[{i}]", block))
    if refs:
        parts.append(_references(refs, defs))
    return parts


def _references(names: list[str], refs: "_Refs") -> dict:
    """Loaded tools as their definitions — the form Claude Code's ToolSearch promises its result in ("each matched
    tool appears as one <function>{"description": "...", "name": "...", "parameters": {...}}</function> line inside
    the <functions> block"): what Anthropic expands a tool_reference into, said in text. A tool already rendered in
    this request is named, not expanded again. `<` and `>` are escaped inside the JSON (still valid JSON, the text
    unchanged when parsed), so no description can close the markup early."""
    lines = []
    for name in names:
        if name in refs.rendered:
            lines.append(f"({name} is loaded: its definition is above)")
            continue
        refs.rendered.add(name)
        fn = refs.defs[name]
        line = json.dumps({"description": fn.get("description", ""), "name": fn["name"],
                           "parameters": fn["parameters"]}).replace("<", "\\u003c").replace(">", "\\u003e")
        lines.append(f"<function>{line}</function>")
    return {"type": "text", "text": "<functions>\n" + "\n".join(lines) + "\n</functions>"}


def _loaded(messages) -> set[str]:
    """The deferred tools a tool_reference has loaded anywhere in the conversation (by name)."""
    names = set()
    for m in messages if isinstance(messages, list) else ():
        for block in (m.get("content") if isinstance(m, dict) and isinstance(m.get("content"), list) else ()):
            if isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                names.update(r.get("tool_name") for r in block["content"]
                             if isinstance(r, dict) and r.get("type") == "tool_reference")
    return names


def _user(where: str, content, defs: "_Refs") -> list[dict]:
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    if not isinstance(content, list):
        raise Refused(f"{where}.content", "must be a string or a list of blocks")
    out, parts = [], []
    for i, block in enumerate(content):
        at = f"{where}.content[{i}]"
        block = _dict(at, block)
        kind = block.get("type")
        if kind == "tool_result":
            if parts:
                raise Refused(at, "a tool_result after other content: tool results come first in a user message")
            _keys(at, block, ("type", "tool_use_id", "content", "is_error", "cache_control"))
            if not isinstance(block.get("tool_use_id"), str):
                raise Refused(f"{at}.tool_use_id", "must be a string")
            out.append({"role": "tool", "tool_call_id": block["tool_use_id"],
                        "content": _texts(f"{at}.content", block.get("content", ""), defs)})
        elif kind == "text":
            parts.append(_text_part(at, block))
        elif kind == "image":
            parts.append(_image_part(at, block))
        else:
            raise Refused(at, f"a {kind!r} block has no OpenAI chat equivalent")
    if parts:
        out.append({"role": "user", "content": parts})
    return out


def _assistant(where: str, content) -> dict:
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    if not isinstance(content, list):
        raise Refused(f"{where}.content", "must be a string or a list of blocks")
    parts, calls, reasoning = [], [], None
    for i, block in enumerate(content):
        at = f"{where}.content[{i}]"
        block = _dict(at, block)
        kind = block.get("type")
        if kind == "text":
            if calls:
                raise Refused(at, "text after a tool_use: an OpenAI assistant message holds its text before its "
                                  "calls, so this order cannot be kept")
            parts.append(_text_part(at, block))
        elif kind == "thinking":
            if reasoning is not None:
                raise Refused(at, "a second thinking block: an OpenAI assistant message has one reasoning_content")
            _keys(at, block, ("type", "thinking", "signature"))
            if not isinstance(block.get("thinking"), str):
                raise Refused(f"{at}.thinking", "must be a string")
            reasoning = block["thinking"]
        elif kind == "tool_use":
            _keys(at, block, ("type", "id", "name", "input", "cache_control"))
            if not isinstance(block.get("id"), str) or not isinstance(block.get("name"), str):
                raise Refused(at, "a tool_use needs a string id and name")
            if not isinstance(block.get("input", {}), dict):
                raise Refused(f"{at}.input", "a tool_use's input is an object")
            calls.append({"id": block["id"], "type": "function",
                          "function": {"name": block["name"], "arguments": json.dumps(block.get("input", {}))}})
        else:
            raise Refused(at, f"a {kind!r} block has no OpenAI chat equivalent")
    msg: dict = {"role": "assistant", "content": parts or None}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    if calls:
        msg["tool_calls"] = calls
    return msg


def _tools(tools, loaded: set[str]) -> tuple[list[dict], "_Refs"]:
    """(the OpenAI tools the model has, every tool's function by name). A `defer_loading` tool is in the model's
    tools only once a tool_reference loaded it (`loaded`) — "not loaded" is exactly "not in its context"."""
    if not isinstance(tools, list):
        raise Refused("tools", "must be a list")
    if len(tools) > MAX_TOOLS:
        raise Refused("tools", f"{len(tools)} tools: at most {MAX_TOOLS}")
    out, defs = [], {}
    for i, tool in enumerate(tools):
        at = f"tools[{i}]"
        tool = _dict(at, tool)
        if tool.get("type", "custom") != "custom":
            raise Refused(f"{at}.type", f"{tool.get('type')!r} is a server tool: the backend runs no tools, only "
                                        f"the caller's own (custom) ones")
        _keys(at, tool, ("type", "name", "description", "input_schema", "cache_control", "strict", "defer_loading"))
        if not isinstance(tool.get("defer_loading", False), bool):
            raise Refused(f"{at}.defer_loading", "must be true or false")
        fn: dict = {"name": _name(f"{at}.name", tool.get("name"))}
        if "description" in tool:
            if not isinstance(tool["description"], str):
                raise Refused(f"{at}.description", "must be a string")
            fn["description"] = tool["description"]
        if not isinstance(tool.get("input_schema"), dict):
            raise Refused(f"{at}.input_schema", "a tool needs its input_schema: a JSON Schema object")
        if len(json.dumps(tool["input_schema"])) > MAX_SCHEMA_BYTES:
            raise Refused(f"{at}.input_schema", f"over {MAX_SCHEMA_BYTES} bytes")
        fn["parameters"] = tool["input_schema"]
        if "strict" in tool:
            if not isinstance(tool["strict"], bool):
                raise Refused(f"{at}.strict", "must be true or false")
            fn["strict"] = tool["strict"]
        defs[fn["name"]] = fn
        if not tool.get("defer_loading") or fn["name"] in loaded:
            out.append({"type": "function", "function": fn})
    return out, _Refs(defs)


def _name(where: str, name) -> str:
    if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
        raise Refused(where, "a tool name is 1-128 of A-Z a-z 0-9 _ -")
    return name


def _number(key: str, value):
    """A sampling field, type- and range-checked as Anthropic checks it."""
    if key == "top_k":
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise Refused(key, "must be a non-negative integer")
        return value
    low, high = _RANGES[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not low <= value <= high:
        raise Refused(key, f"must be a number from {low:g} to {high:g}")
    return value


def _tool_choice(choice, offered: set[str], refs: "_Refs") -> dict:
    choice = _dict("tool_choice", choice)
    kind = choice.get("type")
    out: dict = {}
    if kind in ("auto", "any", "none"):
        _keys("tool_choice", choice, ("type", "disable_parallel_tool_use") if kind != "none" else ("type",))
        out["tool_choice"] = {"auto": "auto", "any": "required", "none": "none"}[kind]
    elif kind == "tool":
        _keys("tool_choice", choice, ("type", "name", "disable_parallel_tool_use"))
        name = _name("tool_choice.name", choice.get("name"))
        if name not in offered:
            raise Refused("tool_choice.name", f"{name!r} is not loaded: a deferred tool no tool_reference has loaded"
                          if name in refs.defs else f"{name!r} is none of the request's tools")
        out["tool_choice"] = {"type": "function", "function": {"name": name}}
    else:
        raise Refused("tool_choice.type", f"{kind!r}: the tool choices are auto, any, tool and none")
    if "disable_parallel_tool_use" in choice:
        if not isinstance(choice["disable_parallel_tool_use"], bool):
            raise Refused("tool_choice.disable_parallel_tool_use", "must be true or false")
        out["parallel_tool_calls"] = not choice["disable_parallel_tool_use"]
    return out


def _thinking(thinking) -> tuple[dict, bool]:
    thinking = _dict("thinking", thinking)
    kind = thinking.get("type")
    if kind == "disabled":
        _keys("thinking", thinking, ("type",))
        return {"chat_template_kwargs": {"enable_thinking": False}}, False
    if kind not in ("enabled", "adaptive"):
        raise Refused("thinking.type", f"{kind!r}: the thinking types are enabled, adaptive and disabled")
    _keys("thinking", thinking, ("type", "display") + (("budget_tokens",) if kind == "enabled" else ()))
    display = thinking.get("display", "summarized")
    if display not in _DISPLAYS:
        raise Refused("thinking.display", f"{display!r}: the displays are {', '.join(_DISPLAYS)}")
    out: dict = {"chat_template_kwargs": {"enable_thinking": True}}
    if kind == "enabled":
        budget = thinking.get("budget_tokens")
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
            raise Refused("thinking.budget_tokens", "enabled thinking needs a positive integer budget")
        out["thinking_budget"] = budget
    return out, display == "omitted"


def _context_management(cm) -> None:
    cm = _dict("context_management", cm)
    _keys("context_management", cm, ("edits",))
    edits = cm.get("edits", [])
    if not isinstance(edits, list):
        raise Refused("context_management.edits", "must be a list")
    for i, edit in enumerate(edits):
        if edit != {"type": "clear_thinking_20251015", "keep": "all"}:
            raise Refused(f"context_management.edits[{i}]", "only clear_thinking keeping all (which clears nothing) "
                                                            "maps: any other edit changes the prompt server-side")


def translate_request(body: dict, priority: int | None = None) -> Translation:
    """The OpenAI chat body for Anthropic messages request `body`, or `Refused` naming the first field with no exact
    mapping. `body` is not modified. `priority`: the caller's X-Priority (router.priority_of), the ONLY source of the
    engine's `priority` — a `priority` in the body itself is refused (its own key, never forwarded unchecked)."""
    if not isinstance(body, dict):
        raise Refused("(body)", "must be a JSON object")
    if "priority" in body:
        raise Refused("priority", "the X-Priority header sets a turn's priority; the body may not")
    _keys("", body, _TOP)
    max_tokens = body.get("max_tokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise Refused("max_tokens", "is required: a positive integer")
    chat: dict = {"model": body.get("model"), "max_tokens": max_tokens}
    if "metadata" in body:
        meta = _dict("metadata", body["metadata"])
        _keys("metadata", meta, ("user_id",))
        if meta.get("user_id") is not None:
            if not isinstance(meta["user_id"], str):
                raise Refused("metadata.user_id", "must be a string")
            chat["user"] = meta["user_id"]
    if body.get("stop_sequences"):
        raise Refused("stop_sequences", "an OpenAI answer says it stopped but never which stop matched, so "
                                        "stop_reason stop_sequence could not be stated")
    omit = False
    if "thinking" in body:
        fields, omit = _thinking(body["thinking"])
        chat.update(fields)
    if "output_config" in body:
        oc = _dict("output_config", body["output_config"])
        _keys("output_config", oc, ("effort",))
        if "effort" in oc:
            if not isinstance(oc["effort"], str) or oc["effort"] not in _EFFORTS:
                raise Refused("output_config.effort", f"{oc['effort']!r}: the efforts are {', '.join(_EFFORTS)}")
            chat["reasoning_effort"] = oc["effort"]
    if "thinking" not in body and "reasoning_effort" not in chat:
        # ANTHROPIC'S DEFAULT is no extended thinking; Qwen's template thinks unless told not to — so the absent field
        # is said explicitly. An effort without `thinking` (the web chat's turn) is the effort alone: the template's
        # switch follows it (TensorFold request_options.thinking_fields: enable_thinking = effort != "none").
        chat["chat_template_kwargs"] = {"enable_thinking": False}
    if "context_management" in body:
        _context_management(body["context_management"])
    for key in ("temperature", "top_p", "top_k"):
        if key in body:
            chat[key] = _number(key, body[key])
    if priority is not None:
        chat["priority"] = priority
    if "stream" in body:
        if not isinstance(body["stream"], bool):
            raise Refused("stream", "must be true or false")
        chat["stream"] = body["stream"]
        if body["stream"]:
            chat["stream_options"] = {"include_usage": True}
    defs = _Refs({})
    if "tools" in body:
        chat["tools"], defs = _tools(body["tools"], _loaded(body.get("messages")))
        if not chat["tools"]:
            # every tool deferred and none loaded: the model has NO tools — the field left out, as a request
            # without tools (an empty list is not read the same by every engine)
            del chat["tools"]
    if "tool_choice" in body:
        chat.update(_tool_choice(body["tool_choice"], {t["function"]["name"] for t in chat.get("tools", ())},
                                 defs))
    messages = []
    if "system" in body:
        messages.append({"role": "system", "content": _texts("system", body["system"])})
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise Refused("messages", "must be a non-empty list")
    for i, m in enumerate(raw):
        at = f"messages[{i}]"
        m = _dict(at, m)
        _keys(at, m, ("role", "content"))
        role = m.get("role")
        if role == "user":
            messages.extend(_user(at, m.get("content"), defs))
        elif role == "assistant":
            messages.append(_assistant(at, m.get("content")))
        elif role == "system":
            messages.append({"role": "system", "content": _texts(f"{at}.content", m.get("content"))})
        else:
            raise Refused(f"{at}.role", f"{role!r}: the roles are user, assistant and system")
    if raw[-1].get("role") == "assistant":
        raise Refused(f"messages[{len(raw) - 1}]", "a final assistant message is a prefill Anthropic continues; the "
                                                   "OpenAI chat API answers after it as a new turn, never continuing "
                                                   "it, so this server cannot continue a final assistant message")
    chat["messages"] = messages
    encoded = json.dumps(chat).encode()
    if len(encoded) > MAX_TRANSLATED_BYTES:
        raise Refused("(body)", f"the translated request is {len(encoded)} bytes: at most {MAX_TRANSLATED_BYTES}")
    return Translation(chat, omit, encoded)


# ── the reply ────────────────────────────────────────────────────────────────────────────────────

def _usage(usage) -> dict:
    """OpenAI usage → Anthropic's: the prompt less what the engine's prefix cache served, that cached part, the
    completion."""
    if not isinstance(usage, dict) or not _count(usage.get("prompt_tokens")) \
            or not _count(usage.get("completion_tokens")):
        raise BackendShape(f"the backend's usage is missing or not counts: {str(usage)[:200]}")
    details = usage.get("prompt_tokens_details")
    if details is not None and not isinstance(details, dict):
        raise BackendShape(f"the backend's prompt_tokens_details is not an object: {str(details)[:200]}")
    cached = (details or {}).get("cached_tokens")
    if cached is not None and not (_count(cached) and cached <= usage["prompt_tokens"]):
        raise BackendShape(f"the backend's cached_tokens {str(cached)[:40]} is not a count within its prompt "
                           f"({usage['prompt_tokens']})")
    out = {"input_tokens": usage["prompt_tokens"] - (cached or 0)}
    if isinstance(cached, int):
        out["cache_read_input_tokens"] = cached
    out["output_tokens"] = usage["completion_tokens"]
    return out


def _count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _text(where: str, v) -> str | None:
    """A backend string field: a string, or absent (None) — anything else is `BackendShape`."""
    if v is not None and not isinstance(v, str):
        raise BackendShape(f"the backend's {where} is not a string: {str(v)[:200]}")
    return v


def _message_id(backend_id) -> str | None:
    """Anthropic's `msg_` prefix on the backend's own id — its `chatcmpl-` dropped, the rest unchanged, so the
    backend's id is still read off it. Clients key on the prefix; nothing in the gateway keys on the id. None stays
    None (no id given is not invented)."""
    if backend_id is None:
        return None
    if not isinstance(backend_id, str):
        raise BackendShape(f"the backend's id is not a string: {str(backend_id)[:80]}")
    return "msg_" + (backend_id[len("chatcmpl-"):] if backend_id.startswith("chatcmpl-") else backend_id)


def _stop_reason(finish) -> str:
    if not isinstance(finish, str) or finish not in _STOPS:
        raise BackendShape(f"the backend's finish_reason {finish!r} is none of {', '.join(_STOPS)}")
    return _STOPS[finish]


def _arguments(raw) -> dict:
    """A tool call's arguments object. "" (or none) is the empty object: a call with no arguments streams only its
    opening fragment, `"arguments": ""` (TensorFold server/tools.py stream_tool_call_deltas sends a second fragment
    only for non-empty arguments)."""
    if raw in (None, ""):
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise BackendShape(f"a tool call's arguments are not JSON: {raw!r:.200}") from exc
    if not isinstance(parsed, dict):
        raise BackendShape(f"a tool call's arguments are not a JSON object: {raw!r:.200}")
    return parsed


def _reasoning(delta: dict) -> str | None:
    """A message's or delta's reasoning text: `reasoning_content` (TensorFold http.py, SGLang) or `reasoning` (vLLM's
    newer spelling — its chat stream's deltas, tests/fixtures/throughput/cluster-chat-stream-usage.body, read by
    tests/test_queue_wait.py)."""
    key = "reasoning_content" if delta.get("reasoning_content") is not None else "reasoning"
    return _text(key, delta.get(key))


def message_reply(chat: dict, *, omit_thinking: bool = False) -> dict:
    """The Anthropic message for OpenAI chat completion `chat`, or `BackendShape`."""
    choices = chat.get("choices") if isinstance(chat, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    msg = choice.get("message") if isinstance(choice, dict) else None
    if not isinstance(msg, dict):
        raise BackendShape(f"the backend's completion has no choices[0].message object: {str(chat)[:200]}")
    content = []
    reasoning = _reasoning(msg)
    if reasoning:
        content.append({"type": "thinking", "thinking": "" if omit_thinking else reasoning, "signature": ""})
    if _text("content", msg.get("content")):
        content.append({"type": "text", "text": msg["content"]})
    calls = msg.get("tool_calls")
    if calls is not None and not isinstance(calls, list):
        raise BackendShape(f"the backend's tool_calls is not a list: {str(calls)[:200]}")
    for i, call in enumerate(calls or ()):
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict) or not isinstance(call.get("id"), str) or not isinstance(fn.get("name"), str):
            raise BackendShape(f"the backend's tool_calls[{i}] has no string id and function name: {str(call)[:200]}")
        content.append({"type": "tool_use", "id": call["id"], "name": fn["name"],
                        "input": _arguments(_text(f"tool_calls[{i}].arguments", fn.get("arguments")))})
    return {"id": _message_id(chat.get("id")), "type": "message", "role": "assistant", "model": chat.get("model"),
            "content": content, "stop_reason": _stop_reason(choice.get("finish_reason")), "stop_sequence": None,
            "usage": _usage(chat.get("usage"))}


_ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                404: "not_found_error", 413: "request_too_large", 429: "rate_limit_error",
                503: "overloaded_error", 529: "overloaded_error"}


def _error_type(status: int) -> str:
    return _ERROR_TYPES.get(status, "api_error" if status >= 500 else "invalid_request_error")


def _cut(text: str) -> str:
    """`text` at most MAX_ERROR_CHARS, a cut marked with "…"."""
    return text if len(text) <= MAX_ERROR_CHARS else text[:MAX_ERROR_CHARS] + "…"


def _error_text(raw: bytes) -> str:
    try:
        said = json.loads(raw)
        err = said.get("error") if isinstance(said, dict) else None
        message = err.get("message") if isinstance(err, dict) else (err if isinstance(err, str) else None)
        if isinstance(message, str) and message:
            return _cut(message)
    except ValueError:
        pass
    return _cut(raw.decode("utf-8", "replace").strip()) or "(no body)"


def error_reply(status: int, raw: bytes) -> bytes:
    """Anthropic's error body for a backend answer of `status` with body `raw` — the status is kept."""
    return json.dumps({"type": "error", "error": {"type": _error_type(status),
                                                  "message": f"{_error_text(raw)} ({BACKEND_SAYS})"}}).encode()


# ── the stream ───────────────────────────────────────────────────────────────────────────────────

def _event(kind: str, data: dict) -> bytes:
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode()


class StreamTranslator:
    """An OpenAI chat SSE stream in, Anthropic message events out, chunk by chunk: `feed` returns the events the
    bytes so far complete (never held for the end); `close` at the stream's end. After `[DONE]` or an error the
    rest is ignored."""

    def __init__(self, *, omit_thinking: bool = False) -> None:
        self._buf = b""
        self._omit = omit_thinking
        self._started = False
        self._index = -1                 # the open block's index; blocks are numbered in order
        self._open: object = None        # "thinking", "text", ("tool", openai index), or None
        self._tools_seen: set[int] = set()
        self._held = ""                  # whitespace content said while a tool call was open (_flush_held)
        self._finish = None
        self._usage = None
        self._over = False

    def feed(self, data: bytes) -> bytes:
        if self._over:
            return b""
        self._buf += data.replace(b"\r\n", b"\n")
        out = []
        while not self._over:
            end = self._buf.find(b"\n\n")
            if end == -1:
                if len(self._buf) > MAX_BACKEND_BYTES:
                    self._buf = b""
                    out.append(self._fail(f"one event exceeds {MAX_BACKEND_BYTES} bytes"))
                break
            raw, self._buf = self._buf[:end], self._buf[end + 2:]
            try:
                out.append(self._one(raw))
            except BackendShape as exc:
                out.append(self._fail(str(exc)))
        if self._over:
            self._buf = b""
        return b"".join(out)

    @property
    def over(self) -> bool:
        """Whether the stream is finished — `[DONE]` translated, or an error said: nothing more is read."""
        return self._over

    def close(self) -> bytes:
        """The stream ended (EOF). Without `[DONE]` it was cut: nothing is added — a cut answer is never presented
        as whole."""
        self._over = True
        return b""

    def _one(self, raw: bytes) -> bytes:
        data = b"\n".join(line[5:].lstrip() for line in raw.split(b"\n") if line.startswith(b"data:"))
        if not data:
            return b""                              # a comment or keepalive: nothing to say
        if data == b"[DONE]":
            return self._done()
        try:
            chunk = json.loads(data)
        except ValueError:
            return self._fail(f"a chunk that is not JSON: {data[:200]!r}")
        if not isinstance(chunk, dict):
            return self._fail(f"a chunk that is not an object: {data[:200]!r}")
        if chunk.get("error") is not None:
            err = chunk["error"]
            message = err.get("message") if isinstance(err, dict) else err
            return self._error("api_error", f"{_cut(message if isinstance(message, str) else str(message))} "
                                            f"({STREAM_SAYS})")
        usage, choices = chunk.get("usage"), chunk.get("choices")
        if usage is not None and not isinstance(usage, dict):
            raise BackendShape(f"a chunk's usage is not an object: {str(usage)[:200]}")
        if choices is not None and not (isinstance(choices, list) and all(isinstance(c, dict) for c in choices)):
            raise BackendShape(f"a chunk's choices are not a list of objects: {str(choices)[:200]}")
        out = [] if self._started else [self._start(chunk)]
        if usage is not None:
            self._usage = usage
        for choice in choices or ():
            delta = choice.get("delta")
            if delta is None:
                delta = {}
            if not isinstance(delta, dict):
                raise BackendShape(f"a chunk's delta is not an object: {str(delta)[:200]}")
            reasoning = _reasoning(delta)
            if reasoning:
                out.append(self._to("thinking", {"type": "thinking", "thinking": "", "signature": ""}))
                if not self._omit:
                    out.append(self._delta({"type": "thinking_delta", "thinking": reasoning}))
            if _text("content", delta.get("content")):
                if isinstance(self._open, tuple) and not delta["content"].strip():
                    # whitespace inside an open tool call (TensorFold's tool parser, live 2026-12-04: a lone "\n"
                    # between call 0's argument fragments) is held, not a text block: opening one would close the
                    # call and its next fragment would read as an interleave. It is said after the call (_flush_held)
                    self._held += delta["content"]
                else:
                    out.append(self._to("text", {"type": "text", "text": ""}))
                    said, self._held = self._held + delta["content"], ""
                    out.append(self._delta({"type": "text_delta", "text": said}))
            calls = delta.get("tool_calls")
            if calls is not None and not (isinstance(calls, list) and all(isinstance(c, dict) for c in calls)):
                raise BackendShape(f"a chunk's tool_calls are not a list of objects: {str(calls)[:200]}")
            for call in calls or ():
                piece = self._tool(call)
                out.append(piece)
                if self._over:
                    return b"".join(out)
            if choice.get("finish_reason") is not None:
                self._finish = choice["finish_reason"]
        return b"".join(out)

    def _start(self, chunk: dict) -> bytes:
        self._started = True
        return _event("message_start", {"type": "message_start", "message": {
            "id": _message_id(chunk.get("id")), "type": "message", "role": "assistant", "model": chunk.get("model"),
            "content": [], "stop_reason": None, "stop_sequence": None,
            # the prompt's size: an OpenAI stream says it only at its end — said there (message_delta), never invented
            # here. null, not 0: a 0 is read as a MEASURED empty prompt — by the gateway's own usage tap
            # (usage_tap._message_start keeps None as unknown) and by any reader of message_start alone — and the
            # SDKs' accumulators REPLACE input_tokens from message_delta, they do not add the two
            "usage": {"input_tokens": None, "output_tokens": 0}}})

    def _stop_open(self) -> bytes:
        if self._open is None:
            return b""
        self._open = None
        return _event("content_block_stop", {"type": "content_block_stop", "index": self._index})

    def _flush_held(self) -> bytes:
        """The whitespace held inside a tool call, said as its own text block once that call is over — never dropped."""
        if not self._held:
            return b""
        said, self._held = self._held, ""
        return self._to("text", {"type": "text", "text": ""}) + self._delta({"type": "text_delta", "text": said})

    def _to(self, kind, block: dict) -> bytes:
        """Open a block of `kind` unless it is the open one."""
        if self._open == kind:
            return b""
        out = self._flush_held() if kind != "text" else b""
        if self._open == kind:
            return out
        out += self._stop_open()
        self._index += 1
        self._open = kind
        return out + _event("content_block_start", {"type": "content_block_start", "index": self._index,
                                                    "content_block": block})

    def _delta(self, delta: dict) -> bytes:
        return _event("content_block_delta", {"type": "content_block_delta", "index": self._index, "delta": delta})

    def _tool(self, call: dict) -> bytes:
        at = call.get("index", 0)
        fn = call.get("function")
        if fn is None:
            fn = {}
        if not isinstance(at, int) or isinstance(at, bool) or not isinstance(fn, dict):
            raise BackendShape(f"a tool call chunk has no integer index and function object: {str(call)[:200]}")
        _text("tool call arguments", fn.get("arguments"))
        out = b""
        if call.get("id") is not None:
            if not isinstance(call["id"], str) or not isinstance(fn.get("name"), str):
                raise BackendShape(f"a tool call starts without a string id and name: {str(call)[:200]}")
            if at in self._tools_seen:
                return self._fail(f"tool call {at} started twice")
            self._tools_seen.add(at)
            out += self._to(("tool", at), {"type": "tool_use", "id": call["id"], "name": fn.get("name"),
                                           "input": {}})
        elif self._open != ("tool", at):
            # Anthropic blocks never interleave; holding the fragments to reorder them would buffer the answer
            return self._fail(f"tool call {at}'s arguments arrived while another block was open (interleaved calls)")
        if fn.get("arguments"):
            out += self._delta({"type": "input_json_delta", "partial_json": fn["arguments"]})
        return out

    def _done(self) -> bytes:
        if not self._started:
            return self._fail("the stream ended before any chunk")
        try:
            stop = _stop_reason(self._finish)
            usage = _usage(self._usage)
        except BackendShape as exc:
            return self._fail(str(exc))
        held = self._flush_held()
        self._over = True
        return (held + self._stop_open()
                + _event("message_delta", {"type": "message_delta",
                                           "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": usage})
                + _event("message_stop", {"type": "message_stop"}))

    def _fail(self, why: str) -> bytes:
        return self._error("api_error", f"the gateway cannot translate the backend's stream: {why} ({STREAM_SAYS})")

    def _error(self, kind: str, message: str) -> bytes:
        self._over = True
        return _event("error", {"type": "error", "error": {"type": kind, "message": message}})


# ── the response the relay reads ─────────────────────────────────────────────────────────────────

_DROPPED_HEADERS = ("content-type", "content-length", "transfer-encoding")


class TranslatedResponse:
    """An http.client response from the backend's /v1/chat/completions, presented as the /v1/messages answer — the
    interface the relay reads (`status`, `reason`, `getheader(s)`, `read1`), so its machinery runs unchanged.

    A stream is translated per read (`StreamTranslator`). Any other body is read whole on the first read — it is one
    JSON document — and translated: a 200 into a message, any other status into Anthropic's error with that status.
    A 200 whose completion cannot be stated (`BackendShape`) becomes a 502 `api_error` naming why: `status` is set
    then, before the relay reads it to answer (it reads the body's first bytes before its status line)."""

    def __init__(self, resp, *, omit_thinking: bool = False) -> None:
        self._resp = resp
        self.status, self.reason = resp.status, resp.reason
        ctype = (resp.getheader("Content-Type") or "").lower()
        self._stream = (StreamTranslator(omit_thinking=omit_thinking)
                        if resp.status == 200 and "text/event-stream" in ctype else None)
        self._omit = omit_thinking
        self._body: bytes | None = None
        self._at = 0

    def getheader(self, name: str, default=None):
        low = name.lower()
        if low == "content-type":
            return "text/event-stream" if self._stream is not None else "application/json"
        if low == "content-length":
            return str(len(self._body)) if self._body is not None else default
        if low == "transfer-encoding":
            return default
        return self._resp.getheader(name, default)

    def getheaders(self) -> list[tuple[str, str]]:
        kept = [(k, v) for k, v in self._resp.getheaders() if k.lower() not in _DROPPED_HEADERS]
        kept.append(("Content-Type", self.getheader("Content-Type")))
        if self._body is not None:
            kept.append(("Content-Length", str(len(self._body))))
        return kept

    def read1(self, n: int = -1) -> bytes:
        if self._stream is not None:
            while not self._stream.over:
                chunk = self._resp.read1(n)
                if not chunk:
                    return self._stream.close()
                out = self._stream.feed(chunk)
                if self._stream.over:
                    # `[DONE]` translated, or an error said: the backend is not read again (whatever it sends after
                    # is not this answer) and its connection is closed
                    self._resp.close()
                if out:
                    return out
            return b""
        if self._body is None:
            raw = self._resp.read(MAX_BACKEND_BYTES + 1)
            self._resp.close()
            self._body = self._translate(raw)
        out = self._body[self._at:self._at + (n if n and n > 0 else len(self._body))]
        self._at += len(out)
        return out

    def read(self, n: int = -1) -> bytes:
        return self.read1(n)

    def _translate(self, raw: bytes) -> bytes:
        if self.status != 200:
            return error_reply(self.status, raw[:MAX_BACKEND_BYTES])
        try:
            if len(raw) > MAX_BACKEND_BYTES:
                raise BackendShape(f"the completion exceeds {MAX_BACKEND_BYTES} bytes")
            return json.dumps(message_reply(json.loads(raw), omit_thinking=self._omit)).encode()
        except (ValueError, BackendShape) as exc:
            self.status, self.reason = 502, "Bad Gateway"
            return json.dumps({"type": "error", "error": {"type": "api_error", "message": (
                f"the gateway cannot translate the backend's completion: {exc} ({BACKEND_SAYS})")}}).encode()
