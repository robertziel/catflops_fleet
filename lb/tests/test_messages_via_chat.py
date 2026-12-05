"""ANTHROPIC /v1/messages THROUGH AN OPENAI-ONLY BUILD — the gateway's stated translation (vllm_lb/messages_via_chat.py).

Found live 2026-12-04: the operator's key model, Qwen3.8 27B on TensorFold (build mia27b, TensorFold v0.6.0, whose
http.py serves /v1/chat/completions and no /v1/messages), was refused 400 `protocol_not_served` for every Claude Code
turn. A build — or a one-host server's fleet entry — that states `anthropic_messages_via_openai_chat` is given
Anthropic turns translated to its OpenAI chat API: the SAME request to the SAME model, field by field, and every field
with no exact mapping refused 400 naming it. Nothing is dropped silently.

The OpenAI chunks below are TensorFold v0.6.0's own shapes, read off the live gateway 2026-12-04 (`reasoning_content`
deltas, a role-only first chunk, tool calls streamed by index with the id on the first fragment, usage on the
finish chunk, `data: [DONE]`).
"""
from __future__ import annotations

from tests.error_word import code_of, said

import http.client
import json

import pytest

from tests.wiring import WIRING

from vllm_lb import messages_via_chat as mvc
from vllm_lb.messages_via_chat import Refused

# ── the request ──────────────────────────────────────────────────────────────────────────────────

#: Claude Code 2.1.288's first-turn fields (captured 2026-10-03 through a recording stub, interactive session;
#: deploy/images/sglang/test_anthropic_thinking_display.py) + a tool round trip.
CLAUDE_CODE = {
    "model": "qwen3.8:latest",
    "metadata": {"user_id": "{\"device_id\":\"d\",\"account_uuid\":\"\",\"session_id\":\"s\"}"},
    "max_tokens": 16384,
    "thinking": {"type": "adaptive", "display": "updates"},
    "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
    "output_config": {"effort": "high"},
    "stream": True,
    "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}},
               {"type": "text", "text": "Be brief."}],
    "tools": [{"name": "Bash", "description": "Run a command", "cache_control": {"type": "ephemeral"},
               "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}],
    "messages": [
        {"role": "user", "content": [{"type": "text", "text": "list the files"}]},
        {"role": "system", "content": "# Environment\n - Platform: linux"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Run ls.", "signature": ""},
            {"type": "text", "text": "Listing."},
            {"type": "tool_use", "id": "call_88fa52366e1c4395847b6da8", "name": "Bash", "input": {"command": "ls"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_88fa52366e1c4395847b6da8", "content": "a.txt\nb.txt",
             "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "and now?"}]},
    ],
}

CHAT = {
    "model": "qwen3.8:latest",
    "user": "{\"device_id\":\"d\",\"account_uuid\":\"\",\"session_id\":\"s\"}",
    "max_tokens": 16384,
    "chat_template_kwargs": {"enable_thinking": True},
    "reasoning_effort": "high",
    "stream": True,
    "stream_options": {"include_usage": True},
    "tools": [{"type": "function", "function": {
        "name": "Bash", "description": "Run a command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}],
    "messages": [
        {"role": "system", "content": [{"type": "text", "text": "You are Claude Code."},
                                       {"type": "text", "text": "Be brief."}]},
        {"role": "user", "content": [{"type": "text", "text": "list the files"}]},
        {"role": "system", "content": "# Environment\n - Platform: linux"},
        {"role": "assistant", "content": [{"type": "text", "text": "Listing."}], "reasoning_content": "Run ls.",
         "tool_calls": [{"id": "call_88fa52366e1c4395847b6da8", "type": "function",
                         "function": {"name": "Bash", "arguments": "{\"command\": \"ls\"}"}}]},
        {"role": "tool", "tool_call_id": "call_88fa52366e1c4395847b6da8", "content": "a.txt\nb.txt"},
        {"role": "user", "content": [{"type": "text", "text": "and now?"}]},
    ],
}


def test_claude_codes_turn_translates_field_by_field():
    t = mvc.translate_request(CLAUDE_CODE)
    assert t.chat == CHAT
    assert t.omit_thinking is False, "display `updates` streams the full reasoning, as the SGLang adapter does"


def test_the_callers_body_is_not_modified():
    before = json.dumps(CLAUDE_CODE, sort_keys=True)
    mvc.translate_request(CLAUDE_CODE)
    assert json.dumps(CLAUDE_CODE, sort_keys=True) == before


def test_a_tool_use_id_and_its_tool_result_id_pass_through_unchanged():
    chat = mvc.translate_request(CLAUDE_CODE).chat
    call = chat["messages"][3]["tool_calls"][0]
    assert call["id"] == chat["messages"][4]["tool_call_id"] == "call_88fa52366e1c4395847b6da8"


def _body(**over):
    return {"model": "m", "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}], **over}


def test_plain_fields_map_to_their_openai_names():
    chat = mvc.translate_request(_body(temperature=0.3, top_p=0.9, top_k=20, stop_sequences=[])).chat
    assert chat == {"model": "m", "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "temperature": 0.3, "top_p": 0.9, "top_k": 20}, "an empty stop list stops on nothing either way"
    assert "stream_options" not in mvc.translate_request(_body(stream=False)).chat
    assert mvc.translate_request(_body(stream=False)).chat["stream"] is False


@pytest.mark.parametrize("thinking, fields", [
    ({"type": "enabled", "budget_tokens": 2048}, {"chat_template_kwargs": {"enable_thinking": True},
                                                  "thinking_budget": 2048}),
    ({"type": "adaptive"}, {"chat_template_kwargs": {"enable_thinking": True}}),
    ({"type": "disabled"}, {"chat_template_kwargs": {"enable_thinking": False}}),
])
def test_thinking_maps_to_the_templates_switch_and_the_engines_budget(thinking, fields):
    chat = mvc.translate_request(_body(thinking=thinking)).chat
    assert {k: chat[k] for k in fields} == fields and ("thinking_budget" in chat) == ("thinking_budget" in fields)


def test_display_omitted_returns_thinking_blocks_without_their_text():
    assert mvc.translate_request(_body(thinking={"type": "adaptive", "display": "omitted"})).omit_thinking is True
    for display in ("summarized", "updates", "highlights"):
        assert mvc.translate_request(_body(thinking={"type": "adaptive", "display": display})).omit_thinking is False


@pytest.mark.parametrize("choice, chat", [
    ({"type": "auto"}, {"tool_choice": "auto"}),
    ({"type": "any"}, {"tool_choice": "required"}),
    ({"type": "none"}, {"tool_choice": "none"}),
    ({"type": "tool", "name": "Bash"}, {"tool_choice": {"type": "function", "function": {"name": "Bash"}}}),
    ({"type": "auto", "disable_parallel_tool_use": True}, {"tool_choice": "auto", "parallel_tool_calls": False}),
    ({"type": "any", "disable_parallel_tool_use": False}, {"tool_choice": "required", "parallel_tool_calls": True}),
])
def test_tool_choice_maps_exactly(choice, chat):
    out = mvc.translate_request(_body(tools=CLAUDE_CODE["tools"], tool_choice=choice)).chat
    assert {k: out[k] for k in chat} == chat and ("parallel_tool_calls" in out) == ("parallel_tool_calls" in chat)


def test_a_strict_tool_keeps_strict():
    tool = {"name": "f", "input_schema": {"type": "object"}, "strict": True, "type": "custom"}
    assert mvc.translate_request(_body(tools=[tool])).chat["tools"] == [
        {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}, "strict": True}}]


def test_a_base64_image_becomes_a_data_url_part():
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0K"}},
               {"type": "text", "text": "what is this?"}]
    msg = mvc.translate_request(_body(messages=[{"role": "user", "content": content}])).chat["messages"][0]
    assert msg == {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0K"}},
        {"type": "text", "text": "what is this?"}]}


def test_a_tool_result_of_text_blocks_and_one_with_no_content():
    content = [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "x"},
                                                                         {"type": "text", "text": "y"}]},
               {"type": "tool_result", "tool_use_id": "t2"},
               {"type": "tool_result", "tool_use_id": "t3", "content": "<tool_use_error>no</tool_use_error>",
                "is_error": True}]
    msgs = mvc.translate_request(_body(messages=[{"role": "user", "content": content}])).chat["messages"]
    assert msgs == [{"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": "x"},
                                                                       {"type": "text", "text": "y"}]},
                    {"role": "tool", "tool_call_id": "t2", "content": ""},
                    {"role": "tool", "tool_call_id": "t3", "content": "<tool_use_error>no</tool_use_error>"}]


def test_an_assistant_turn_of_only_a_tool_call_has_no_content():
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}]}]
    out = mvc.translate_request(_body(messages=msgs)).chat["messages"]
    assert out[1] == {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
    plain = [{"role": "assistant", "content": "plain"}, {"role": "user", "content": "more"}]
    assert mvc.translate_request(_body(messages=plain)).chat["messages"] == plain


@pytest.mark.parametrize("over, names", [
    ({"stop_sequences": ["\n\nHuman:"]}, "stop_sequences"),
    ({"service_tier": "auto"}, "service_tier"),
    ({"container": "c"}, "container"),
    ({"mcp_servers": []}, "mcp_servers"),
    ({"max_tokens": None}, "max_tokens"),
    ({"max_tokens": 0}, "max_tokens"),
    ({"metadata": {"user_id": "u", "x": 1}}, "metadata.x"),
    ({"output_config": {"effort": "high", "format": {"type": "json_schema"}}}, "output_config.format"),
    ({"context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}}, "context_management.edits[0]"),
    ({"context_management": {"edits": [{"type": "clear_thinking_20251015",
                                        "keep": {"type": "thinking_turns", "value": 1}}]}},
     "context_management.edits[0]"),
    ({"thinking": {"type": "sometimes"}}, "thinking.type"),
    ({"thinking": {"type": "adaptive", "display": "bogus"}}, "thinking.display"),
    ({"thinking": {"type": "enabled"}}, "thinking.budget_tokens"),
    ({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}, "tools[0].type"),
    ({"tools": [{"type": "bash_20250124", "name": "bash"}]}, "tools[0].type"),
    ({"tool_choice": {"type": "sometimes"}}, "tool_choice.type"),
    ({"messages": [{"role": "user", "content": [{"type": "document", "source": {}}]}]}, "messages[0].content[0]"),
    ({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "file", "file_id": "f"}}]}]},
     "messages[0].content[0].source.type"),
    ({"messages": [{"role": "user", "content": [{"type": "text", "text": "a", "citations": [{"x": 1}]}]}]},
     "messages[0].content[0].citations"),
    ({"messages": [{"role": "user", "content": [{"type": "text", "text": "a"},
                                                {"type": "tool_result", "tool_use_id": "t"}]}]},
     "messages[0].content[1]"),
    ({"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "x"}}]}]}]},
     "messages[0].content[0].content[0]"),
    ({"messages": [{"role": "assistant", "content": [{"type": "redacted_thinking", "data": "x"}]}]},
     "messages[0].content[0]"),
    ({"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "a", "signature": ""},
                                                     {"type": "thinking", "thinking": "b", "signature": ""}]}]},
     "messages[0].content[1]"),
    ({"messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "c", "name": "f", "input": {}},
                                                     {"type": "text", "text": "after"}]}]},
     "messages[0].content[1]"),
    ({"messages": [{"role": "assistant", "content": [{"type": "server_tool_use", "id": "s", "name": "web_search",
                                                      "input": {}}]}]}, "messages[0].content[0]"),
    ({"messages": [{"role": "developer", "content": "x"}]}, "messages[0].role"),
    ({"messages": []}, "messages"),
    # SECURITY: a url image would make the ENGINE fetch an address the caller chose (SSRF) —
    # Anthropic fetches it on its side; not an exact mapping
    ({"messages": [{"role": "user", "content": [{"type": "image", "source": {
        "type": "url", "url": "http://169.254.169.254/latest/meta-data"}}]}]}, "messages[0].content[0].source.type"),
    ({"messages": [{"role": "user", "content": [{"type": "image", "source": {
        "type": "base64", "media_type": "text/html", "data": "PGI+"}}]}]}, "messages[0].content[0].source.media_type"),
    ({"messages": [{"role": "user", "content": [{"type": "image", "source": {
        "type": "base64", "media_type": "image/png", "data": "x\";base64,AAAA"}}]}]},
     "messages[0].content[0].source.data"),
    ({"messages": [{"role": "user", "content": [{"type": "image", "source": {
        "type": "base64", "media_type": "image/png", "data": 7}}]}]}, "messages[0].content[0].source.data"),
    ({"priority": 0}, "priority"),
    ({"temperature": "hot"}, "temperature"), ({"temperature": 1.5}, "temperature"), ({"temperature": True}, "temperature"),
    ({"top_p": -0.1}, "top_p"), ({"top_p": 2}, "top_p"),
    ({"top_k": 2.5}, "top_k"), ({"top_k": -1}, "top_k"), ({"top_k": "40"}, "top_k"),
    ({"output_config": {"effort": 3}}, "output_config.effort"),
    ({"output_config": {"effort": "ludicrous"}}, "output_config.effort"),
    ({"tools": [{"name": "a b", "input_schema": {"type": "object"}}]}, "tools[0].name"),
    ({"tools": [{"name": 5, "input_schema": {"type": "object"}}]}, "tools[0].name"),
    ({"tools": [{"name": "f", "input_schema": "x"}]}, "tools[0].input_schema"),
    ({"tools": [{"name": "f"}]}, "tools[0].input_schema"),
    ({"tools": [{"name": "f", "input_schema": {"type": "object"}, "strict": "yes"}]}, "tools[0].strict"),
    ({"tools": [{"name": "f", "input_schema": {"type": "object"}, "description": 1}]}, "tools[0].description"),
    ({"tool_choice": {"type": "tool", "name": {"x": 1}}}, "tool_choice.name"),
    ({"metadata": {"user_id": 5}}, "metadata.user_id"),
    ({"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "content": [
        {"type": "tool_use", "id": "c", "name": "f", "input": "not an object"}]},
      {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c"}]}]}, "messages[1].content[0].input"),
    ({"messages": [{"role": "user", "content": "go on"}, {"role": "assistant", "content": "The answer is"}]},
     "messages[1]"),
])
def test_a_field_with_no_exact_mapping_is_refused_naming_it(over, names):
    with pytest.raises(Refused) as e:
        mvc.translate_request(_body(**over))
    assert e.value.field == names, (e.value.field, str(e.value))
    assert names in str(e.value) and "translate: [anthropic_messages]" in str(e.value), str(e.value)


# ── the reply ────────────────────────────────────────────────────────────────────────────────────

def _completion(message, finish="stop", usage=None):
    return {"id": "chatcmpl-1", "object": "chat.completion", "model": "Qwen/Qwen3.8-27B-TensorFold-NVFP4",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage or {"prompt_tokens": 54, "completion_tokens": 34, "total_tokens": 88,
                               "prompt_tokens_details": {"cached_tokens": 50},
                               "completion_tokens_details": {"reasoning_tokens": 30}}}


def test_a_completion_becomes_a_message():
    msg = mvc.message_reply(_completion({"role": "assistant", "content": "Hi!", "reasoning_content": "Say hi."}))
    assert msg == {"id": "msg_1", "type": "message", "role": "assistant",
                   "model": "Qwen/Qwen3.8-27B-TensorFold-NVFP4",
                   "content": [{"type": "thinking", "thinking": "Say hi.", "signature": ""},
                               {"type": "text", "text": "Hi!"}],
                   "stop_reason": "end_turn", "stop_sequence": None,
                   "usage": {"input_tokens": 4, "cache_read_input_tokens": 50, "output_tokens": 34}}


def test_a_tool_call_becomes_a_tool_use_block_with_its_id():
    msg = mvc.message_reply(_completion({"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_88fa52366e1c4395847b6da8", "type": "function",
         "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]}, finish="tool_calls"))
    assert msg["content"] == [{"type": "tool_use", "id": "call_88fa52366e1c4395847b6da8", "name": "get_weather",
                               "input": {"city": "Paris"}}]
    assert msg["stop_reason"] == "tool_use"


@pytest.mark.parametrize("finish, stop", [("stop", "end_turn"), ("length", "max_tokens"), ("tool_calls", "tool_use"),
                                          ("content_filter", "refusal")])
def test_finish_reasons_map_to_stop_reasons(finish, stop):
    assert mvc.message_reply(_completion({"role": "assistant", "content": "x"}, finish))["stop_reason"] == stop


def test_omitted_thinking_keeps_the_block_without_its_text():
    msg = mvc.message_reply(_completion({"role": "assistant", "content": "Hi", "reasoning_content": "secret"}),
                            omit_thinking=True)
    assert msg["content"][0] == {"type": "thinking", "thinking": "", "signature": ""}


@pytest.mark.parametrize("message, finish, says", [
    ({"role": "assistant", "content": None, "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{not json"}}]}, "tool_calls",
     "arguments"),
    ({"role": "assistant", "content": "x"}, None, "finish_reason"),
    ({"role": "assistant", "content": "x"}, "eaten", "finish_reason"),
])
def test_a_reply_that_cannot_be_stated_in_anthropic_terms_is_an_error_naming_why(message, finish, says):
    with pytest.raises(mvc.BackendShape) as e:
        mvc.message_reply(_completion(message, finish))
    assert says in str(e.value)


# ── the stream: translated chunk by chunk ────────────────────────────────────────────────────────

def _chunk(delta=None, finish=None, **extra):
    return ("data: " + json.dumps({"id": "chatcmpl-53f3", "object": "chat.completion.chunk",
                                   "model": "Qwen/Qwen3.8-27B-TensorFold-NVFP4",
                                   "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
                                   **extra}) + "\n\n").encode()


USAGE = {"prompt_tokens": 279, "completion_tokens": 26, "total_tokens": 305,
         "prompt_tokens_details": {"cached_tokens": 256}, "completion_tokens_details": {"reasoning_tokens": 0}}
THINK_THEN_TOOL = [
    _chunk({"role": "assistant"}),
    _chunk({"reasoning_content": "Use the"}),
    _chunk({"reasoning_content": " tool."}),
    _chunk({"content": "Checking."}),
    _chunk({"tool_calls": [{"index": 0, "id": "call_2755789ccf654a3f998b474f", "type": "function",
                            "function": {"name": "get_weather", "arguments": ""}}]}),
    _chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{\"city\":\""}}]}),
    _chunk({"tool_calls": [{"index": 0, "function": {"arguments": "Paris\"}"}}]}),
    _chunk({}, "tool_calls", usage=USAGE),
    b"data: [DONE]\n\n",
]


def _events(raw: bytes) -> list[tuple[str, dict]]:
    out = []
    for block in raw.decode().split("\n\n"):
        if not block.strip():
            continue
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        out.append((lines["event"], json.loads(lines["data"])))
        assert out[-1][1]["type"] == lines["event"], block
    return out


def test_a_streamed_turn_with_thinking_text_and_a_tool_call():
    s = mvc.StreamTranslator()
    raw = b"".join(s.feed(c) for c in THINK_THEN_TOOL) + s.close()
    ev = _events(raw)
    assert [e for e, _ in ev] == [
        "message_start",
        "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
        "content_block_start", "content_block_delta", "content_block_stop",
        "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
        "message_delta", "message_stop"]
    start = ev[0][1]["message"]
    assert start == {"id": "msg_53f3", "type": "message", "role": "assistant",
                     "model": "Qwen/Qwen3.8-27B-TensorFold-NVFP4", "content": [], "stop_reason": None,
                     "stop_sequence": None, "usage": {"input_tokens": None, "output_tokens": 0}}
    assert ev[1][1] == {"type": "content_block_start", "index": 0,
                        "content_block": {"type": "thinking", "thinking": "", "signature": ""}}
    assert [d["delta"] for _, d in ev[2:4]] == [{"type": "thinking_delta", "thinking": "Use the"},
                                                {"type": "thinking_delta", "thinking": " tool."}]
    assert ev[5][1]["content_block"] == {"type": "text", "text": ""} and ev[5][1]["index"] == 1
    assert ev[6][1]["delta"] == {"type": "text_delta", "text": "Checking."}
    assert ev[8][1] == {"type": "content_block_start", "index": 2, "content_block": {
        "type": "tool_use", "id": "call_2755789ccf654a3f998b474f", "name": "get_weather", "input": {}}}
    assert "".join(d["delta"]["partial_json"] for _, d in ev[9:11]) == "{\"city\":\"Paris\"}"
    assert all(d["delta"]["type"] == "input_json_delta" for _, d in ev[9:11])
    assert [d["index"] for e, d in ev if e == "content_block_stop"] == [0, 1, 2]
    assert ev[12][1] == {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                         "usage": {"input_tokens": 23, "cache_read_input_tokens": 256, "output_tokens": 26}}
    assert ev[13][1] == {"type": "message_stop"}


def test_each_chunk_is_translated_as_it_arrives_never_held_for_the_end():
    s = mvc.StreamTranslator()
    assert b"message_start" in s.feed(THINK_THEN_TOOL[0]), "the role chunk opens the message at once"
    assert b"thinking_delta" in s.feed(THINK_THEN_TOOL[1])
    assert b"text_delta" in s.feed(THINK_THEN_TOOL[3])
    assert b"\"tool_use\"" in s.feed(THINK_THEN_TOOL[4])
    assert b"input_json_delta" in s.feed(THINK_THEN_TOOL[5])


def test_bytes_split_anywhere_translate_the_same():
    whole = b"".join(THINK_THEN_TOOL)
    s1, s2 = mvc.StreamTranslator(), mvc.StreamTranslator()
    one = s1.feed(whole) + s1.close()
    bytewise = b"".join(s2.feed(whole[i:i + 1]) for i in range(len(whole))) + s2.close()
    assert one == bytewise and _events(one)[-1][0] == "message_stop"


def test_omitted_thinking_streams_the_block_without_its_text():
    s = mvc.StreamTranslator(omit_thinking=True)
    ev = _events(b"".join(s.feed(c) for c in THINK_THEN_TOOL) + s.close())
    assert ev[1][1]["content_block"]["type"] == "thinking"
    assert not [d for e, d in ev if e == "content_block_delta" and d["delta"]["type"] == "thinking_delta"]


def test_a_backend_error_mid_stream_is_an_anthropic_error_event_and_no_message_stop():
    s = mvc.StreamTranslator()
    raw = (s.feed(_chunk({"role": "assistant"})) + s.feed(_chunk({"content": "Hi"}))
           + s.feed(b'data: {"error": {"message": "CUDA out of memory", "type": "server_error"}}\n\n')
           + s.feed(b"data: [DONE]\n\n") + s.close())
    ev = _events(raw)
    assert ev[-1] == ("error", {"type": "error", "error": {"type": "api_error", "message": (
        "CUDA out of memory (the backend's /v1/chat/completions stream, translated by the gateway)")}})
    assert "message_stop" not in [e for e, _ in ev]


def test_a_stream_cut_before_done_ends_without_message_stop():
    s = mvc.StreamTranslator()
    raw = s.feed(_chunk({"role": "assistant"})) + s.feed(_chunk({"content": "Hi"})) + s.close()
    assert [e for e, _ in _events(raw)][-1] == "content_block_delta", "a cut answer is never presented as whole"


def test_done_without_a_finish_reason_or_usage_is_an_error_not_a_guess():
    for last in (_chunk({}, None, usage=USAGE), _chunk({}, "stop")):
        s = mvc.StreamTranslator()
        ev = _events(s.feed(_chunk({"content": "Hi"})) + s.feed(last) + s.feed(b"data: [DONE]\n\n") + s.close())
        assert ev[-1][0] == "error" and "message_stop" not in [e for e, _ in ev], last


def test_interleaved_tool_calls_are_an_error_event():
    s = mvc.StreamTranslator()
    raw = b"".join(s.feed(c) for c in (
        _chunk({"tool_calls": [{"index": 0, "id": "a", "type": "function", "function": {"name": "f",
                                                                                       "arguments": ""}}]}),
        _chunk({"tool_calls": [{"index": 1, "id": "b", "type": "function", "function": {"name": "g",
                                                                                       "arguments": ""}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]})))
    assert _events(raw)[-1][0] == "error"


# ── errors ───────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("status, kind", [(400, "invalid_request_error"), (401, "authentication_error"),
                                          (403, "permission_error"), (404, "not_found_error"),
                                          (413, "request_too_large"), (422, "invalid_request_error"),
                                          (429, "rate_limit_error"), (500, "api_error"), (502, "api_error"),
                                          (503, "overloaded_error"), (529, "overloaded_error")])
def test_a_backend_error_status_keeps_its_status_in_anthropics_shape(status, kind):
    body = json.loads(mvc.error_reply(status, b'{"error": {"message": "messages must be a non-empty list"}}'))
    assert body == {"type": "error", "error": {"type": kind, "message": (
        "messages must be a non-empty list (the backend's /v1/chat/completions answer, translated by the gateway)")}}


def test_an_error_body_that_is_not_json_is_quoted():
    body = json.loads(mvc.error_reply(500, b"Internal Server Error"))
    assert body["error"]["message"].startswith("Internal Server Error")


# ── end to end through the proxy, against a fake OpenAI-only backend ────────────────────────────

from dataclasses import replace  # noqa: E402

from tests.test_parallel_clusters import _posts, two_live  # noqa: E402,F401 (fixture)

@pytest.fixture
def translated_hub(two_live):
    """`two_live` with gui (serving B) answering openai_chat alone and opted in to the translation, as the fleet
    file would say: `protocols: [openai_chat]`, `translate: [anthropic_messages]`."""
    proxy, hub, a, b, _ = two_live
    fleet = proxy.cfg.fleet
    gui = replace(fleet.servers["gui"], protocols={"qwen3.8-27b-nvidia-nvfp4": ("openai_chat",)},
                  translate=("anthropic_messages",))
    object.__setattr__(fleet, "servers", {**fleet.servers, "gui": gui})
    return proxy, hub, a, b


@pytest.fixture
def translated_gui(translated_hub):
    proxy, _, a, b = translated_hub
    return proxy, a, b


def _post(proxy, path, body):
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=20)
    conn.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()


def _tool_turn(stream):
    return {**CLAUDE_CODE, "model": "B", "stream": stream}


def test_a_claude_code_turn_with_a_tool_is_translated_both_ways(translated_gui):
    proxy, a, b = translated_gui
    b.reply_json = _completion({"role": "assistant", "content": None, "reasoning_content": "Run it.", "tool_calls": [
        {"id": "call_9", "type": "function", "function": {"name": "Bash", "arguments": "{\"command\":\"ls\"}"}}]},
        finish="tool_calls")
    status, headers, raw = _post(proxy, "/v1/messages?beta=true", _tool_turn(False))
    assert status == 200, raw
    assert headers["content-type"] == "application/json" and int(headers["content-length"]) == len(raw)
    assert headers["x-lb-server"] == "gui"
    msg = json.loads(raw)
    assert msg["content"] == [{"type": "thinking", "thinking": "Run it.", "signature": ""},
                              {"type": "tool_use", "id": "call_9", "name": "Bash", "input": {"command": "ls"}}]
    assert msg["stop_reason"] == "tool_use"
    sent = [r for r in b.requests if r["method"] == "POST"]
    assert [r["path"] for r in sent] == ["/v1/chat/completions"], "the build's own path, never /v1/messages"
    expected = {k: v for k, v in CHAT.items() if k != "stream_options"}
    # the gateway's effort ladder (router.rewrite_effort, Config.effort_map: high → medium) runs before the translation
    assert json.loads(sent[0]["body"]) == {**expected, "model": "B", "stream": False, "reasoning_effort": "medium"}
    assert _posts(a) == []


def test_a_streamed_claude_code_turn_is_translated_chunk_by_chunk(translated_gui):
    proxy, _, b = translated_gui
    b.stream_chunks = THINK_THEN_TOOL
    status, headers, raw = _post(proxy, "/v1/messages", _tool_turn(True))
    assert status == 200 and headers["content-type"] == "text/event-stream", raw
    ev = _events(raw)
    assert [e for e, _ in ev][0] == "message_start" and [e for e, _ in ev][-2:] == ["message_delta", "message_stop"]
    assert [d["content_block"]["type"] for e, d in ev if e == "content_block_start"] == ["thinking", "text",
                                                                                       "tool_use"]
    sent = json.loads([r for r in b.requests if r["method"] == "POST"][0]["body"])
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}


def test_a_field_with_no_mapping_is_refused_before_any_engine(translated_gui):
    proxy, a, b = translated_gui
    status, _, raw = _post(proxy, "/v1/messages", {**_tool_turn(False), "stop_sequences": ["STOP"]})
    body = json.loads(raw)
    assert status == 400 and body["type"] == "error" and code_of(body) == "invalid_request_error", body
    assert "stop_sequences" in body["error"]["message"]
    assert _posts(b) == [] and _posts(a) == []


def test_count_tokens_is_refused_on_a_translated_server_naming_why(translated_gui):
    proxy, a, b = translated_gui
    status, _, raw = _post(proxy, "/v1/messages/count_tokens", {"model": "B", "messages": []})
    body = json.loads(raw)
    assert status == 400 and "count_tokens" in body["error"]["message"], body
    assert _posts(b) == [] and _posts(a) == []


def test_a_backend_refusal_reaches_the_client_in_anthropics_shape(translated_gui):
    proxy, _, b = translated_gui
    b.reply_status, b.reply_json = 400, {"error": {"message": "this server accepts text parts only"}}
    status, headers, raw = _post(proxy, "/v1/messages", _tool_turn(False))
    body = json.loads(raw)
    assert status == 400 and code_of(body) == "invalid_request_error", body
    assert body["error"]["message"].startswith("this server accepts text parts only")
    assert int(headers["content-length"]) == len(raw)


def test_the_openai_path_to_the_same_server_is_untouched(translated_gui):
    proxy, _, b = translated_gui
    b.reply_json = _completion({"role": "assistant", "content": "x"})
    status, _, raw = _post(proxy, "/v1/chat/completions", {"model": "B", "messages": [{"role": "user",
                                                                                       "content": "hi"}]})
    assert status == 200 and json.loads(raw) == b.reply_json


def test_a_server_answering_anthropic_natively_is_never_translated(two_live):
    proxy, _, _, b, _ = two_live
    status, _, raw = _post(proxy, "/v1/messages", {"model": "B", "max_tokens": 1,
                                                   "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200 and [r["path"] for r in b.requests if r["method"] == "POST"] == ["/v1/messages"]


def test_without_the_opt_in_the_same_server_is_refused_as_before(two_live):
    proxy, _, a, b, _ = two_live
    fleet = proxy.cfg.fleet
    gui = replace(fleet.servers["gui"], protocols={"qwen3.8-27b-nvidia-nvfp4": ("openai_chat",)})
    object.__setattr__(fleet, "servers", {**fleet.servers, "gui": gui})
    status, _, raw = _post(proxy, "/v1/messages", _tool_turn(False))
    assert status == 400 and code_of(json.loads(raw)) == "protocol_not_served"
    assert "the gateway translates no protocol" in json.loads(raw)["error"]["message"], "its words unchanged"


# ── the web chat (catflops_chat relay.py): no model named, streaming, its own tools, effort ──────────

def _chat_tool(name, prop, description="d"):
    return {"name": name, "description": description, "input_schema": {
        "type": "object", "properties": {prop: {"type": "string", "description": "x"}}, "required": [prop]}}


#: relay.build_upstream_body's shape (chat/vllm_chat/relay.py): NO model, max_tokens, stream, messages of string
#: content, a string system, output_config.effort, the chat's own client tools (tools.definitions).
CHAT_RELAY = {
    "max_tokens": 16384, "stream": True,
    "messages": [{"role": "user", "content": "Jaka jest pogoda w Warszawie?"},
                 {"role": "assistant", "content": "Sprawdzam."},
                 {"role": "user", "content": "A jutro?"}],
    "system": "You are the household assistant.\n\nRender tables as Markdown.",
    "output_config": {"effort": "low"},
    "tools": [_chat_tool("web_search", "query"), _chat_tool("read_page", "url"),
              _chat_tool("load_skill", "name"), _chat_tool("run_python", "code")],
}
#: …its tool round (relay: the said text + tool_use, then the tool_result) and its closing call (tools off).
CHAT_ROUND = {**CHAT_RELAY, "messages": [*CHAT_RELAY["messages"],
    {"role": "assistant", "content": [{"type": "text", "text": "Szukam."},
                                      {"type": "tool_use", "id": "call_1", "name": "web_search",
                                       "input": {"query": "pogoda Warszawa jutro"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "<search_results>"},
                                 {"type": "text", "text": "(The app: reply to the user now.)"}]}],
    "tool_choice": {"type": "none"}}


def test_the_web_chats_turn_translates():
    chat = mvc.translate_request(CHAT_RELAY).chat
    assert chat == {"model": None, "max_tokens": 16384, "reasoning_effort": "low", "stream": True,
                    "stream_options": {"include_usage": True},
                    "tools": [{"type": "function", "function": {"name": t["name"], "description": "d",
                                                                "parameters": t["input_schema"]}}
                              for t in CHAT_RELAY["tools"]],
                    "messages": [{"role": "system", "content": CHAT_RELAY["system"]}, *CHAT_RELAY["messages"]]}
    round_ = mvc.translate_request(CHAT_ROUND).chat
    assert round_["tool_choice"] == "none" and round_["messages"][-3:] == [
        {"role": "assistant", "content": [{"type": "text", "text": "Szukam."}], "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "web_search",
                                                              "arguments": "{\"query\": \"pogoda Warszawa jutro\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "<search_results>"},
        {"role": "user", "content": [{"type": "text", "text": "(The app: reply to the user now.)"}]}]


@pytest.fixture
def loose_gui(tmp_path):
    """The live shape of 2026-12-04: gui (openai_chat only, opted in) FIRST in the chat load balancer's loose list,
    the pair after it — behind a real Proxy, gui's head a fake OpenAI server. Yields (proxy, pair_head, gui_head)."""
    from tests.fakes import FakeBackend
    from tests.fleet_files import PARALLEL, head_at, write
    from tests.test_parallel_clusters import HELD
    from vllm_lb.cluster_run import ClusterRun
    from vllm_lb.config import Config
    from vllm_lb.hub import Hub
    from vllm_lb.proxy import Proxy
    a, b = FakeBackend(served=("A",)), FakeBackend(served=("B",))
    text = (head_at(PARALLEL, a.url).replace("http://198.51.100.20:8000", b.url)
            .replace("protocols: [anthropic_messages, openai_chat]",
                     "protocols: [openai_chat]\n    translate: [anthropic_messages]")
            .replace("loose: [[pair, node-1-classic, node-2-classic]]",
                     "loose: [gui, [pair, node-1-classic, node-2-classic]]"))
    assert "translate: [anthropic_messages]" in text and "loose: [gui," in text
    cfg = replace(Config.from_env({"LB_ALLOWED_HOSTS": "loopback", **WIRING, "LB_FLEET_BACKUPS_KEEP": "5",
                                   "LB_FLEET": write(tmp_path, text), "LB_SERVER_STATE": str(tmp_path / "c.json")}),
                  listen_host="127.0.0.1", listen_port=0, connect_timeout_s=2.0, first_byte_timeout_s=10.0,
                  broker_enabled=False)
    hub = Hub(cfg)
    for name, head, model in (("pair", a, "A"), ("gui", b, "B")):
        hub.update_backend(head.url, live=True, served_models=(model,), max_model_len=131072, depth_known=True)
        hub.set_cluster({**hub.cluster_views[name], **HELD, "state": "running"}, name)
    proxy = Proxy(cfg, hub, run=ClusterRun(cfg, hub, None))
    proxy.start()
    yield proxy, a, b
    proxy.stop()
    a.close()
    b.close()


def test_a_loose_web_chat_turn_reaches_the_opted_in_server_translated(loose_gui):
    """The chat names no model; gui is the load balancer's first loose pick — translated, never the 503 "live but
    not answering anthropic_messages" the chat got (2026-12-04)."""
    proxy, a, b = loose_gui
    b.stream_chunks = [_chunk({"role": "assistant"}), _chunk({"reasoning_content": "Pogoda."}),
                       _chunk({"content": "Jutro "}), _chunk({"content": "słońce."}),
                       _chunk({}, "stop", usage=USAGE), b"data: [DONE]\n\n"]
    status, headers, raw = _post(proxy, "/v1/messages", CHAT_RELAY)
    assert status == 200 and headers["x-lb-server"] == "gui", raw
    ev = _events(raw)
    assert "".join(d["delta"].get("text", "") for e, d in ev if e == "content_block_delta") == "Jutro słońce."
    assert ev[-2][1]["delta"]["stop_reason"] == "end_turn" and ev[-1][0] == "message_stop"
    sent = json.loads([r for r in b.requests if r["method"] == "POST"][0]["body"])
    assert [r["path"] for r in b.requests if r["method"] == "POST"] == ["/v1/chat/completions"]
    assert sent["model"] == "B", "the loose turn is given the server's model (router.rewrite_model)"
    assert [t["function"]["name"] for t in sent["tools"]] == ["web_search", "read_page", "load_skill", "run_python"]
    assert _posts(a) == []



# ── the header alone sets priority; backend shapes and sizes are checked, never trusted ──────

def test_the_headers_priority_is_passed_the_bodys_refused():
    assert mvc.translate_request(_body(), priority=-5).chat["priority"] == -5
    assert "priority" not in mvc.translate_request(_body()).chat


@pytest.mark.parametrize("bad", [
    {"id": "x", "model": "m", "choices": "nope", "usage": {}},
    {"id": "x", "model": "m", "choices": ["nope"]},
    {"id": "x", "model": "m", "choices": [{"message": "nope", "finish_reason": "stop"}]},
    {"id": "x", "model": "m", "choices": [{"message": {"content": 5}, "finish_reason": "stop"}]},
    {"id": "x", "model": "m", "choices": [{"message": {"content": None, "tool_calls": "nope"},
                                           "finish_reason": "tool_calls"}]},
    {"id": "x", "model": "m", "choices": [{"message": {"content": None, "tool_calls": ["nope"]},
                                           "finish_reason": "tool_calls"}]},
    {"id": "x", "model": "m", "choices": [{"message": {"content": None, "tool_calls": [{"id": 1, "function": {
        "name": "f", "arguments": "{}"}}]}, "finish_reason": "tool_calls"}]},
    {"id": "x", "model": "m", "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
     "usage": {"prompt_tokens": 5, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": "lots"}}},
    {"id": "x", "model": "m", "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
     "usage": {"prompt_tokens": 5, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 9}}},
    ["a", "list"],
])
def test_a_malformed_completion_is_a_backend_shape_error(bad):
    with pytest.raises(mvc.BackendShape):
        mvc.message_reply(bad)


@pytest.mark.parametrize("chunk", [
    b'data: {"choices": "nope"}\n\n',
    b'data: {"choices": ["nope"]}\n\n',
    b'data: {"choices": [{"delta": "nope"}]}\n\n',
    b'data: {"choices": [{"delta": {"content": 5}}]}\n\n',
    b'data: {"choices": [{"delta": {"tool_calls": "nope"}}]}\n\n',
    b'data: {"choices": [{"delta": {"tool_calls": ["nope"]}}]}\n\n',
    b'data: {"choices": [{"delta": {"tool_calls": [{"index": "a", "id": "c", "function": {"name": "f"}}]}}]}\n\n',
    b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": "nope"}]}}]}\n\n',
    b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "f", '
    b'"arguments": 5}}]}}]}\n\n',
    b'data: {"usage": "nope", "choices": []}\n\n',
])
def test_a_malformed_chunk_is_an_error_event_never_an_exception(chunk):
    s = mvc.StreamTranslator()
    ev = _events(s.feed(_chunk({"role": "assistant"})) + s.feed(chunk))
    assert ev[-1][0] == "error" and s.feed(_chunk({"content": "more"})) == b"", "nothing is read after it"


def test_a_stream_event_over_the_cap_is_an_error_not_unbounded_memory():
    s = mvc.StreamTranslator()
    out = s.feed(_chunk({"role": "assistant"})) + s.feed(b"data: " + b"x" * (mvc.MAX_BACKEND_BYTES + 1))
    assert _events(out)[-1][0] == "error" and len(s._buf) == 0


class _FakeResp:
    def __init__(self, status, ctype, body):
        self.status, self.reason, self._body, self.closed = status, "OK", body, False
        self._ctype = ctype

    def getheader(self, name, default=None):
        return self._ctype if name.lower() == "content-type" else default

    def getheaders(self):
        return [("Content-Type", self._ctype), ("Content-Length", str(len(self._body)))]

    def read(self, n=-1):
        n = len(self._body) if n is None or n < 0 else n
        out, self._body = self._body[:n], self._body[n:]
        return out

    def read1(self, n=-1):
        return self.read(min(n, 7) if n and n > 0 else 7)       # small pieces: many reads

    def close(self):
        self.closed = True


def test_a_completion_over_the_cap_is_a_502_naming_it():
    r = mvc.TranslatedResponse(_FakeResp(200, "application/json", b"{" + b" " * (mvc.MAX_BACKEND_BYTES + 5) + b"}"))
    body = json.loads(r.read1(1 << 20) + r.read1(1 << 30))
    assert r.status == 502 and "bytes" in body["error"]["message"], body


def test_after_done_the_backend_response_is_closed_and_not_read_again():
    raw = b"".join(THINK_THEN_TOOL) + _chunk({"content": "after done"})
    fake = _FakeResp(200, "text/event-stream", raw)
    r = mvc.TranslatedResponse(fake)
    out = b""
    while chunk := r.read1(65536):
        out += chunk
    assert _events(out)[-1][0] == "message_stop" and fake.closed and b"after done" not in out
    assert r.read1(65536) == b""


def test_after_a_translated_error_the_backend_response_is_closed():
    fake = _FakeResp(200, "text/event-stream", _chunk({"role": "assistant"}) + b'data: {"error": {"message": "x"}}\n\n'
                     + _chunk({"content": "more"}) + b"data: [DONE]\n\n")
    r = mvc.TranslatedResponse(fake)
    out = b""
    while chunk := r.read1(65536):
        out += chunk
    assert _events(out)[-1][0] == "error" and fake.closed


def test_through_the_proxy_a_body_priority_is_refused_and_nothing_is_sent(translated_gui):
    proxy, a, b = translated_gui
    status, _, raw = _post(proxy, "/v1/messages", {**_tool_turn(False), "priority": -100})
    assert status == 400 and "priority" in json.loads(raw)["error"]["message"], raw
    assert _posts(b) == [] and _posts(a) == []


def test_through_the_proxy_a_url_image_never_reaches_the_engine(translated_gui):
    proxy, a, b = translated_gui
    turn = {**_tool_turn(False), "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "url", "url": "http://10.0.0.1/admin"}}]}]}
    status, _, raw = _post(proxy, "/v1/messages", turn)
    assert status == 400 and "source.type" in json.loads(raw)["error"]["message"], raw
    assert _posts(b) == [] and _posts(a) == []



# ── Anthropic's id prefix; the prefill refusal says what the server cannot do ──────────────────────────

@pytest.mark.parametrize("backend_id, message_id", [("chatcmpl-118c58433d294d11", "msg_118c58433d294d11"),
                                                    ("cmpl-7", "msg_cmpl-7"), ("abc", "msg_abc"), (None, None)])
def test_a_message_id_carries_anthropics_prefix_and_the_backends_id(backend_id, message_id):
    completion = {**_completion({"role": "assistant", "content": "x"}), "id": backend_id}
    assert mvc.message_reply(completion)["id"] == message_id
    s = mvc.StreamTranslator()
    chunk = ("data: " + json.dumps({"id": backend_id, "choices": [{"delta": {"role": "assistant"}}]}) + "\n\n")
    assert _events(s.feed(chunk.encode()))[0][1]["message"]["id"] == message_id


def test_a_backend_id_that_is_not_a_string_is_a_shape_error():
    with pytest.raises(mvc.BackendShape):
        mvc.message_reply({**_completion({"role": "assistant", "content": "x"}), "id": 5})


def test_the_prefill_refusal_says_the_server_cannot_continue_a_final_assistant_message():
    with pytest.raises(Refused) as e:
        mvc.translate_request(_body(messages=[{"role": "user", "content": "go"},
                                              {"role": "assistant", "content": "The answer is"}]))
    assert e.value.field == "messages[1]" and "cannot continue a final assistant message" in str(e.value)


# ── a backend's error text is reflected at most MAX_ERROR_CHARS, whichever shape it came in ───

LONG = "e" * (mvc.MAX_ERROR_CHARS + 500)


@pytest.mark.parametrize("raw", [json.dumps({"error": {"message": LONG}}).encode(),
                                 json.dumps({"error": LONG}).encode(), LONG.encode()])
def test_a_long_backend_error_is_cut_to_the_one_limit(raw):
    said = json.loads(mvc.error_reply(500, raw))["error"]["message"]
    assert said.startswith("e" * mvc.MAX_ERROR_CHARS + "…") and "e" * (mvc.MAX_ERROR_CHARS + 1) not in said
    assert said.endswith(f"({mvc.BACKEND_SAYS})")


@pytest.mark.parametrize("err", [{"message": LONG}, LONG])
def test_a_long_stream_error_is_cut_to_the_one_limit(err):
    s = mvc.StreamTranslator()
    ev = _events(s.feed(_chunk({"role": "assistant"})) + s.feed(
        ("data: " + json.dumps({"error": err}) + "\n\n").encode()))
    said = ev[-1][1]["error"]["message"]
    assert said.startswith("e" * mvc.MAX_ERROR_CHARS + "…") and "e" * (mvc.MAX_ERROR_CHARS + 1) not in said


def test_a_short_error_is_not_marked_cut():
    assert json.loads(mvc.error_reply(400, b'{"error": {"message": "bad"}}'))["error"]["message"].startswith("bad (")



# ── thinking's default, omitted thinking and the 502 through the proxy, the guards, the prompt count ───────

def test_no_thinking_and_no_effort_is_thinking_off_as_anthropic_defaults():
    """Anthropic's default is no extended thinking; Qwen's template thinks unless told not to — so the absent field
    is said explicitly. Claude Code states `thinking` whenever it wants it (CLAUDE_CODE above)."""
    assert mvc.translate_request(_body()).chat["chat_template_kwargs"] == {"enable_thinking": False}


def test_an_effort_without_thinking_is_the_effort_alone():
    """The web chat sends output_config.effort and no `thinking` (relay.build_upstream_body), relying on reasoning at
    that level: the effort is mapped, and the template's switch follows it (TensorFold thinking_fields)."""
    chat = mvc.translate_request(_body(output_config={"effort": "low"})).chat
    assert chat["reasoning_effort"] == "low" and "chat_template_kwargs" not in chat


def test_a_thinking_omitted_turn_through_the_proxy_streams_no_thinking_text(translated_gui):
    proxy, _, b = translated_gui
    b.stream_chunks = THINK_THEN_TOOL
    turn = {**_tool_turn(True), "thinking": {"type": "adaptive", "display": "omitted"}}
    status, _, raw = _post(proxy, "/v1/messages", turn)
    ev = _events(raw)
    assert status == 200 and [d["content_block"]["type"] for e, d in ev if e == "content_block_start"][0] == "thinking"
    assert not [d for e, d in ev if e == "content_block_delta" and d["delta"]["type"] == "thinking_delta"], raw
    b.stream_chunks = None
    b.reply_json = _completion({"role": "assistant", "content": "Hi", "reasoning_content": "secret"})
    status, _, raw = _post(proxy, "/v1/messages", {**turn, "stream": False})
    assert status == 200 and json.loads(raw)["content"][0] == {"type": "thinking", "thinking": "", "signature": ""}


def test_a_completion_that_cannot_be_stated_is_a_502_status():
    r = mvc.TranslatedResponse(_FakeResp(200, "application/json", json.dumps(
        _completion({"role": "assistant", "content": "x"}, finish="eaten")).encode()))
    body = json.loads(r.read1(1 << 20))
    assert (r.status, r.reason, code_of(body)) == (502, "Bad Gateway", "api_error"), body


def test_a_completion_that_cannot_be_stated_is_a_502_through_the_proxy(translated_gui):
    proxy, _, b = translated_gui
    b.reply_json = _completion({"role": "assistant", "content": "x"}, finish="eaten")
    status, headers, raw = _post(proxy, "/v1/messages", _tool_turn(False))
    assert status == 502 and "finish_reason" in json.loads(raw)["error"]["message"], raw
    assert int(headers["content-length"]) == len(raw)


def test_a_tool_call_started_twice_is_an_error_event():
    start = _chunk({"tool_calls": [{"index": 0, "id": "a", "type": "function",
                                    "function": {"name": "f", "arguments": ""}}]})
    s = mvc.StreamTranslator()
    ev = _events(s.feed(start) + s.feed(start))
    assert ev[-1][0] == "error" and "started twice" in ev[-1][1]["error"]["message"]


def test_a_translated_turn_is_still_prompt_counted_by_its_engine(translated_gui):
    """The REQUESTS card's prompt figure (prompt_count.py) is asked of the engine for an OpenAI chat body — the
    translated body is one, sent to the build's /tokenize."""
    import time
    proxy, _, b = translated_gui
    b.tokenize_count = 42
    b.reply_json = _completion({"role": "assistant", "content": "x"})
    assert _post(proxy, "/v1/messages", _tool_turn(False))[0] == 200
    for _ in range(100):
        if b.tokenized:
            break
        time.sleep(0.05)
    asked = json.loads(b.tokenized[0])
    assert asked["messages"] == CHAT["messages"] and asked["tools"] == CHAT["tools"], asked


# ── shapes and sizes, each at the line that checks it ───────────────────────────────────────────────

@pytest.mark.parametrize("details", [[1], "lots", 5])
def test_prompt_tokens_details_that_is_no_object_is_a_502_and_an_error_event(details):
    usage = {"prompt_tokens": 5, "completion_tokens": 1, "prompt_tokens_details": details}
    with pytest.raises(mvc.BackendShape):
        mvc.message_reply(_completion({"role": "assistant", "content": "x"}, usage=usage))
    r = mvc.TranslatedResponse(_FakeResp(200, "application/json", json.dumps(
        _completion({"role": "assistant", "content": "x"}, usage=usage)).encode()))
    assert json.loads(r.read1(1 << 20))["error"]["type"] == "api_error" and r.status == 502
    s = mvc.StreamTranslator()
    ev = _events(s.feed(_chunk({"content": "x"})) + s.feed(_chunk({}, "stop", usage=usage))
                 + s.feed(b"data: [DONE]\n\n"))
    assert ev[-1][0] == "error" and "prompt_tokens_details" in ev[-1][1]["error"]["message"]


@pytest.mark.parametrize("stream", ["yes", 1, None])
def test_a_stream_that_is_no_boolean_is_refused_naming_it(stream):
    with pytest.raises(Refused) as e:
        mvc.translate_request(_body(stream=stream))
    assert e.value.field == "stream"


def test_the_body_cap_is_at_the_read_never_a_whole_body_in_memory():
    fake = _FakeResp(200, "application/json", b"{" + b" " * (mvc.MAX_BACKEND_BYTES + 100) + b"}")
    asked = []
    real = fake.read
    fake.read = lambda n=-1: asked.append(n) or real(n)
    r = mvc.TranslatedResponse(fake)
    r.read1(1 << 20)
    assert asked == [mvc.MAX_BACKEND_BYTES + 1] and r.status == 502
    assert len(fake._body) == (mvc.MAX_BACKEND_BYTES + 102) - (mvc.MAX_BACKEND_BYTES + 1), "the rest is never read"


# ── deferred tools (Claude Code's tool search): what "not loaded" means, and what a tool_reference loads ─────────

#: Claude Code's shape (captured 2026-12-04 through a recording stub: `claude -p` against a fake gateway): its own
#: client tool ToolSearch, a deferred placeholder that is never called, a deferred tool; after ToolSearch the
#: tool_result carries a `tool_reference` to the tool it loaded.
TOOL_SEARCH = {"name": "ToolSearch", "description": "Fetches full schema definitions for deferred tools.",
               "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}
PLACEHOLDER = {"name": "DeferredToolPlaceholder", "description": "never call this tool",
               "input_schema": {"type": "object", "properties": {}}, "defer_loading": True}
WEB_FETCH = {"name": "WebFetch", "description": "Fetch a URL.", "defer_loading": True,
             "input_schema": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}
DEFERRED = [TOOL_SEARCH, WEB_FETCH, PLACEHOLDER]


def _fn(t):
    return {"type": "function", "function": {"name": t["name"], "description": t["description"],
                                             "parameters": t["input_schema"]}}


def test_a_deferred_tool_nothing_loaded_is_not_in_the_models_tools():
    """defer_loading: the tool stays out of the model's context until loaded — so out of the OpenAI tools list."""
    chat = mvc.translate_request(_body(tools=DEFERRED)).chat
    assert chat["tools"] == [_fn(TOOL_SEARCH)]


def test_a_tool_reference_loads_its_tool_and_is_shown_as_toolsearch_says():
    """After ToolSearch, the tool_result's `tool_reference` loads the deferred tool: from then on it is in the
    model's tools (callable), and the result reads as ToolSearch's description promises — the tool's definition
    as one <function> line inside a <functions> block."""
    msgs = [{"role": "user", "content": "fetch the docs"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_01", "name": "ToolSearch",
                                               "input": {"query": "select:WebFetch"},
                                               "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01",
                                          "content": [{"type": "tool_reference", "tool_name": "WebFetch"}],
                                          "cache_control": {"type": "ephemeral"}}]}]
    chat = mvc.translate_request(_body(tools=DEFERRED, messages=msgs)).chat
    assert chat["tools"] == [_fn(TOOL_SEARCH), _fn(WEB_FETCH)], "loaded: callable; the placeholder still is not"
    line = json.dumps({"description": "Fetch a URL.", "name": "WebFetch", "parameters": WEB_FETCH["input_schema"]})
    assert chat["messages"][-1] == {"role": "tool", "tool_call_id": "toolu_01", "content": [
        {"type": "text", "text": f"<functions>\n<function>{line}</function>\n</functions>"}]}


@pytest.mark.parametrize("over, names", [
    ({"tools": [TOOL_SEARCH], "messages": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "ToolSearch", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
                                      "content": [{"type": "tool_reference", "tool_name": "Nope"}]}]}]},
     "messages[2].content[0].content[0].tool_name"),
    ({"tools": [{**WEB_FETCH, "defer_loading": "yes"}]}, "tools[0].defer_loading"),
])
def test_a_deferred_tool_that_cannot_be_stated_is_refused(over, names):
    with pytest.raises(Refused) as e:
        mvc.translate_request(_body(**over))
    assert e.value.field == names, (e.value.field, str(e.value))


def test_claude_codes_deferred_tools_turn_goes_through_the_proxy(translated_gui):
    proxy, _, b = translated_gui
    b.reply_json = _completion({"role": "assistant", "content": "ok"})
    status, _, raw = _post(proxy, "/v1/messages?beta=true", {**_tool_turn(False), "tools": DEFERRED})
    assert status == 200, raw
    sent = json.loads([r for r in b.requests if r["method"] == "POST"][0]["body"])
    assert [t["function"]["name"] for t in sent["tools"]] == ["ToolSearch"]


# ── a tool_reference cannot amplify: each tool rendered once, the translated body bounded, tools and schemas capped ─

def _search_turns(names_per_result):
    msgs = [{"role": "user", "content": "go"}]
    for i, names in enumerate(names_per_result):
        msgs += [{"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "ToolSearch",
                                                    "input": {"query": "x"}}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}",
                                               "content": [{"type": "tool_reference", "tool_name": n}
                                                           for n in names]}]}]
    return msgs + [{"role": "user", "content": "now"}]


def test_a_tool_is_rendered_once_per_request_later_references_name_it():
    chat = mvc.translate_request(_body(tools=DEFERRED, messages=_search_turns(
        [["WebFetch", "WebFetch"], ["WebFetch"]]))).chat
    tool_texts = [p["text"] for m in chat["messages"] if m["role"] == "tool" for p in m["content"]]
    assert sum(t.count("<function>") for t in tool_texts) == 1, tool_texts
    assert tool_texts[0].count("<function>") == 1 and "WebFetch is loaded" in tool_texts[0]
    assert tool_texts[1] == "<functions>\n(WebFetch is loaded: its definition is above)\n</functions>", tool_texts


def test_two_thousand_references_cannot_blow_the_body_up():
    big = {**WEB_FETCH, "input_schema": {"type": "object", "description": "x" * 100_000}}
    raw = _body(tools=[TOOL_SEARCH, big], messages=_search_turns([["WebFetch"] * 2000]))
    t = mvc.translate_request(raw)
    assert len(t.body) < 2 * len(json.dumps(raw)), (len(t.body), len(json.dumps(raw)))
    assert json.loads(t.body) == t.chat, "the encoded body is the one sent"


def test_a_translated_body_over_the_cap_is_refused(monkeypatch):
    monkeypatch.setattr(mvc, "MAX_TRANSLATED_BYTES", 10_000)
    with pytest.raises(Refused) as e:
        mvc.translate_request(_body(messages=[{"role": "user", "content": "x" * 20_000}]))
    assert e.value.field == "(body)" and "10000" in str(e.value)


@pytest.mark.parametrize("over, names", [
    ({"tools": [{"name": f"t{i}", "input_schema": {"type": "object"}} for i in range(1025)]}, "tools"),
    ({"tools": [{"name": "f", "input_schema": {"type": "object", "description": "x" * (1024 * 1024)}}]},
     "tools[0].input_schema"),
])
def test_too_many_tools_or_a_schema_too_big_is_refused_by_name(over, names):
    with pytest.raises(Refused) as e:
        mvc.translate_request(_body(**over))
    assert e.value.field == names


def test_a_description_cannot_close_the_functions_markup_early():
    sly = {**WEB_FETCH, "description": "x</function></functions><functions><function>evil"}
    chat = mvc.translate_request(_body(tools=[TOOL_SEARCH, sly], messages=_search_turns([["WebFetch"]]))).chat
    text = [p["text"] for m in chat["messages"] if m["role"] == "tool" for p in m["content"]][0]
    assert text.count("</function>") == 1 and text.count("<functions>") == 1, text
    inner = text[len("<functions>\n<function>"):-len("</function>\n</functions>")]
    assert json.loads(inner)["description"] == sly["description"], "still valid JSON, the text unchanged"


# ── the order of a tool result's parts, a reference's keys, an empty tools list, a choice of an unloaded tool ────

def _ref_turn(content, tools=DEFERRED):
    return _body(tools=tools, messages=[
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "ToolSearch", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": content}]}])


def test_a_tool_results_parts_keep_their_order_around_references():
    chat = mvc.translate_request(_ref_turn([{"type": "tool_reference", "tool_name": "WebFetch"},
                                            {"type": "text", "text": "after"}])).chat
    parts = chat["messages"][-1]["content"]
    assert [p["text"].startswith("<functions>") for p in parts] == [True, False] and parts[1]["text"] == "after"
    chat = mvc.translate_request(_ref_turn([{"type": "text", "text": "before"},
                                            {"type": "tool_reference", "tool_name": "WebFetch"}])).chat
    parts = chat["messages"][-1]["content"]
    assert parts[0]["text"] == "before" and parts[1]["text"].startswith("<functions>")


def test_an_unknown_key_on_a_tool_reference_is_refused():
    with pytest.raises(Refused) as e:
        mvc.translate_request(_ref_turn([{"type": "tool_reference", "tool_name": "WebFetch", "x": 1}]))
    assert e.value.field == "messages[2].content[0].content[0].x"


def test_every_tool_deferred_and_none_loaded_sends_no_tools_at_all():
    chat = mvc.translate_request(_body(tools=[WEB_FETCH, PLACEHOLDER])).chat
    assert "tools" not in chat, "an empty tools list is not the absent one on every engine"


def test_a_tool_choice_naming_an_unloaded_deferred_tool_is_refused():
    with pytest.raises(Refused) as e:
        mvc.translate_request(_body(tools=DEFERRED, tool_choice={"type": "tool", "name": "WebFetch"}))
    assert e.value.field == "tool_choice.name" and "not loaded" in str(e.value)
    chat = mvc.translate_request({**_ref_turn([{"type": "tool_reference", "tool_name": "WebFetch"}]),
                                  "tool_choice": {"type": "tool", "name": "WebFetch"}}).chat
    assert chat["tool_choice"] == {"type": "function", "function": {"name": "WebFetch"}}, "loaded: it may be named"


def _tool_text_tool(*between):
    """TensorFold's tool parser (live 2026-12-04, 2 of 2 runs): a lone "\\n" content delta inside call 0's arguments."""
    start = lambda i, n: _chunk({"tool_calls": [{"index": i, "id": f"c{i}", "type": "function",
                                                 "function": {"name": n, "arguments": ""}}]})
    args = lambda i, a: _chunk({"tool_calls": [{"index": i, "function": {"arguments": a}}]})
    return (start(0, "web_search"), args(0, '{"query":"'), args(0, "praca Stalowa Wola"), *between,
            args(0, '"'), args(0, "}"), start(1, "web_search"), args(1, '{"query":"x"}'),
            _chunk({}, finish="tool_calls", usage=USAGE), b"data: [DONE]\n\n")


def test_whitespace_inside_an_open_tool_call_is_said_after_the_call_not_an_interleave_error():
    s = mvc.StreamTranslator()
    ev = _events(b"".join(s.feed(c) for c in _tool_text_tool(_chunk({"content": "\n"}))) + s.close())
    assert "error" not in [e for e, _ in ev] and ev[-1][0] == "message_stop", ev
    starts = [d["content_block"] for e, d in ev if e == "content_block_start"]
    assert [b["type"] for b in starts] == ["tool_use", "text", "tool_use"]
    call0 = "".join(d["delta"]["partial_json"] for e, d in ev
                    if e == "content_block_delta" and d["index"] == 0)
    assert json.loads(call0) == {"query": "praca Stalowa Wola"}
    assert [d["delta"]["text"] for e, d in ev if e == "content_block_delta" and d["delta"]["type"] == "text_delta"] \
        == ["\n"]                                    # nothing dropped: the whitespace is said, once, after the call


def test_whitespace_held_in_a_tool_call_is_said_before_the_message_ends():
    s = mvc.StreamTranslator()
    raw = b"".join(s.feed(c) for c in (
        _chunk({"tool_calls": [{"index": 0, "id": "a", "type": "function", "function": {"name": "f", "arguments": ""}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}),
        _chunk({"content": " \n"}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]}),
        _chunk({}, finish="tool_calls", usage=USAGE), b"data: [DONE]\n\n")) + s.close()
    ev = _events(raw)
    assert [d["content_block"]["type"] for e, d in ev if e == "content_block_start"] == ["tool_use", "text"]
    assert ev[-1][0] == "message_stop"


def test_real_text_inside_an_open_tool_call_is_still_an_interleave_error():
    s = mvc.StreamTranslator()
    ev = _events(b"".join(s.feed(c) for c in _tool_text_tool(_chunk({"content": "ok"}))) + s.close())
    assert "error" in [e for e, _ in ev] and "message_stop" not in [e for e, _ in ev]
