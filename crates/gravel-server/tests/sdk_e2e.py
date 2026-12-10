#!/usr/bin/env python3
"""End-to-end check of the server with the official SDKs, over loopback, against the mock backend.

Not run by `cargo test`, as it needs a venv with `openai`, `anthropic` and `prometheus_client`:

    cargo build --example mock_server -p gravel-server
    python tests/sdk_e2e.py target/debug/examples/mock_server
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

import anthropic
import openai
import prometheus_client
from prometheus_client.parser import text_string_to_metric_families

KEY = "sdk-e2e-key"
PNG = "iVBORw0KGgo="
IMAGE_URL = "https://example.invalid/cat.png"
FAILURES = []


def check(name, condition, detail=""):
    """Records and prints one check."""
    print(f"{'ok  ' if condition else 'FAIL'} {name}{f'  [{detail}]' if detail else ''}")
    if not condition:
        FAILURES.append(name)


def openai_tools():
    """Two function tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": "A tool.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
        for name in ("weather", "time")
    ]


def anthropic_tools():
    """Two tools."""
    return [
        {
            "name": name,
            "description": "A tool.",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
        for name in ("weather", "time")
    ]


USER = [{"role": "user", "content": "hi"}]
HELLO = "Hello from the mock backend."


def check_openai(base):
    """The `OpenAI` SDK: both forms of everything, then its error types."""
    client = openai.OpenAI(base_url=f"{base}/v1", api_key=KEY, max_retries=0)

    reply = client.chat.completions.create(model="any", messages=USER)
    check("openai chat", reply.choices[0].message.content == HELLO, reply.choices[0].message.content)
    check("openai usage", reply.usage.total_tokens == 7, str(reply.usage.total_tokens))

    chunks = list(
        client.chat.completions.create(
            model="any", messages=USER, stream=True, stream_options={"include_usage": True}
        )
    )
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    check("openai stream text", text == HELLO, f"{len(chunks)} chunks: {text!r}")
    check("openai stream usage", chunks[-1].usage.total_tokens == 7 and not chunks[-1].choices)
    finishes = [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason]
    check("openai stream finish", finishes == ["stop"], str(finishes))

    with client.chat.completions.stream(model="any", messages=USER) as stream:
        final = stream.get_final_completion()
    check("openai stream helper", final.choices[0].message.content == HELLO)

    reply = client.chat.completions.create(model="any", messages=USER, tools=openai_tools())
    call = reply.choices[0].message.tool_calls[0]
    check("openai tool call", reply.choices[0].finish_reason == "tool_calls" and call.function.name == "weather")
    check("openai tool arguments", json.loads(call.function.arguments) == {"city": "Paris"}, call.function.arguments)

    calls = {}
    finish = None
    for chunk in client.chat.completions.create(
        model="any",
        messages=[{"role": "user", "content": "__parallel__"}],
        tools=openai_tools(),
        stream=True,
    ):
        finish = chunk.choices[0].finish_reason or finish
        for delta in chunk.choices[0].delta.tool_calls or []:
            entry = calls.setdefault(delta.index, {"id": None, "name": None, "arguments": ""})
            entry["id"] = delta.id or entry["id"]
            entry["name"] = delta.function.name or entry["name"]
            entry["arguments"] += delta.function.arguments or ""
    check(
        "openai streamed parallel tool calls",
        finish == "tool_calls"
        and [c["name"] for c in calls.values()] == ["weather", "time"]
        and all(json.loads(c["arguments"]) == {"city": "Paris"} for c in calls.values())
        and len({c["id"] for c in calls.values()}) == 2,
        json.dumps(calls),
    )

    with client.chat.completions.stream(
        model="any", messages=USER, tools=openai_tools()
    ) as stream:
        final = stream.get_final_completion()
    check(
        "openai stream helper with tools",
        final.choices[0].message.tool_calls[0].function.arguments == '{"city":"Paris"}',
    )

    reply = client.chat.completions.create(
        model="any",
        tools=openai_tools(),
        messages=[
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": "weather", "arguments": call.function.arguments},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call.id, "content": "sunny"},
        ],
    )
    check("openai tool result", reply.choices[0].message.content == "The tool said: sunny", reply.choices[0].message.content)

    image_message = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}},
                {"type": "image_url", "image_url": {"url": IMAGE_URL, "detail": "low"}},
            ],
        }
    ]
    text = client.chat.completions.create(model="any", messages=image_message).choices[0].message.content
    check("openai images", f"image/png:{len(PNG)}b64" in text and IMAGE_URL in text, text)
    text = "".join(
        c.choices[0].delta.content or ""
        for c in client.chat.completions.create(model="any", messages=image_message, stream=True)
    )
    check("openai images streamed", IMAGE_URL in text, text)

    reply = client.chat.completions.create(model="any", messages=USER, reasoning_effort="high")
    message = reply.choices[0].message
    check("openai reasoning_content", message.model_extra["reasoning_content"] == "Let me think about it.")
    reasoning = "".join(
        c.choices[0].delta.model_extra.get("reasoning_content") or ""
        for c in client.chat.completions.create(
            model="any", messages=USER, reasoning_effort="high", stream=True
        )
    )
    check("openai reasoning_content streamed", reasoning == "Let me think about it.", reasoning)

    reply = client.completions.create(model="any", prompt="once", max_tokens=100, stop=["mock"])
    check("openai completion", reply.choices[0].text == " upon a time in a ", repr(reply.choices[0].text))
    text = "".join(
        c.choices[0].text for c in client.completions.create(model="any", prompt="once", stream=True)
    )
    check("openai completion streamed", text == " upon a time in a mock", repr(text))

    models = client.models.list()
    check("openai models list", models.data[0].id == "mock-qwen4", models.data[0].id)
    check("openai models retrieve", client.models.retrieve("mock-qwen4").owned_by == "gravel")

    try:
        client.chat.completions.create(model="any", messages=USER, n=2)
        check("openai n=2", False)
    except openai.BadRequestError as error:
        check("openai n=2", error.status_code == 400 and error.param == "n", error.message)

    try:
        client.chat.completions.create(
            model="any", messages=USER, response_format={"type": "json_object"}
        )
        check("openai response_format", False)
    except openai.BadRequestError as error:
        check("openai response_format", error.param == "response_format", error.message)

    try:
        openai.OpenAI(base_url=f"{base}/v1", api_key="wrong", max_retries=0).models.list()
        check("openai wrong key", False)
    except openai.AuthenticationError as error:
        check("openai wrong key", error.status_code == 401, error.message)

    try:
        client.chat.completions.create(
            model="any", messages=[{"role": "user", "content": "__overload__"}]
        )
        check("openai overload", False)
    except openai.InternalServerError as error:
        check("openai overload", error.status_code == 503, error.message)

    try:
        list(
            client.chat.completions.create(
                model="any", messages=[{"role": "user", "content": "__stream_error__"}], stream=True
            )
        )
        check("openai mid-stream error", False)
    except openai.APIError as error:
        check("openai mid-stream error", "mid-stream" in error.message, error.message)


def check_anthropic(base):
    """The Anthropic SDK: both forms of everything, then its error types."""
    client = anthropic.Anthropic(base_url=base, api_key=KEY, max_retries=0)
    common = {"model": "any", "max_tokens": 100}

    reply = client.messages.create(messages=USER, **common)
    check("anthropic message", reply.content[0].text == HELLO and reply.stop_reason == "end_turn", reply.content[0].text)
    check("anthropic usage", reply.usage.input_tokens == 2 and reply.usage.output_tokens == 5)

    events = list(client.messages.create(messages=USER, stream=True, **common))
    kinds = [event.type for event in events]
    check(
        "anthropic raw stream order",
        kinds[0] == "message_start"
        and kinds[1] == "content_block_start"
        and kinds[-3:] == ["content_block_stop", "message_delta", "message_stop"],
        " ".join(kinds),
    )

    with client.messages.stream(messages=USER, **common) as stream:
        text = "".join(stream.text_stream)
        final = stream.get_final_message()
    check("anthropic stream helper", text == HELLO and final.content[0].text == HELLO, text)
    check("anthropic stream helper usage", final.usage.input_tokens == 2 and final.usage.output_tokens == 5)

    reply = client.messages.create(messages=USER, tools=anthropic_tools(), **common)
    use = reply.content[0]
    check("anthropic tool_use", reply.stop_reason == "tool_use" and use.name == "weather" and use.input == {"city": "Paris"}, str(use.input))

    with client.messages.stream(
        messages=[{"role": "user", "content": "__parallel__"}], tools=anthropic_tools(), **common
    ) as stream:
        final = stream.get_final_message()
    check(
        "anthropic streamed parallel tool_use",
        [block.name for block in final.content] == ["weather", "time"]
        and all(block.input == {"city": "Paris"} for block in final.content)
        and final.stop_reason == "tool_use",
        str([block.input for block in final.content]),
    )

    reply = client.messages.create(
        tools=anthropic_tools(),
        messages=[
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [use.model_dump(exclude_none=True)]},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": use.id, "content": "sunny"},
                ],
            },
        ],
        **common,
    )
    check("anthropic tool_result", reply.content[0].text == "The tool said: sunny", reply.content[0].text)

    image_message = [
        {
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}},
                {"type": "image", "source": {"type": "url", "url": IMAGE_URL}},
                {"type": "text", "text": "look", "cache_control": {"type": "ephemeral"}},
            ],
        }
    ]
    text = client.messages.create(messages=image_message, **common).content[0].text
    check("anthropic images and cache_control", f"image/png:{len(PNG)}b64" in text and IMAGE_URL in text, text)
    with client.messages.stream(messages=image_message, **common) as stream:
        text = "".join(stream.text_stream)
    check("anthropic images streamed", IMAGE_URL in text, text)

    thinking = {"type": "enabled", "budget_tokens": 2048}
    reply = client.messages.create(messages=USER, thinking=thinking, **common)
    check(
        "anthropic thinking",
        reply.content[0].type == "thinking"
        and reply.content[0].thinking == "Let me think about it."
        and reply.content[1].text == HELLO,
    )
    with client.messages.stream(messages=USER, thinking=thinking, **common) as stream:
        final = stream.get_final_message()
    check(
        "anthropic thinking streamed",
        [block.type for block in final.content] == ["thinking", "text"]
        and final.content[0].thinking == "Let me think about it.",
        str([block.type for block in final.content]),
    )
    reply = client.messages.create(
        messages=[
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": [block.model_dump(exclude_none=True) for block in final.content]},
            {"role": "user", "content": "b"},
        ],
        thinking=thinking,
        **common,
    )
    check("anthropic thinking sent back", reply.stop_reason == "end_turn")

    reply = client.messages.create(messages=USER, stop_sequences=["mock"], **common)
    check("anthropic stop_sequences", reply.stop_reason == "stop_sequence" and reply.stop_sequence == "mock")
    reply = client.messages.create(messages=USER, system="be brief", model="any", max_tokens=1)
    check("anthropic max_tokens", reply.stop_reason == "max_tokens")

    count = client.messages.count_tokens(model="any", messages=USER)
    check("anthropic count_tokens", count.input_tokens == 2, str(count.input_tokens))
    check("anthropic models list", client.models.list().data[0].id == "mock-qwen4")

    try:
        client.messages.create(messages=[], **common)
        check("anthropic empty messages", False)
    except anthropic.BadRequestError as error:
        check("anthropic empty messages", error.status_code == 400 and error.body["error"]["type"] == "invalid_request_error", error.message)

    try:
        anthropic.Anthropic(base_url=base, api_key="wrong", max_retries=0).messages.create(messages=USER, **common)
        check("anthropic wrong key", False)
    except anthropic.AuthenticationError as error:
        check("anthropic wrong key", error.status_code == 401, error.message)

    try:
        client.messages.create(messages=[{"role": "user", "content": "__overload__"}], **common)
        check("anthropic overload", False)
    except anthropic.InternalServerError as error:
        check("anthropic overload", error.status_code == 529, error.message)

    try:
        with client.messages.stream(messages=[{"role": "user", "content": "__stream_error__"}], **common) as stream:
            stream.get_final_message()
        check("anthropic mid-stream error", False)
    except anthropic.APIError as error:
        check("anthropic mid-stream error", "mid-stream" in str(error), str(error))


def scrape(base):
    """Reads `/metrics`, without any key."""
    with urllib.request.urlopen(f"{base}/metrics", timeout=5) as response:
        return response.headers["Content-Type"], response.read().decode()


def sample(base, name, labels):
    """Reads one sample through the official parser."""
    for family in text_string_to_metric_families(scrape(base)[1]):
        for found in family.samples:
            if found.name == name and found.labels == labels:
                return found.value
    return None


def wait_for_sample(base, name_labels, expected):
    """Polls a sample until it reaches a value, and returns the seconds it took, or None."""
    start = time.monotonic()
    while time.monotonic() - start < 5:
        if sample(base, *name_labels) == expected:
            return time.monotonic() - start
        time.sleep(0.005)
    return None


def check_disconnects(base):
    """Closing an SDK stream in mid-generation cancels the backend, as the metrics show."""
    openai_client = openai.OpenAI(base_url=f"{base}/v1", api_key=KEY, max_retries=0)
    stream = openai_client.chat.completions.create(
        model="any", messages=[{"role": "user", "content": "__wait_cancel__"}], stream=True
    )
    next(iter(stream))
    stream.close()
    took = wait_for_sample(
        base, ("gravel_requests_total", {"api": "openai_chat", "outcome": "cancelled"}), 1.0
    )
    check("openai client disconnect cancels", took is not None, f"{took:.3f}s" if took else "timed out")

    anthropic_client = anthropic.Anthropic(base_url=base, api_key=KEY, max_retries=0)
    with anthropic_client.messages.stream(
        model="any", max_tokens=10, messages=[{"role": "user", "content": "__wait_cancel__"}]
    ) as stream:
        next(iter(stream.text_stream))
    took = wait_for_sample(
        base, ("gravel_requests_total", {"api": "anthropic_messages", "outcome": "cancelled"}), 1.0
    )
    check("anthropic client disconnect cancels", took is not None, f"{took:.3f}s" if took else "timed out")


def check_metrics(base):
    """`/metrics` parses with `prometheus_client`, and is public."""
    content_type, text = scrape(base)
    check("metrics content type", content_type == "text/plain; version=0.0.4; charset=utf-8", content_type)
    families = list(text_string_to_metric_families(text))
    by_name = {family.name: family for family in families}
    samples = sum(len(family.samples) for family in families)
    print(f"     prometheus_client {prometheus_client.__name__}: {len(families)} families, {samples} samples, {len(text)} bytes")
    check("metrics all named gravel_", all(family.name.startswith("gravel_") for family in families))
    check("metrics all documented", all(family.documentation for family in families))
    types = {family.type for family in families}
    check("metrics types", types == {"counter", "gauge", "histogram"}, str(sorted(types)))
    ttft = by_name["gravel_time_to_first_token_seconds"]
    count = next(s.value for s in ttft.samples if s.name.endswith("_count"))
    inf = next(s.value for s in ttft.samples if s.labels.get("le") == "+Inf")
    check("metrics ttft histogram", count == inf and count > 0, f"count={count}")
    ok = sample(base, "gravel_requests_total", {"api": "openai_chat", "outcome": "ok"})
    check("metrics counted openai requests", ok and ok > 10, str(ok))
    ok = sample(base, "gravel_requests_total", {"api": "anthropic_messages", "outcome": "ok"})
    check("metrics counted anthropic requests", ok and ok > 10, str(ok))
    bad = sample(base, "gravel_requests_total", {"api": "openai_chat", "outcome": "invalid"})
    check("metrics counted invalid requests", bad == 2.0, str(bad))
    denied = sample(base, "gravel_requests_total", {"api": "anthropic_messages", "outcome": "unauthorized"})
    check("metrics counted unauthorized requests", denied == 1.0, str(denied))
    power = sample(base, "gravel_gpu_power_watts", {"gpu": "0"})
    check("metrics gpu series", power == 42.0, str(power))
    check("metrics never leak the key", KEY not in text)


def main():
    """Starts the mock server, runs every check and reports."""
    environment = dict(os.environ, GRAVEL_API_KEY=KEY)
    server = subprocess.Popen([sys.argv[1], "0"], stdout=subprocess.PIPE, text=True, env=environment)
    try:
        address = server.stdout.readline().split()[-1]
        base = f"http://{address}"
        print(f"openai {openai.__version__}, anthropic {anthropic.__version__}, server at {address}")
        check_openai(base)
        check_anthropic(base)
        check_disconnects(base)
        check_metrics(base)
    finally:
        server.terminate()
        server.wait()
    print(f"\n{'ALL PASSED' if not FAILURES else 'FAILED: ' + ', '.join(FAILURES)}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
