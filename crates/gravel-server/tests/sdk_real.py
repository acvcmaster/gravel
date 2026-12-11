#!/usr/bin/env python3
"""End-to-end check of `gravel serve` with the official SDKs, against the real model.

The sibling of `sdk_e2e.py`, which checks exact output against the mock backend. A real model's wording
changes, so this checks structure, counts and limits, and only words that a right answer must have.

Not run by `cargo test`: it needs a card, the pack, 18 GB of RAM, and a venv with `openai`, `anthropic` and
`prometheus_client`. It starts the server on a free port of the loopback interface and always stops it:

    cargo build --release -p gravel
    python crates/gravel-server/tests/sdk_real.py target/release/gravel --pack models/qwen4-35b-a3b.gravel \
        --gpu 0 --dense int8
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

import anthropic
import openai
from prometheus_client.parser import text_string_to_metric_families

KEY = "sdk-real-key"
FAILURES = []
ARGUMENT = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
TOOLS = {
    "get_weather": "Gets the current weather in a city.",
    "get_time": "Gets the current local time in a city.",
}
OPENAI_TOOLS = [
    {"type": "function", "function": {"name": name, "description": text, "parameters": ARGUMENT}}
    for name, text in TOOLS.items()
]
ANTHROPIC_TOOLS = [
    {"name": name, "description": text, "input_schema": ARGUMENT} for name, text in TOOLS.items()
]
# Version 2 of the Anthropic SDK has no argument for it, but the API takes it.
GREEDY = {"extra_body": {"temperature": 0}}


def check(name, condition, detail=""):
    """Records and prints one check."""
    detail = str(detail).replace("\n", "\\n")[:200]
    print(f"{'ok  ' if condition else 'FAIL'} {name}{f'  [{detail}]' if detail else ''}", flush=True)
    if not condition:
        FAILURES.append(name)


def ask(text):
    """A conversation with one question."""
    return [{"role": "user", "content": text}]


def refused(name, kinds, call):
    """Checks that a call raises an error of a kind, and returns it."""
    try:
        call()
    except kinds as error:
        check(name, True, error)
        return error
    except Exception as error:  # noqa: BLE001
        check(name, False, f"{type(error).__name__}: {error}")
        return None
    check(name, False, "no error")
    return None


def put_together(chunks):
    """The parts of a streamed `OpenAI` answer."""
    out = {"text": "", "reasoning": "", "calls": {}, "finish": None, "usages": []}
    for chunk in chunks:
        if chunk.usage is not None:
            out["usages"].append(chunk.usage)
        for choice in chunk.choices:
            out["finish"] = choice.finish_reason or out["finish"]
            out["text"] += choice.delta.content or ""
            out["reasoning"] += (choice.delta.model_extra or {}).get("reasoning_content") or ""
            for delta in choice.delta.tool_calls or []:
                call = out["calls"].setdefault(delta.index, {"name": "", "arguments": "", "id": None})
                call["id"] = delta.id or call["id"]
                call["name"] += delta.function.name or ""
                call["arguments"] += delta.function.arguments or ""
    out["calls"] = list(out["calls"].values())
    return out


def openai_client(base):
    """The `OpenAI` SDK on the server."""
    return openai.OpenAI(base_url=f"{base}/v1", api_key=KEY, max_retries=0, timeout=300)


def anthropic_client(base):
    """The Anthropic SDK on the server."""
    return anthropic.Anthropic(base_url=base, api_key=KEY, max_retries=0, timeout=300)


def check_openai(base):
    """Answers, streams, reasoning, limits and errors of the `OpenAI` SDK."""
    client = openai_client(base)
    create = client.chat.completions.create
    quick = {"model": "any", "temperature": 0, "reasoning_effort": "none"}

    model = client.models.list().data[0]
    check("openai models", model.id == "qwen4-35b-a3b", model.id)

    question = ask("What is 17 + 25? Answer with the number only.")
    reply = create(messages=question, **quick)
    choice = reply.choices[0]
    check("openai chat", "42" in choice.message.content and choice.finish_reason == "stop", choice.message.content)
    check("openai no reasoning when off", not (choice.message.model_extra or {}).get("reasoning_content"))
    usage = reply.usage
    check("openai usage adds up", usage.total_tokens == usage.prompt_tokens + usage.completion_tokens > usage.prompt_tokens > 10, usage)

    reply = create(model="any", messages=question, temperature=0, reasoning_effort="low", max_tokens=2000)
    reasoning = (reply.choices[0].message.model_extra or {}).get("reasoning_content") or ""
    counted = reply.usage.completion_tokens_details.reasoning_tokens
    check("openai reasoning", "42" in reply.choices[0].message.content and counted < reply.usage.completion_tokens and (counted > 1) == bool(reasoning), f"{counted} tokens: {reasoning}")

    options = {"include_usage": True, "continuous_usage_stats": True}
    stream = create(model="any", messages=ask("Is 91 a prime number? Think about it, then answer in one sentence."), stream=True, stream_options=options, max_tokens=3000)
    told = put_together(stream)
    counts = [usage.completion_tokens for usage in told["usages"]]
    check("openai stream with reasoning", told["finish"] == "stop" and "7" in told["text"] and told["reasoning"], told["text"])
    check("openai running counts", counts == sorted(counts) and len(set(counts)) > 10 and counts[0] <= 2, f"{len(counts)} from {counts[0]} to {counts[-1]}")

    told = put_together(create(messages=question, stream=True, stream_options={"include_usage": True}, **quick))
    check("openai usage once by default", len(told["usages"]) == 1 and told["usages"][0].completion_tokens > 0, len(told["usages"]))
    with client.chat.completions.stream(messages=question, **quick) as stream:
        final = stream.get_final_completion()
    check("openai stream helper", "42" in final.choices[0].message.content, final.choices[0].message.content)

    count = ask("Count from 1 to 20 in digits, separated by a comma and a space. Nothing else.")
    for stream in (False, True):
        kind = "stream" if stream else "whole"
        if stream:
            told = put_together(create(messages=count, stop=["8", "zebra"], stream=True, **quick))
            text, finish = told["text"], told["finish"]
        else:
            choice = create(messages=count, stop=["8", "zebra"], **quick).choices[0]
            text, finish = choice.message.content, choice.finish_reason
        check(f"openai stop sequence, {kind}", "7" in text and "8" not in text and finish == "stop", text)

    reply = create(messages=count, max_tokens=7, **quick)
    check("openai token limit", reply.choices[0].finish_reason == "length" and reply.usage.completion_tokens == 7, reply.usage.completion_tokens)
    told = put_together(create(messages=count, max_completion_tokens=7, stream=True, stream_options=options, **quick))
    check("openai token limit, stream", told["finish"] == "length" and told["usages"][-1].completion_tokens == 7)

    open_answer = ask("What is the capital of France?") + [{"role": "assistant", "content": "The capital of France is the city of"}]
    reply = create(messages=open_answer, **quick)
    text = reply.choices[0].message.content
    check("openai continues the last answer", text.lstrip(" *").startswith("Paris"), repr(text))

    reply = client.completions.create(model="any", prompt="The capital of France is", max_tokens=8, temperature=0)
    check("openai completion", "Paris" in reply.choices[0].text and reply.choices[0].finish_reason == "length", reply.choices[0].text)
    chunks = list(client.completions.create(model="any", prompt="1, 2, 3, 4,", max_tokens=12, temperature=0, stream=True))
    text = "".join(chunk.choices[0].text for chunk in chunks)
    check("openai completion streamed", "5, 6" in text, text)

    bad = openai.BadRequestError
    error = refused("openai refuses response_format", bad, lambda: create(messages=question, response_format={"type": "json_object"}, **quick))
    check("openai names the field", error and error.param == "response_format")
    error = refused("openai refuses more than the context", bad, lambda: create(messages=question, max_tokens=10_000_000, **quick))
    check("openai context error code", error and error.code == "context_length_exceeded", error and error.code)
    refused("openai refuses an open answer with a space", bad, lambda: create(messages=ask("hi") + [{"role": "assistant", "content": "Well, "}], **quick))
    refused("openai refuses a wrong key", openai.AuthenticationError, lambda: openai.OpenAI(base_url=f"{base}/v1", api_key="wrong", max_retries=0).models.list())


def city(arguments):
    """The argument of a call, checked."""
    value = json.loads(arguments) if isinstance(arguments, str) else arguments
    return value.get("city")


def check_openai_tools(base):
    """Tool calls that the model makes by itself and calls that it is made to make."""
    client = openai_client(base)
    create = client.chat.completions.create
    common = {"model": "any", "tools": OPENAI_TOOLS, "temperature": 0, "max_tokens": 3000}
    weather = ask("What is the weather in Paris right now?")

    reply = create(messages=weather, reasoning_effort="low", **common)
    choice = reply.choices[0]
    calls = choice.message.tool_calls or []
    check("openai tool call", choice.finish_reason == "tool_calls" and [call.function.name for call in calls] == ["get_weather"] and city(calls[0].function.arguments) == "Paris", calls)
    if calls:
        history = weather + [
            choice.message.model_dump(exclude_none=True),
            {"role": "tool", "tool_call_id": calls[0].id, "content": "17 degrees, light rain"},
        ]
        reply = create(messages=history, reasoning_effort="none", **common)
        check("openai tool result", "17" in (reply.choices[0].message.content or ""), reply.choices[0].message.content)

    with client.chat.completions.stream(messages=weather, reasoning_effort="none", **common) as stream:
        final = stream.get_final_completion()
    calls = final.choices[0].message.tool_calls or []
    check("openai tool call, stream helper", len(calls) == 1 and city(calls[0].function.arguments) == "Paris", calls)

    unrelated = ask("Just say hello to me. Do not use any tool.")
    time_tool = {"type": "function", "function": {"name": "get_time"}}
    for effort in ("none", "low"):
        for choice in ("required", time_tool):
            name = choice if choice == "required" else "named"
            told = put_together(create(messages=unrelated, reasoning_effort=effort, tool_choice=choice, stream=True, stream_options={"include_usage": True}, **common))
            calls = told["calls"]
            right = calls and all(call["name"] in TOOLS and isinstance(json.loads(call["arguments"]), dict) for call in calls)
            check(f"openai {name} call, stream, effort {effort}", right and told["finish"] == "tool_calls" and not told["text"], calls)
            check(f"openai {name} call has usage", told["usages"][-1].completion_tokens > 10, told["usages"][-1].completion_tokens)
            if name == "named":
                check("openai named call is the named tool, once", [call["name"] for call in calls] == ["get_time"])

            whole = create(messages=unrelated, reasoning_effort=effort, tool_choice=choice, **common).choices[0]
            calls = whole.message.tool_calls or []
            check(f"openai {name} call, whole, effort {effort}", calls and whole.finish_reason == "tool_calls" and not whole.message.content, calls)

    reply = create(messages=ask("What time is it in Tokyo?"), tool_choice="required", reasoning_effort="none", **common)
    calls = reply.choices[0].message.tool_calls
    check("openai required call picks the right tool", calls[0].function.name == "get_time" and city(calls[0].function.arguments) == "Tokyo", calls)

    both = ask("What is the weather in Paris, and what is the weather in Rome? Look both up now.")
    reply = create(messages=both, reasoning_effort="none", **common)
    calls = reply.choices[0].message.tool_calls or []
    check("openai parallel calls", sorted(city(call.function.arguments) for call in calls) == ["Paris", "Rome"], calls)
    reply = create(messages=both, reasoning_effort="none", parallel_tool_calls=False, **common)
    check("openai one call at a time", len(reply.choices[0].message.tool_calls or []) == 1)

    reply = create(messages=weather, reasoning_effort="none", tool_choice="none", **common)
    check("openai no call when none", not reply.choices[0].message.tool_calls, reply.choices[0].message.content)

    reply = create(**{**common, "max_tokens": 4}, messages=unrelated, tool_choice="required", reasoning_effort="none")
    check("openai token limit wins over a required call", reply.choices[0].finish_reason == "length" and reply.usage.completion_tokens == 4)


def check_anthropic(base):
    """Messages, streams, thinking, limits and errors of the Anthropic SDK."""
    client = anthropic_client(base)
    create = client.messages.create
    common = {"model": "any", "max_tokens": 2000, **GREEDY}

    question = ask("What is 17 + 25? Answer with the number only.")
    reply = create(messages=question, system="You are a calculator.", **common)
    check("anthropic message", "42" in reply.content[0].text and reply.stop_reason == "end_turn", reply.content[0].text)
    counted = client.messages.count_tokens(model="any", messages=question, system="You are a calculator.")
    check("anthropic count_tokens is what runs", counted.input_tokens == reply.usage.input_tokens, counted.input_tokens)

    with client.messages.stream(messages=question, **common) as stream:
        text = "".join(stream.text_stream)
        final = stream.get_final_message()
    check("anthropic stream helper", "42" in text and final.content[0].text == text and final.usage.output_tokens > 0, final.usage)
    kinds = [event.type for event in create(messages=question, stream=True, **common)]
    check("anthropic stream order", kinds[:2] == ["message_start", "content_block_start"] and kinds[-3:] == ["content_block_stop", "message_delta", "message_stop"], kinds)

    prime = ask("Is 91 a prime number? Answer in one sentence.")
    thinking = {"type": "enabled", "budget_tokens": 1500}
    with client.messages.stream(messages=prime, thinking=thinking, model="any", max_tokens=3000) as stream:
        final = stream.get_final_message()
    kinds = [block.type for block in final.content]
    check("anthropic thinking", kinds == ["thinking", "text"] and "7" in final.content[-1].text, final.content[-1])
    again = prime + [
        {"role": "assistant", "content": [block.model_dump(exclude_none=True) for block in final.content]},
        {"role": "user", "content": "And 97? One sentence."},
    ]
    reply = create(messages=again, **common)
    check("anthropic thinking sent back", reply.stop_reason == "end_turn" and "97" in reply.content[0].text, reply.content[0].text)
    reply = create(messages=prime, thinking={"type": "enabled", "budget_tokens": 12}, model="any", max_tokens=3000)
    kinds = [block.type for block in reply.content]
    words = len(reply.content[0].thinking.split()) if kinds[0] == "thinking" else 0
    check("anthropic thinking budget", kinds[-1] == "text" and words <= 12, f"{kinds} {words} words of thinking")

    count = ask("Count from 1 to 20 in digits, separated by a comma and a space. Nothing else.")
    reply = create(messages=count, stop_sequences=["8"], **common)
    check("anthropic stop sequence", reply.stop_reason == "stop_sequence" and reply.stop_sequence == "8" and "8" not in reply.content[0].text, reply.content[0].text)
    reply = create(messages=count, model="any", max_tokens=7, **GREEDY)
    check("anthropic token limit", reply.stop_reason == "max_tokens" and reply.usage.output_tokens == 7, reply.usage.output_tokens)

    open_answer = ask("What is the capital of France?") + [{"role": "assistant", "content": "The capital of France is the city of"}]
    with client.messages.stream(messages=open_answer, **common) as stream:
        text = "".join(stream.text_stream)
    check("anthropic continues the last answer", text.lstrip(" *").startswith("Paris"), repr(text))

    bad = anthropic.BadRequestError
    refused("anthropic refuses thinking after an answer began", bad, lambda: create(messages=open_answer, thinking=thinking, **common))
    refused("anthropic refuses no messages", bad, lambda: create(messages=[], **common))
    refused("anthropic refuses a wrong key", anthropic.AuthenticationError, lambda: anthropic.Anthropic(base_url=base, api_key="wrong", max_retries=0).messages.create(messages=question, **common))


def check_anthropic_tools(base):
    """Tool use of the Anthropic SDK."""
    client = anthropic_client(base)
    create = client.messages.create
    common = {"model": "any", "max_tokens": 2000, "tools": ANTHROPIC_TOOLS, **GREEDY}
    uses = lambda message: [block for block in message.content if block.type == "tool_use"]  # noqa: E731

    weather = ask("What is the weather in Paris right now?")
    reply = create(messages=weather, **common)
    found = uses(reply)
    check("anthropic tool_use", reply.stop_reason == "tool_use" and [use.name for use in found] == ["get_weather"] and city(found[0].input) == "Paris", found)
    if found:
        result = {"type": "tool_result", "tool_use_id": found[0].id, "content": "17 degrees, light rain"}
        history = weather + [
            {"role": "assistant", "content": [block.model_dump(exclude_none=True) for block in reply.content]},
            {"role": "user", "content": [result]},
        ]
        reply = create(messages=history, **common)
        check("anthropic tool_result", "17" in reply.content[0].text, reply.content[0].text)

    reply = create(messages=weather, tool_choice={"type": "none"}, **common)
    check("anthropic no call when none", not uses(reply) and reply.stop_reason == "end_turn", reply.content[0])

    unrelated = ask("Just say hello to me. Do not use any tool.")
    for choice in ({"type": "any"}, {"type": "any", "disable_parallel_tool_use": True}, {"type": "tool", "name": "get_time"}):
        for thinking in ({"type": "disabled"}, {"type": "enabled", "budget_tokens": 200}):
            label = f"{choice}, thinking {thinking['type']}"
            with client.messages.stream(messages=unrelated, tool_choice=choice, thinking=thinking, **common) as stream:
                final = stream.get_final_message()
            found = uses(final)
            names = [use.name for use in found]
            right = names == ["get_time"] if choice["type"] == "tool" else names and all(name in TOOLS for name in names)
            check(f"anthropic forced, {label}", right and final.stop_reason == "tool_use", found)
            if "disable_parallel_tool_use" in choice:
                check("anthropic one forced call", len(found) == 1)
            check("anthropic forced call has no text", all(block.type != "text" for block in final.content))


def samples(base):
    """Every sample of `/metrics`, by name and labels."""
    with urllib.request.urlopen(f"{base}/metrics", timeout=10) as response:
        text = response.read().decode()
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(text)
        for sample in family.samples
    }


def value(found, name, **labels):
    """One sample."""
    return found.get((name, tuple(sorted(labels.items()))), 0)


def idle(base):
    """Waits until the engine has no request, and returns the seconds it took, or None."""
    start = time.monotonic()
    while time.monotonic() - start < 20:
        if value(samples(base), "gravel_slots_active") == 0:
            return time.monotonic() - start
        time.sleep(0.01)
    return None


ESSAY = ask("Write a very long and detailed essay of at least 3000 words about the history of bridges.")


def check_disconnects(base):
    """A client that leaves in the middle frees the engine, and the next one gets its answer."""
    openai_stream = openai_client(base).chat.completions.create(model="any", messages=ESSAY, reasoning_effort="none", stream=True)
    iterator = iter(openai_stream)
    for _ in range(20):
        next(iterator)
    openai_stream.close()
    took = idle(base)
    check("openai disconnect frees the engine", took is not None and took < 2, took)
    cancelled = value(samples(base), "gravel_requests_total", api="openai_chat", outcome="cancelled")
    check("openai disconnect counts as cancelled", cancelled == 1, cancelled)

    with anthropic_client(base).messages.stream(model="any", max_tokens=5000, messages=ESSAY) as stream:
        for _, _ in zip(range(20), stream.text_stream):
            pass
    took = idle(base)
    check("anthropic disconnect frees the engine", took is not None and took < 2, took)
    cancelled = value(samples(base), "gravel_requests_total", api="anthropic_messages", outcome="cancelled")
    check("anthropic disconnect counts as cancelled", cancelled == 1, cancelled)

    before = value(samples(base), "gravel_decode_tokens_total")
    time.sleep(0.5)
    check("nothing generates after a disconnect", value(samples(base), "gravel_decode_tokens_total") == before)

    # A whole response has no chunks, and a long prompt has none either until it has run.
    impatient = openai.OpenAI(base_url=f"{base}/v1", api_key=KEY, max_retries=0, timeout=1.5)
    refused("openai client gives up on a whole response", openai.APITimeoutError, lambda: impatient.chat.completions.create(model="any", messages=ESSAY, reasoning_effort="none"))
    took = idle(base)
    check("a timeout frees the engine", took is not None and took < 2, took)
    prompt = ask("word " * 20_000 + "\nWhat is this?")
    impatient = openai.OpenAI(base_url=f"{base}/v1", api_key=KEY, max_retries=0, timeout=1.0)
    refused("openai client gives up during a prompt", openai.APITimeoutError, lambda: impatient.chat.completions.create(model="any", messages=prompt, max_tokens=5))
    took = idle(base)
    check("leaving during a prompt frees the engine", took is not None and took < 4, took)

    reply = openai_client(base).chat.completions.create(model="any", messages=ask("Say hello."), reasoning_effort="none")
    check("the next request is answered", reply.choices[0].finish_reason == "stop", reply.choices[0].message.content)


def check_several(base):
    """Requests of both APIs at the same time all get their own answer."""
    sums = {number: None for number in range(3, 7)}

    def run(number):
        question = ask(f"What is {number} times 100? Answer with the number only.")
        if number % 2:
            reply = openai_client(base).chat.completions.create(model="any", messages=question, reasoning_effort="none", temperature=0)
            sums[number] = reply.choices[0].message.content
        else:
            reply = anthropic_client(base).messages.create(model="any", messages=question, max_tokens=50, **GREEDY)
            sums[number] = reply.content[0].text

    threads = [threading.Thread(target=run, args=(number,)) for number in sums]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    check("requests at the same time", all(text and str(number * 100) in text for number, text in sums.items()), sums)


def check_metrics(base):
    """The engine's counters move during a long request."""
    idle(base)
    names = [
        ("gravel_ngram_reads_total", {}),
        ("gravel_ngram_read_seconds_count", {}),
        ("gravel_expert_hits_total", {"tier": "main"}),
        ("gravel_decode_tokens_total", {}),
    ]
    stream = openai_client(base).chat.completions.create(model="any", messages=ESSAY, reasoning_effort="none", stream=True, max_tokens=700)
    iterator = iter(stream)
    next(iterator)
    seen = []
    for _ in range(3):
        found = samples(base)
        seen.append([value(found, name, **labels) for name, labels in names])
        until = time.monotonic() + 1.2
        while time.monotonic() < until and next(iterator, None) is not None:
            pass
    running = value(samples(base), "gravel_slots_active") == 1
    stream.close()
    for at, (name, _) in enumerate(names):
        steps = [row[at] for row in seen]
        check(f"{name} moves during a request", steps[0] < steps[1] < steps[2], steps)
    check("that request was still running", running)
    idle(base)
    found = samples(base)
    reads, counted = (value(found, name) for name in ("gravel_ngram_reads_total", "gravel_ngram_read_seconds_count"))
    check("every n-gram read is in the histogram", reads == counted > 0, f"{reads} {counted}")


def start(arguments):
    """Starts the server on a free port."""
    return subprocess.Popen(
        [arguments[0], "serve", *arguments[1:], "--listen", "127.0.0.1:0"],
        stderr=subprocess.PIPE,
        text=True,
        env=dict(os.environ, GRAVEL_API_KEY=KEY, NO_COLOR="1"),
    )


def listens(server):
    """Waits until the server listens. Returns its address, or None if it ended, and the rest of its log."""
    address = None
    for line in server.stderr:
        print(f"     {line.rstrip()}", flush=True)
        if "listening on" in line:
            address = line.split("listening on")[1].split()[0]
            break
    log = []
    threading.Thread(target=lambda: log.extend(server.stderr), daemon=True).start()
    return address, log


def main():
    """Starts the server, runs every group of checks and reports."""
    # `timeout` of the job queue sends this, and the server must not outlive the script.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    server = start(sys.argv[1:])
    try:
        base, log = listens(server)
        if base is None:
            sys.exit(f"the server did not start: exit code {server.wait()}")
        print(f"openai {openai.__version__}, anthropic {anthropic.__version__}, {base}", flush=True)
        for group in (
            check_openai,
            check_openai_tools,
            check_anthropic,
            check_anthropic_tools,
            check_disconnects,
            check_several,
            check_metrics,
        ):
            try:
                group(base)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                check(f"{group.__name__} runs to its end", False)
        errors = [line for line in log if "ERROR" in line]
        check("the server logged no error", not errors, errors[:3])
        check("the server is still running", server.poll() is None)
        print("".join(f"     {line}" for line in log if "tok/s |" in line)[-3000:])
    finally:
        server.terminate()
        try:
            code = server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()
            code = server.wait()
    check("the server ends at SIGTERM", code == 143, code)
    print(f"\n{'ALL PASSED' if not FAILURES else 'FAILED: ' + ', '.join(FAILURES)}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
