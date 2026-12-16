# API, doctor and bench (M5)

What was learned and decided while finishing M5. The wiring notes at the end of `docs/plan.md` describe the rest, and this file
replaces what they say about forced tool calls, continuing an answer, running token counts and the missing metrics.

## The gate

`crates/gravel-server/tests/sdk_real.py` runs the official SDKs against `gravel serve` with the real model. `sdk_e2e.py` beside it does the same
against the mock, with exact output. The script starts the server on a free port, and always stops it.

- **Greedy answers differ between requests** (seen: the same forced call got another city). Probably because swaps change which expert runs where, so
  that a near tie can fall either way, which was not checked. The script checks structure,
  counts, limits and words that a right answer must have, and never whole texts.
- **Version 2 of the Anthropic SDK has no `temperature` argument.** It goes in `extra_body`.

## Forced tool calls

`tool_choice` `required` (`any`), and a named tool.

- **The opening of a call is fixed:** `<tool_call>`, a line break, then `<function=NAME>` and a line break. The official encoder makes tokens of
  everything between `<tool_call>` and `</tool_call>` as one text, so the name is not on its own: `<function=bash>` contains the token `=b`.
  The text after the line break always starts with `<`, which starts a new token, so these tokens never depend on the arguments. An ignored test
  checks this with the real vocabulary.
- **The engine forces what is certain and checks the rest.** After the reasoning, the openings of all allowed tools are compared. Where they agree, the
  next token is forced. Where they differ, the model chooses, and a token that leads to none of them is replaced by the closest one.
- **A required call has to be finished too.** If the model ends its turn in the reasoning, only the reasoning ends. If it ends the call or the turn
  inside the arguments, the missing end is written for it, and an open value is closed where it is.
- **`Runner::replace` exists for this.** A stop token is only known once it was chosen, so forcing the next one is too late. The last token was not
  run yet, so putting another in its place costs nothing. With several tokens per window, it is the same as rejecting a draft at that place.
- **A named tool is called once,** whatever `parallel_tool_calls` says. After a required call the model is free and may make more.
- **Only the token limit ends such an answer without a call.** In a stream, a parameter that the model gives twice with different values still
  voids the call with an error, as with automatic choice.
- **The arguments are the model's.** Nothing checks them against the schema, so required parameters can be missing.

## Continuing the last answer

A last message of the assistant is continued. The official encoder has no such option, and the official processor refuses
`continue_final_message`. But its format defines the tokens of an open answer: those of the same conversation, up to the `<|im_end|>` of the last
message. That is exactly what the model had read when it wrote such an answer itself, so it can be done correctly with these limits:

| Refused | Why |
|---|---|
| White space at the end | The encoder strips it, and the model has only seen a space as the start of the next token |
| Tool calls in the message | They need their results first |
| Asking for reasoning, without any in the message | Reasoning comes before the answer |

A text that stops inside a word is accepted, although the model would have cut it into other tokens.

## Running counts

Every stream event of the engine's backend comes after a `Usage` that counts it. `stream_options.continuous_usage_stats` puts it in every chunk. It
needs `include_usage`, and is refused without it. `gravel chat` and `gravel complete` ask for it.

## Timings

Chat completions have `timings` beside the final `usage`: in a whole answer, and in the last chunk of a stream with `include_usage`. The names are those
of llama.cpp. SDKs keep unknown fields, so `reply.timings` works in the OpenAI SDK.

| Field | Meaning |
|---|---|
| `prompt_n` | Prompt tokens that ran |
| `cache_n` | Prompt tokens from the prefix cache. Both together are `usage.prompt_tokens` |
| `prompt_ms` | How long the engine worked on this prompt. Left out if it was not measured |
| `prompt_per_second` | `prompt_n` per second of that. Left out too, then |

**`prompt_ms` is the sum of the work that moved this prompt,** by the clock of the engine's thread:

- taking the slot, with restoring the state if tokens are reused;
- every pass and every window that ran tokens of this prompt, each for its whole time. The last one also chooses the first token.

It leaves out the queue, making tokens of the text, the network, and the passes and windows in which only other requests ran. **So with several slots it
is not the time that the client waited.** A window shared with other requests counts in full for each of them, and a pass is
shorter while others decode, which costs speed. Both make a prompt look slower than alone. With one slot it is the time from leaving the queue to the
first token.

**Few tokens give a low speed,** because restoring the state and the first window cost the same for 20 tokens as for 2,000. So the speed of a turn that comes
mostly from the cache says little. The time does.

The Anthropic API has no place for this and stays as it is. `gravel chat` shows `prefill N tok/s`, also for a server of another make that sends
`timings.prompt_ms`. Without it, it shows none.

## Metrics

- **The n-gram latency** needed no conversion: the engine's histogram and the exported one now have the same bounds. `Histogram::absorb` adds the counts
  bucket for bucket and refuses other bounds, and a test fails if they ever differ. A read that was issued ahead of time is only seen when the store
  looks, so its latency is an upper bound.
- **The engine's counters are published every second** during a request, and at its end.
- **Predicted expert copies** are two counters with the label `gpu`: `gravel_expert_predicted_copies_total`, the copies into the card
  that started because a window was predicted to use them, and `gravel_expert_predicted_copies_used_total`, those of them whose window
  used the expert, in time or not. They are `copies_predicted` and `copies_predicted_used` of the engine's `CardCounters`. Only the main
  card predicts, so only it has the series, from the load on and at 0 while prediction is off (`Registry::count_predictions`).
- **Two gauges per card are for the page's metrics view:** `gravel_gpu_power_limit_watts`, the limit in force, and
  `gravel_gpu_sampled_timestamp_seconds`, when the card was read. The server reads the cards every 250 ms (`SENSOR_TICK`), and the PCIe
  traffic, which takes 20 ms in each direction, every 5 s (`SUMMARY_TICK`). All values stay as they were if that fails. Only the time shows it. Their only label is `gpu`.
- **`GET /metrics/history`** holds what the page's charts need of the last hour, so that a page that opens late or again keeps its
  charts. A thread of the server samples about 40 series of `/metrics` every second (`HISTORY_STEP`), whether a page is open or not
  (about 180 µs per sample with two cards, measured once on 2026-12-14, before the six series of the experts on the SSD were added:
  `gravel_expert_ram_experts`, `_ram_lookups_total`, `_ssd_reads_total`, `_ssd_read_bytes_total`, `_prefetches_total` and `_prefetch_hits_total`). It keeps every sample of the last 5 minutes, and before them the
  last sample of every 2 s, up to an hour: about 1 MB with two cards. Samples are dropped and never averaged, so that counters stay counters.
  The answer is JSON, `{"start": S, "now": N, "step": 1, "series": [KEY, ...], "counters": [NAME, ...], "samples": [[AT, V, ...], ...]}`:
  `start` is when the process was bound, in seconds since 1970, which tells one process from the next; `now` and each `AT` are seconds since
  then; a key is the part of a line of `/metrics` before its value; a value that is not a number is `null`. `?since=SECONDS` gives only the
  samples after that time (0, the default, gives all of them, also the one taken at the start), and a time that is not a number of seconds is refused with 400. It is public, like `/metrics`, also with an API key,
  and holds nothing of any conversation (`gravel_metrics::History`).

## `gravel doctor`

It uses the engine's own code for every number, so a machine that passes also loads. The suggestion at the end is chosen in
`gravel_core::doctor::suggest`, which reads nothing from the machine. A new option is a field of `Choice` there and a part of `commands` in
`crates/gravel/src/doctor.rs`.

- **The card:** the widest memory bus, then the most SMs. Memory size is the wrong rule: the 5060 Ti holds twice the experts of the 5070, and was
  slower in the single runs so far.
- **It does not judge speed.** If a context barely fits, it says how few experts the card then holds, and nothing more.

## `gravel bench`

- **It goes through the `Backend`,** as a server does, so it needs no change when the engine's inside changes. Speeds come from the running counts.
- **Two settings run as A, B, B, A,** with a new engine each time. Each engine runs every workload once without measuring it, because the experts on
  the card start in a fixed order and adapt.
- **The number of the run comes first in the prompt,** so a prefix cache cannot help one run with an earlier one. Tokens from a cache do not count in prefill.
- **New options** go in `crates/gravel/src/bench/setting.rs`. They then show in the report and can be compared with `--against NAME=VALUE`.
- **The long prompt** is a snapshot of this repository's own documents and sources, about 65,400 tokens. Do not update it: results would not compare.
- **The commit is that of the build,** with `-dirty` if tracked files had changes.
