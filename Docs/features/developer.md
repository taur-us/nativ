# Developer

The Developer page runs and inspects the local inference server; the Dashboard and System Monitor
observe it. Sources:
[`Developer/`](../../Sources/Nativ/Features/Developer/),
[`Dashboard/`](../../Sources/Nativ/Features/Dashboard/),
[`SystemMonitor/`](../../Sources/Nativ/Features/SystemMonitor/).

## Server and endpoints

The bundled server listens on `http://127.0.0.1:8080` by default. Host and port are set in the
Developer page (`serverHost` / `serverPort`); the page lists every endpoint and copies URLs
directly. An optional server API key (`serverAPIKey`) is sent as a bearer token.

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer nativ' \
  -d '{"model":"<model-id>","messages":[{"role":"user","content":"Hi"}],"stream":false}'
```

Available routes:

- OpenAI-compatible: `/v1/chat/completions`, `/v1/responses`, `/v1/responses/compact`
  (with a compaction-capable runtime), `/v1/models`, and image, audio, and
  embeddings routes.
- Anthropic-compatible: `/v1/messages` and token-counting routes.
- Operational: `/health`, `/metrics`, cache statistics, cache reset, and model unload.

External tools consume these endpoints — see [Integrations](integrations.md).

## External engines

A model can be served by another OpenAI-compatible engine, such as [Splash](https://github.com/incoai/splash),
while Nativ's server stays the single endpoint for the app, scheduled tasks, and external tools.
List the models in `~/Library/Application Support/Nativ/remote-engines.json`:

```json
{
  "local/Qwen3.8-27B-Uncensored-4bit": {
    "base_url": "http://127.0.0.1:8091/v1",
    "model": "local/Qwen3.8-27B-Uncensored-4bit",
    "api_key": "optional"
  }
}
```

Two more steps are needed before the app lists and uses such a model. The app only lists a model
that has a Hugging Face cache folder: `models--<org>--<name>/refs/main` and a snapshot folder holding
the model's files. It also reads the top-level `model_type` in the snapshot's `config.json` and checks
it against the bundled runtime's `model-capabilities.json` to decide whether the model does text, tools
and reasoning. For an externally served model that check is wrong, because the bundled runtime never
loads it. `scripts/register_external_model.py` does both steps and writes the engines entry:

```sh
python3 scripts/register_external_model.py add \
  --id local/Example-Model \
  --model-dir /path/to/model/files \
  --base-url http://127.0.0.1:8091/v1
```

When the model's type is unknown to the bundled runtime, pass `--present-as` with a text-generation
type it knows. For example, Qwen4-35B-A3B (`model_type` `qwen4_moe`) is newer than the bundled mlx-vlm
0.8.1; served by an outside engine, it works in Nativ with `--present-as qwen3_5_moe`. That only changes
what Nativ's capability check reads: the engine serves the real model, and Nativ's bundled runtime never
loads it. The tool keeps a backup of an existing engines file and
refuses an existing cache folder unless you pass `--replace`; `remove --id local/Example-Model` undoes
both steps. The hub cache is `~/.cache/huggingface/hub` and the engines file is
`~/Library/Application Support/Nativ/remote-engines.json` unless `--hub-cache` or `--engines` say
otherwise.

Chat Completions and Responses requests for a listed model are forwarded to its engine and streamed
back, and are recorded in the same analytics as in-process requests. Models not listed run in-process
as before. The file is read per request, so edits apply without a restart.

- Nativ's per-model request defaults (sampling and thinking settings) are applied before forwarding,
  so the engine receives them in the request body. The thinking switch is sent as
  `chat_template_kwargs.enable_thinking` and the thinking budget as `thinking_token_budget`, the names
  engines such as Splash read. A structured-output `response_format` on a Responses request is sent as
  `text.format`. Changing the thinking switch during a chat changes the start of the prompt Splash
  renders, so the next reply re-reads the conversation.
- The app sends attached-document excerpts, work-pane state and one-off guidance as `transient_context`,
  and excerpts of older tool results as `tool_result_context`. Engines ignore both fields, so they are
  written into the prompt where the bundled server puts them: the excerpts ahead of the conversation
  (only for results it no longer shows, including ones compaction cleared) and the current state as the
  last message. Token counts include them, and neither block is copied into a compaction item. Unlike
  the bundled server, the summary request keeps the tool excerpts, because removing them would make the
  engine re-read the whole conversation; the model is told to leave them out of the handoff, which is
  not a guarantee.
- When there is current state to send, the engine first gets the conversation without it, capped at one
  output token. Splash keeps reusable state only at the end of a prompt, so without this the next turn
  would diverge before that point and re-read the whole conversation. The extra request does the reading
  the real one would otherwise have done.
- If that takes more than a few seconds on a streamed request, the reply starts at once and SSE comments
  keep it open. Closing it cancels the warm-up. An engine error after that point arrives as an `error`
  event in the stream, not as an HTTP status.
- The server API key, if set, is enforced as for any other model.
- The app's pre-turn token count (`/v1/responses/input_tokens`) is answered from the engine's own
  `/apply-template` and `/tokenize` routes, so the engine must offer them.
- `/v1/responses/compact` is not forwarded and returns 501 for these models. The app's automatic
  compaction does work: when a reply's prompt reaches the threshold the app sent, old tool output is
  replaced by a short placeholder (every message and call is kept, and so is a verbatim tail of recent
  turns), which costs no model call. If that still leaves the context above 60% of the threshold, as in a
  long text-only chat, the engine is asked for a handoff summary instead (the same prompt plus one
  instruction, so its prefix cache serves it), at temperature 0 and with a thinking budget of zero. The
  chat's thinking switch is left as it is: Splash renders the prompt differently with thinking off, which
  would make it re-read the whole conversation. The newest tool-call batch is always kept intact. If the
  summary fails, the chat continues uncompacted.
- Resuming a stopped reply sends the reply so far with `continue_final_message`, for the bundled server
  to extend in place. Engines such as Splash cannot extend a reply, so it is kept as the last assistant
  turn and a short user turn asks the model to carry on from exactly where it stops, with a thinking
  budget of zero; the answer carries `X-MLX-Continuation: 1`, so the app appends it to the reply. As in
  the bundled server, the current state is left out and nothing is compacted. This is approximate: the
  model can repeat or reformat the end of the reply. A reply stopped before any visible text is answered
  again from the start.
- While an engine's `/status` reports it ready, `/health` and `/metrics` show the listed model as loaded
  with the engine's context size, so the app sizes its compaction threshold from it. The engine's
  `/metrics` memory in use is passed to the app as the peak-memory figure (the engine has no per-reply peak),
  and analytics store it as that reply's peak memory.
  `/health` also says that model is ready. Only the first ready engine is reported as loaded, and nothing is
  reported while a model is loaded or loading in-process, so with several engines or a mixed setup the app
  may size its threshold from another model's context. A chat whose stored compaction item came from another server (for example an in-process
  compaction made before the model was listed here) carries on without it, with a note saying so.
- A listed model is never loaded in-process, including at start-up when it is the active model. That
  holds for every model the engines file names, even one whose entry has a mistake in it. If the file
  stops being readable, for instance half way through an edit, the server keeps what it last read. If it
  has never been readable, the server cannot tell which models are external, so it loads none until the
  file is fixed. Removing the file turns forwarding off.
- A listed model is recognised by its files as well as its name: its id in another letter case, a path
  into its Hugging Face cache folder, or a link to that folder is forwarded like the id, or refused.
  The same check covers loads that bypass the model cache, such as realtime voice sessions and a draft
  model setting that names a listed model.
  `/v1/models/load` answers that it is loaded without doing anything, which is what the Integrations tab
  needs. Any other route that would load it, such as the Anthropic Messages API, answers with an error
  (501 from the loader, which a route may report under its own status). So an integration that only speaks
  an unforwarded API does not work with a forwarded model.
- Model-load settings such as KV-cache bits, prefix caching, and draft models belong to the engine and
  have no effect on a forwarded model.
  When the active model is a listed one, the app's draft model launch options are dropped with it, so
  that drafter is not loaded beside a local model chosen later.

## Hugging Face token

A Hugging Face token enables downloading gated models. Set it in the Developer page or via
`HF_TOKEN`; it is applied to the server environment on start.

## Logs

Live server output is searchable and filterable in the Developer page, alongside runtime details
and server health. Logs are the first place to check when a model fails to load or a request
errors.

## Dashboard (analytics)

The Dashboard reports request volume, token usage, time to first token, decode speed, per-model
performance, and recent activity, backed by
[`NativAnalyticsStore`](../../Sources/Nativ/Features/Dashboard/NativAnalyticsStore.swift). Metrics
are polled from the server's `/metrics` endpoint while it runs.

## System Monitor

The System Monitor reports live hardware state
([`SystemMonitorStore`](../../Sources/Nativ/Features/SystemMonitor/SystemMonitorStore.swift)):

- Per-core CPU load and GPU utilization.
- Unified memory and swap pressure.
- Disk throughput, capacity, and SMART health.
- Thermal and power sensors.

## Menu bar

Menu-bar controls start and stop the server, change the loaded model, show serving statistics,
open the main window without stealing focus, and pin live CPU, GPU, and memory percentages with
mini graphs.
