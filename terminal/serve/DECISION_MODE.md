# Decision Mode for strata-poly

This optional text endpoint scores a named set of choices at the first generation position. It uses the active model, weights, tokenizer and output head. It needs neither a second model nor a fine-tune. It follows the single-question choice pattern in [Simple Jev](https://github.com/featherless-ai/simple-jev/blob/26bedad52b713c5f53a376910ee6960e9bbb86c1/hf-server/API_REFERENCE.md). The supported API subset is described below.

## Enable

Build the patched `strata-poly` and run the matching Python server with `STRATA_DECISION_MODE=1` in its environment. The engine inherits this variable. Restart both components when changing it. Use normal server authentication. Without opt-in the extra routes are unavailable, and the engine omits the capability from INFO. The regular chat endpoint remains available in either mode.

With a local server on port 18426 and a key in `STRATA_API_KEY`, send a nonstreaming request. The alias `/v1/systemone` accepts the same body.

```bash
curl -fsS http://127.0.0.1:18426/v1/classifier \
  -H "Authorization: Bearer $STRATA_API_KEY" -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-ud-q4_k_xl",
    "state": {"原任务": "把会议约在周二", "新增转写": "周三吧"},
    "questions": {
      "revision": {
        "type": "choice",
        "instructions": "判断是否需要撤销或替换原任务。",
        "criteria": {"revise": "撤销或替换目标", "keep": "保持或追加条件"}
      }
    },
    "options": {"raw_logits": true}
  }'
```

## Contract and limits

* Send one named `choice` with instructions, a state value and 2 to 16 unique option names. Each description is a string or null. The model field is optional on a single-model service. Use `raw_logits` (default false) for raw scores. Optional `kv_cache` controls incremental reuse as described below. This version does not support images, tools, ranking, multiple questions or streaming.
* A stable client order matters. The server serializes state and maps options to A through P in insertion order. It verifies each label encodes to one distinct reversible token. Arbitrary option names may span many tokens. They are in the prompt, while only the letter tokens are scored.
* The normal input template, authentication, admission, queue and cancellation flow are used. A generation budget of one reserves the first position. The `decision_ids` request key selects a raw score row from prefill, or the matching slot's saved first row after co-prefill. The engine sends a single `DS` row before DONE, without sampling, a generated token or a decode loop. Each request owns its reader state. The server rejects repeated, missing, reordered and nonfinite scores.
* Read `answers.<name>.choice`, `probabilities`, `confidence`, `margin`, `calibrated` (false), and optionally `logits`. For each candidate i the weight is exp(logit_i − max(logits)). Divide each weight by the sum across the requested labels only. The maximum probability is confidence, the gap to the runner-up is margin, and ties use input order. These quantities describe relative preferences inside a closed set. They cannot certify correctness or authorize an irreversible operation. Supply a wait or unknown option when abstention is needed.
* Successful replies include model, timings and usage with zero completion tokens. A malformed request or unsupported tokenizer returns 400. A missing capability or incomplete score row returns 503. Standard endpoint errors still apply. The classification path keeps full model prefill and the existing vocabulary projection. Incremental snapshot reuse is opt-in.

## Verification

From the repository root with the normal server dependencies installed, run the following checks. The benchmark additionally needs Python requests. It uses a single local HTTP client with no proxy. The output directory must be new.

```bash
export PYTHONPATH="$PWD/terminal"
python3 -m unittest serve.test_decision serve.test_logprobs serve.test_logprobs_parallel
python3 terminal/tools/benchmark_decision.py --key-file "$KEY_FILE" --out run-1
python3 terminal/tools/benchmark_decision.py --key-file "$KEY_FILE" --out disputes --recheck run-1/trials.jsonl --seed 122319
python3 terminal/tools/benchmark_decision.py --key-file "$KEY_FILE" --out warm --warm --seed 122320
```

The benchmark compares short JSON, one unconstrained output token and candidate scoring. It includes fixed Chinese text fixtures for intent, partial-ASR boundaries and corrections. Inputs are spaced across passes to avoid immediate prompt reuse. `--warm` primes each exact prompt and measures its repeat. Record cache counters and model placement with results. Only the CUDA Qwen4 configuration has been tested on real hardware.

## Incremental ASR and branch snapshots

Use the patched `strata-poly` with Decision Mode enabled and a nonzero shared prefix budget. For the measured setting, use `--shared-prefix-mib 1024` on the Python server and keep the engine's default six prompt checkpoints (at least three are required). Scoring without `options.kv_cache` uses the existing protocol. The new path requires the engine's `decision_kv=1` capability and a tokenizer supporting reversible token bytes. Even a client without streaming HTTP can submit successive hypotheses.

The [Skyfall router](https://github.com/PycKamil/skyfall/blob/ea09f81b73512f87590cb39f87a40f6452a8a2e8/swift/Sources/SkyfallCore/Model.swift#L774-L811) prepares a stable base, clones it and evaluates a changing suffix. Here a branch is selected by exact prompt token IDs using PolyStrata's existing conversation cache. Snapshots include the hybrid model's recurrent state and KV rows. A copy of the whole session per web client is unnecessary.

1. Place stable inputs such as the current action before the changing transcript in the state object. Keep criterion order, stable fields and the system instruction constant for related calls. Optionally prefill before speech starts. Send the usual classifier request with the chosen field empty and `options.kv_cache` set to `{"field":"新增转写","prepare":true}`. The response contains `prepared`, `base_tokens`, timings and usage, with no decision. There is one extra input token so the engine can checkpoint the base just before its final read. The extra token is outside the saved prefix.
2. For each update send the complete current hypothesis in that field with `options.kv_cache` set to `{"field":"新增转写"}`. A partial may extend, shorten or replace the prior text. Keep the ordinary `questions` unchanged. The endpoint returns the ordinary decision plus `kv_cache.base_tokens`, `transcript_end` and `reused_tokens`. These are token counts. Only `reused_tokens` measures the cache hit. Reuse may be smaller than the requested marks.
3. A new utterance can branch from the same stable base. No ID or append-only client state is trusted. Stable prompt mismatches, token merges or evictions shorten reuse or cause a cold prefill. The cache does not store answers or decide which partial supersedes an older in-flight request. Use increasing sequence numbers in the client and ignore stale responses when turning decisions into actions.

Example with a single active task and a rewritten partial, using Python requests and a server on loopback port 18427.

```python
import os, requests

payload = {
    "model": "qwen4-35b-a3b-ud-q4_k_xl",
    "state": {"原任务": "把会议定在周二", "新增转写": ""},
    "questions": {"revision": {"type": "choice",
        "instructions": "判断是否要替换或撤销原动作。",
        "criteria": {"revise": "替换、撤销或暂停", "keep": "继续或兼容的追加"}}},
    "options": {"kv_cache": {"field": "新增转写", "prepare": True}},
}
with requests.Session() as client:
    client.headers["Authorization"] = "Bearer " + os.environ["STRATA_API_KEY"]
    for text in ("", "呃", "呃不对", "呃不对改到周思", "呃不对改到周四"):
        payload["state"]["新增转写"] = text
        payload["options"]["kv_cache"]["prepare"] = not text
        reply = client.post("http://127.0.0.1:18427/v1/classifier", json=payload, timeout=30)
        reply.raise_for_status()
        print(reply.json())
```

The short-decision path allows checkpoints at 16 tokens or later. Ordinary shared prefixes retain the original minimum. Only complete tokens are eligible, including in escaped JSON and split UTF-8. The static and latest transcript marks use the engine's existing least-recently-used shared prefix pool. Snapshot creation is best effort during scoring. An explicit preparation fails with HTTP 503 if no snapshot can be made. The decision snapshot path does not write shared prefix files. Usual engine conversation retention settings still apply. Cache entries are shared by prompt equality within a server, so choose separate instances for tenants requiring isolated cache state.

The grouping of model operations can change when restoring a checkpoint or splitting a prefill. Quantized logits and sometimes top choices can differ even at zero temperature. Measure task-specific behavior alongside speed. Current hardware validation covers CUDA and Qwen4.

## Streaming evaluation

Run `python3 -m unittest serve.test_decision_kv serve.test_decision serve.test_logprobs serve.test_logprobs_parallel` with `PYTHONPATH=terminal`. The replay client reads `STRATA_API_KEY`. Point A at the previous Decision Mode server and B at the updated server with the same model. Run from the repository root and use a fresh output folder for each pass.

```bash
python3 terminal/tools/benchmark_decision_stream.py A before --seed 4141
python3 terminal/tools/benchmark_decision_stream.py B after --seed 4141
python3 terminal/tools/benchmark_decision_stream.py B lazy --no-prepare --seed 4141
```

The client uses one fixed arrival schedule per utterance and processes all partials in order. It logs request time, waiting time, latency from scheduled arrival, usage, score rows and a hash of the templated messages' input. Preparation is timed separately. The benchmark uses synthetic Mandarin ASR hypotheses. It does not run audio transcription or operate any desktop.
