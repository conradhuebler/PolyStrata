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

* Send one named `choice` with instructions, a state value and 2 to 16 unique option names. Each description is a string or null. The model field is optional on a single-model service. The only option is `raw_logits`, default false. This version does not support images, tools, ranking, multiple questions or streaming.
* A stable client order matters. The server serializes state and maps options to A through P in insertion order. It verifies each label encodes to one distinct reversible token. Arbitrary option names may span many tokens. They are in the prompt, while only the letter tokens are scored.
* The normal input template, authentication, admission, queue and cancellation flow are used. A generation budget of one reserves the first position. The `decision_ids` request key selects a raw score row from prefill, or the matching slot's saved first row after co-prefill. The engine sends a single `DS` row before DONE, without sampling, a generated token or a decode loop. Each request owns its reader state. The server rejects repeated, missing, reordered and nonfinite scores.
* Read `answers.<name>.choice`, `probabilities`, `confidence`, `margin`, `calibrated` (false), and optionally `logits`. For each candidate i the weight is exp(logit_i − max(logits)). Divide each weight by the sum across the requested labels only. The maximum probability is confidence, the gap to the runner-up is margin, and ties use input order. These quantities describe relative preferences inside a closed set. They cannot certify correctness or authorize an irreversible operation. Supply a wait or unknown option when abstention is needed.
* Successful replies include model, timings and usage with zero completion tokens. A malformed request or unsupported tokenizer returns 400. A missing capability or incomplete score row returns 503. Standard endpoint errors still apply. The classification path keeps full model prefill and the existing vocabulary projection. It does not optimize KV reuse or provide a session clone.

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
