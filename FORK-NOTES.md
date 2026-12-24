# Fork notes: performance experiments on four RTX A4500

This is a personal fork of [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata). The fork's `main`
is the upstream `main`, unchanged apart from this file and the banner at the top of `README.md`. The work is on
one branch, `nano-handoff` (commits listed below). **Nothing here has been offered to upstream, and nothing here is endorsed by the
PolyStrata maintainers.**

## How this was made, and what that means

- The code on the branch below was **written by an AI coding agent (Claude, Anthropic)**, steered by one person who
  set the goals and read the measurements. It is **not human-reviewed** line by line.
- "Tested" here means only: it builds, it runs, the model's text at temperature 0 came out the same where stated,
  and the engine's own `--check-batch 4` self-test passed. **No output quality was judged** (no accuracy tests, no
  long-document correctness test, no comparison against a reference implementation).
- Review label: *AI-generated, machine-tested for runnability and the self-tests named below only.*
- The branch includes commits by other people, taken from the upstream pull requests #872 (Mistral 5 Nano /
  `nemochonk` architecture) and #890 (multi-GPU layer split). They are not part of this work and keep the authorship
  recorded in git (`git log --format='%an' main..nano-test`).

## Test machine (the only one)

4x NVIDIA RTX A4500 (20 GB each, sm_86), two PCIe pairs, 36 cores with AVX-512, Linux, CUDA 13.3. Nothing was run on
Windows, macOS, AMD/HIP or Metal, and those builds were **not** compiled. Numbers from another machine will differ.

## The branch `nano-handoff`

`nano-handoff` sits on upstream `main` at `5f617bd2f` plus PR #872 and #890, followed by the commits below in this
order. It has **not** been rebased onto the current upstream `main`.

| Commits | What it changes | Measured effect (this machine) |
|---|---|---|
| `91b0ef0f5`, `79505c341` | Nano (`nemochonk`) can batch several requests in one decode step (`--batch N`) | 4 parallel short requests, total tok/s: 67.4 (old engine, n=20) to 113.4 (n=12) |
| `20ed06a65`, `c63639538`, `b71c46bea` | Opt-in pipeline for reading long prompts, one thread per card (`STRATA_POLY_PREFILL_PIPE=1`) | Nano prompt reading, 10K tokens, engine alone: 1,214-1,267 to 2,841-2,867 tok/s with the pipeline (range of repeated runs; the exact number of runs was not recorded) |
| `c31754571`, `f4a423be0`, `538e31e0e` | Faster Nano kernels (GDP recurrence, attention, indexer chunk) | 10K prompt: 1,654-1,667 tok/s without pipeline, 3,587-3,680 with (range of repeated runs; the exact number of runs was not recorded) |
| `eb1be29b9` | Q8 GEMM tile from 1 wave instead of 4 (`STRATA_Q8_WAVES`) | +0.55 % prompt reading (1,658 to 1,674 / 3,662 to 3,682), ranges do not overlap |
| `57dfd4f61`, `cec248ed3` | Router writes straight to pinned host memory; CUDA graphs for the recurrent (GDP) layers' decode front; about 20 lines in the base engine (`Engine::replay_part`) | Nano decode 71.48 to 74.09 tok/s median (+3.65 %), n=8 each, ranges 70.96-71.83 and 74.02-74.28. Off switches: `STRATA_NEMO_ROUTER_COPY=1`, `STRATA_NEMO_GRAPHS=0` |
| `2e82508c0` | Card-to-card hand-over of the decoded token by peer copy and event instead of through host memory (`STRATA_NEMO_HANDOFF=0/1/2`) | About +0.3 %, n=8: 74.21 to 74.44 tok/s, **ranges overlap slightly** (74.23 vs 74.29). Within the drift between measurement series (about 0.2 %). Marginal; kept as a candidate only |

## Things that are not as good as they sound

- **Decode text is not reproducible in the default mode.** The speculative guesses depend on timing, so the same prompt
  gives different texts from run to run, also on unmodified upstream code (baseline: 3 different texts in 23 runs).
  With `--window 1` (no guesses) the text was byte-identical to the baseline (nano-graphs: 5 of 5 runs, nano-handoff: 12
  of 12). In the default mode that was **not** established.
- **The prompt pipeline is opt-in** because in a follow-up check one of 7 pipeline runs gave a different text. A noise
  test showed different texts without the pipeline too (4 different texts for the same 10K prompt in 9 runs), so the
  pipeline is probably not the cause, but that is not proven.
- **`--check-batch 4` passes only with synthetic 41-token prompts.** Batched decode with real, long, differently
  staggered prompts in a server has not been checked beyond a few runs.
- **Several speed-ups were measured with n=1 run per setting** (nsys profiles, the server numbers for prompt reading).
  Treat those as hints.
- **Kolibri 1 repeats itself on the new engine.** On upstream `main` since commit `054e9d2b7` ("wire captured M<=15 RO
  verify and 3-tier lossless cascade") Kolibri 1 can fall into repetition loops (bisected; the parent `089e261d4` is
  good). Workaround: `STRATA_POLY_OMNI_TREE=0`, which costs about 6-7 % on short prompts. The cause is **not proven**
  (suspect: window attention with wide verification). It has **not** been reported upstream.
- **Kolibri 1.1 does not load** (`expert_gating_func` is 2, the engine requires 5). Nothing was done about it.
- **Per-kernel limits are unknown for the heavy prompt-reading kernels** (`i8m_kernel`, `gemm_cpasync`): `ncu` was not
  allowed on the test machine, so only `nsys` timings exist.
- Context length: up to 204,800 tokens was run for Nano (one 148K-token prompt, n=2). Longer contexts are being
  tested and are **not** covered here.

## Not checked at all

Windows/macOS/HIP/Metal builds, BasinKV, the CPU-expert path for Nano, parallel decode in the server with simultaneous
users, VRAM overhead of the peer mapping, output quality of any model.

## A correction worth knowing about

An earlier claim during this work, that Nano decode had a 1.5 ms host gap worth up to +11 %, was **wrong**. The gap was
the LM-head kernel, hidden because default `nsys` does not show kernels inside CUDA graphs. Always profile with
`--cuda-graph-trace=node`.
