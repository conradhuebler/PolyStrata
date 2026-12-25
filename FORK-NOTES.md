# Fork notes: performance experiments on four RTX A4500

This is a personal fork of [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata). The fork's `main`
is the upstream `main`, unchanged apart from this file and the banner at the top of `README.md`. The work is on
one branch, `long-context` (commits listed below). An earlier branch `nano-handoff` (up to commit `2e82508c0`) was
deleted from the fork; its commits are part of `long-context`. **Nothing here has been offered to upstream, and nothing here is endorsed by the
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

## The branch `long-context`

`long-context` sits on upstream `main` at `5f617bd2f` plus PR #872 and #890, followed by the commits below in this
order. It has **not** been rebased onto the current upstream `main`.

| Commits | What it changes | Measured effect (this machine) |
|---|---|---|
| `91b0ef0f5`, `79505c341` | Nano (`nemochonk`) can batch several requests in one decode step (`--batch N`) | 4 parallel short requests, total tok/s: 67.4 (old engine, n=20) to 113.4 (n=12) |
| `20ed06a65`, `c63639538`, `b71c46bea` | Opt-in pipeline for reading long prompts, one thread per card (`STRATA_POLY_PREFILL_PIPE=1`) | Nano prompt reading, 10K tokens, engine alone: 1,214-1,267 to 2,841-2,867 tok/s with the pipeline (range of repeated runs; the exact number of runs was not recorded) |
| `c31754571`, `f4a423be0`, `538e31e0e` | Faster Nano kernels (GDP recurrence, attention, indexer chunk) | 10K prompt: 1,654-1,667 tok/s without pipeline, 3,587-3,680 with (range of repeated runs; the exact number of runs was not recorded) |
| `eb1be29b9` | Q8 GEMM tile from 1 wave instead of 4 (`STRATA_Q8_WAVES`) | +0.55 % prompt reading (1,658 to 1,674 / 3,662 to 3,682), ranges do not overlap |
| `57dfd4f61`, `cec248ed3` | Router writes straight to pinned host memory; CUDA graphs for the recurrent (GDP) layers' decode front; about 20 lines in the base engine (`Engine::replay_part`) | Nano decode 71.48 to 74.09 tok/s median (+3.65 %), n=8 each, ranges 70.96-71.83 and 74.02-74.28. Off switches: `STRATA_NEMO_ROUTER_COPY=1`, `STRATA_NEMO_GRAPHS=0` |
| `2e82508c0` | Card-to-card hand-over of the decoded token by peer copy and event instead of through host memory (`STRATA_NEMO_HANDOFF=0/1/2`) | About +0.3 %, n=8: 74.21 to 74.44 tok/s, **ranges overlap slightly** (74.23 vs 74.29). Within the drift between measurement series (about 0.2 %). Marginal; kept as a candidate only |
| `88ed9628f` | Kolibri 1: the softmax kernel reads 8 values per thread before using them (same order of sums) | 233k-token context, one card: decode median of 6 repeats 18.03 to 20.30 tok/s (ranges 16.72-18.21 and 18.98-20.50), one server per binary, not independent runs. Top-128 logits for 100 prompt positions and 64 greedy steps byte-identical to the old kernel (4000 real tokens, one prompt). Short context (200 tokens): 12.03 vs 12.25 ms/token, no difference shown; 3k-token requests possibly slower (n=3) |
| `a873f60ab` | Kolibri 1: score buffer 40 Mi instead of 16 Mi floats, so that at `--max-context 262144` the value kernel's weight path is used | 233k tokens, one card: decode median 15.16 to 20.30 tok/s (+34 %), prefill 611 to 500 s, one server per variant. **Not bit-identical**: top-1 equal in 96 of 100 prompt positions, median log-probability difference 0.45 (the same size as between 8192 and 262144 context on the same build, so the numbers already depend on `--max-context`). Needle found in every run (16 Mi: 3 depths; 40 Mi: 3 depths, 4 runs at 50 %). No free-text quality judged |
| `ba787c3c5` | Nano: the indexer's selection kernel (`idx_select_kernel`) reads 16 values per thread and orders the chosen pools with a bitonic sort | 4 cards, 176,654-token prompt, CLI, 6 runs each, alternating: decode 65.07-65.65 to 72.63-73.26 tok/s (median +11.6 %), prompt reading +3.5 %, ranges do not overlap, all 12 token sequences identical. Standalone test: the selected rows are byte-identical in 28 cases (random, tied, all-equal scores). With a 94k prompt (5 runs): prompt reading +5 %, decode ranges overlap, and the old binary's token sequences differ between runs too |

## Things that are not as good as they sound

- **Decode text is not reproducible in the default mode.** The speculative guesses depend on timing, so the same prompt
  gives different texts from run to run, also on unmodified upstream code (baseline: 3 different texts in 23 runs).
  With `--window 1` (no guesses) the text was byte-identical to the baseline (nano-graphs: 5 of 5 runs, the state up to `2e82508c0`: 12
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
- **Long context** (mostly one run per depth, so n=1): Nano with `--max-context 1048576` on 4 cards, Kolibri 1 with
  262144 on one card (`STRATA_POLY_OMNI_TREE=0`), Ornith Quality with 262144 on 4 cards all loaded and answered a
  needle-in-a-haystack question correctly (29 of 29 runs, 3 depths each, plus the later runs named in the table above;
  a single needle in filler text without look-alike distractors). That is not a quality result. Prompt reading is slow
  (see the next section). Generation slows with the context; the three commits after `2e82508c0` reduce that slowdown
  for Kolibri 1 and Nano. The "short" baselines come from a different measurement setup than the long runs, so only
  differences between long-context points are reliable. One Nano run at 944k tokens answered with 713 tokens and a
  repetition share of 0.14 (n=1, cause unknown).
- **Server versus command line (Nano):** at about 180k tokens the server decodes 63.5-64.3 tok/s (one run per depth)
  where the command line gives 72.6-73.3 (6 runs). The cause is not known. `--window 1` in the server did not close it
  (59.0-59.7 tok/s on the first answer, 3 runs).
- **Kolibri 1 first answer versus follow-up** speeds differ in the server (for example 15.6 and 16.5 tok/s at 10 %,
  19.9 and 19.3 at 90 % depth); the repeated follow-ups of one server rise within a series and reprefill part of the
  prompt (time to first token about 93 s), so they are only comparable among themselves.

## Models and hardware: what was run

Machine: 4x RTX A4500 (20 GB, 56 SMs, 640 GB/s each), 36 cores with AVX-512, 125 GB RAM, Linux, CUDA 13.3. Context
sizes are the model's own native maximum; "n" counts the runs behind a number.

| Model | Cards | Context reached | Memory | Prompt reading (this machine) | Decode at long context | Notes |
|---|---|---|---|---|---|---|
| Mistral 5 Nano 95B-A7B, MXFP4_MOE (53.4 GB) | 4, layer split | 1,048,576 tokens | fullest card 17,959 MiB at 1,048,576 | 184k tokens about 177-181 s; 944k tokens about 47 min (earlier build, n=1); 176k tokens 1,075 tok/s on the command line | 184k: 63.5-64.3 tok/s in the server (n=3), 72.6-73.3 on the command line (n=6); 944k: 28-31 tok/s (earlier build, n=3, before the selection-kernel commit) | the indexer only runs above 2048 tokens; 4 parallel short requests reach 113.4 tok/s in total (n=12) |
| Kolibri 1 Q4_K_M | 1 | 262,144 tokens | peak 19,843 MiB (16 Mi buffer) or 19,731 MiB (40 Mi) of about 20,470 MiB, 20-s samples from different runs | 233k tokens about 500-510 s (40 Mi) or 595-603 s (16 Mi) | 233k: 15.6-19.9 tok/s first answers with the three commits (n=2 depths, 1 server each); about 14.1 tok/s before (n=3) | needs `STRATA_POLY_OMNI_TREE=0` (loops otherwise); Kolibri 1.1 does not load |
| Ornith Quality | 4, 1 replica | 262,144 tokens | not recorded here | about 236k tokens in 106-107 s (n=3) | 84-87 tok/s at that depth (n=3) | not changed by this work, measured with the unmodified upstream build |

The Kolibri and Nano figures with the three newest commits come from the `long-context` branch; the Ornith and the
earlier Nano long-context rows come from builds before those commits. Nothing here was measured on a second machine.

## Not checked at all

Windows/macOS/HIP/Metal builds, BasinKV, the CPU-expert path for Nano, parallel decode in the server with simultaneous
users, VRAM overhead of the peer mapping, output quality of any model, long free-text generation with the three newest
commits, and a bitwise comparison of Kolibri logits with the 40 Mi buffer against the 16 Mi one (they differ, see above).

## Open risks in the commits (found by reading, not reproduced)

- `cec248ed3` (graphs for the recurrent layers): the per-layer address hash is kept per layer, while the recordings are
  parked per sequence. With two or more sequences a parked sequence may then lose its graphs for good (about 72.7 instead
  of 74.1 tok/s). It would cost speed only, not correctness. **A test with alternating requests on one card did not show
  it** (the same 32 fallbacks to single launches in the old and in a patched binary), so it is a suspicion, not a result.
  The commit message says 28 blocks; the model has 32 recurrent layers.
- `2e82508c0` (peer copy between cards): the copy is not strictly ordered against the target card's remaining work. No
  failure was found; the evidence is empirical only (22 of 22 texts equal). The "+0.31 %" was measured with the binary of
  an earlier build state (h2), the commit is h3.
- With `--check-batch 2` on a single card (Nano's experts partly in RAM), sequence 1 diverged from its single run after 15
  of 64 tokens (one run, also on the unpatched commit). On 4 cards the check passed 4 x 64.
- Nano speed-up claims for the single-run profiles ("6.5 % launch gaps", 0.92 % hand-over share) are n=1.

## A correction worth knowing about

An earlier claim during this work, that Nano decode had a 1.5 ms host gap worth up to +11 %, was **wrong**. The gap was
the LM-head kernel, hidden because default `nsys` does not show kernels inside CUDA graphs. Always profile with
`--cuda-graph-trace=node`.
