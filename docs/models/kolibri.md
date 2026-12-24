# Kolibri 1

Back to [README.md](../../README.md)

**Kolibri 1** by Aleph Alpha, a model of 19,200 experts that writes German as well as English: a file of 29 to 48 GB,
most of which stays in RAM beside a small card. Four layers in five look back only 513 tokens.

## How fast is it?

Measured the same way as [Flint 40B-A2.5B](flint.md), with a prompt of 31,676 tokens.

<table>
<tr><th>NVIDIA: RTX 4070 Laptop (8 GB), Core i7-14700HX, 32 GB RAM</th><th>NVIDIA: RTX 5090 (32 GB), Xeon Platinum 8470Q (25 vCPU), 120 GB RAM</th></tr>
<tr><td>

| Size | Writes answers | Reads your prompt |
| --- | ---: | ---: |
| **Q4_K_M** | Not measured | Not measured |
| **Q2_K** | 52-56 tokens/s | 735-746 tokens/s |
| **Q3_K_M** | Not measured | Not measured |

</td><td>

| Size | Writes answers | Reads your prompt |
| --- | ---: | ---: |
| **Q2_K** | 189-192 tokens/s | 4,980-5,070 tokens/s |

</td></tr>
</table>

The workstation's card holds all 19,200 experts of Q2_K (25.6 GiB). It started answering the 31,676-token prompt after
6.3 to 6.4 seconds and wrote after it at 129-131 tokens/s. On the laptop the prompt was 31,640 tokens; Q2_K wrote after it at 25-34 tokens/s. Q4_K_M and
Q3_K_M were not run on either PC.

The pull request that added the model measured it on other PCs. On an RTX 3060 (12 GB) with 24 GB of RAM under
Windows, Q2_K wrote a short chat at 21 tokens/s and read a 32K prompt at 698. On one Tesla V100 (32 GB) Q4_K_M wrote
at 91 tokens/s and read a 32K prompt at 1,017; on two it read at 2,179.

Against llama.cpp with the conversion's `kolibri1` patch, following its greedy answer to an English and a German
prompt, Q2_K picks the same most likely token at 120 and 126 of 128 steps. Where the two differ, llama.cpp's token is
this engine's second or third choice at all but one step, a near tie.

## What you need

| | |
| --- | --- |
| **Graphics card** | One **NVIDIA** GeForce RTX 20 series card or newer with **8 GB of VRAM or more**. About 4 GB are taken before any expert. It has run on a 12 GB card, a 32 GB Tesla V100 and a 32 GB RTX 5090. |
| **RAM** | About **52, 33 or 42 GB** beside an 8 GB card for Q4_K_M, Q2_K and Q3_K_M, the installer's estimate. Beside a 32 GB card Q2_K needs about 10 GB and Q4_K_M about 26 GB. |
| **Disk** | 29 to 48 GB for the model file. |
| **System** | Linux or Windows 10 / 11, and a current NVIDIA driver. |

The installer sets up everything else, as for [Qwen3.6-35B-A3B](qwen36.md). It has not been tried on an AMD card. It
reads text only, and it has no draft model, so it writes one token at a time. Its license is Apache 2.0.

## Which model should I pick?

Three sizes, from [Hob-forge](https://huggingface.co/Hob-forge/Kolibri-1-GGUF)'s conversion. Beside an 8 GB card the
installer takes Q4_K_M from about 48 GB of RAM and Q2_K below that; beside a larger card both need less. Q3_K_M is
chosen by name: `--model Q3_K_M`.

| Size | What it is | Download | RAM beside an 8 GB card |
| --- | --- | ---: | ---: |
| **Q4_K_M** | 4-bit, with 6-bit down projections in half the layers | 48 GB | about 52 GB |
| **Q2_K** | 2-bit: the least RAM | 29 GB | about 33 GB |
| **Q3_K_M** | 3-bit | 38 GB | about 42 GB |

## Bienenelfe 1.1 (Kolibri 1.1)

The next model of the family, first published as Kolibri 1.1 (llama.cpp pull request 32891 names the architecture
`bienenelfe1`; the files seen so far still say `kolibri1`). The engine takes either name and knows the model by its
`attention.indexer.*` keys. **It runs on the SYCL backend only so far** (Intel Arc), on one card, with an FP16
cache; every other backend refuses the file with that reason, and so does `--kv q8_0` and a layer split that would
part a layer from the layer whose keys it reads. The installer does not offer it yet: point a run config at the
file, with Kolibri 1's tokenizer pack (vocabulary and chat template are the same).

What is new in the file, and what the engine does with it:

- The first two layers have one dense feed-forward block (3,584 wide) and no experts: 18,432 experts in 48 layers.
- Every fifth layer (4, 9, ... 49) reads the whole conversation, but each token attends only its first 8 keys, its
  last 128 and the 2,048 keys an indexer picks for it: the mean over the first key head's 12 query heads of
  `relu(q . k) / sqrt(128)`, queries and keys rounded to NVFP4. Up to 2,184 tokens that is everything.
- Layers 4, 14, 19 and 29 are indexer layers. Past 16,384 keys they first pick the 1,024 best blocks of 16 keys by
  the blocks' mean key; the sparse layers after them pick their own 2,048 keys within that pool.
- The keys and values of these layers are stored rounded to NVFP4 (they are exact as FP16), and six of the ten
  layers have none of their own: 9, 14 and 49 read layer 4's, 34, 39 and 44 layer 29's.
- `expert_gating_func` is 2 in these files and 5 in Kolibri 1's: the same routing, picked by logits plus bias and
  weighted by the sigmoid of the bare logits.

Measured on one Arc Pro B70 (32 GB, all experts of Q2_K in VRAM, 23.2 GiB) with a Ryzen 9 9950X3D:

| Prompt | Reads your prompt | Writes after it | Kolibri 1 Q2_K, same card |
| ---: | ---: | ---: | ---: |
| 1,218 tokens | 1,960 tokens/s | 95 tokens/s | 1,840 and 123 |
| 6,261 tokens | 1,580 tokens/s | 81 tokens/s | 1,760 and 117 |
| 22,106 tokens | 1,410 tokens/s | 73 tokens/s | 940 and 98 |

It writes slower than Kolibri 1 because this conversion keeps the attention matrices in Q8_0 (about 1.7 GB read
a token, against 0.45 GB), and a sparse layer adds 0.2 to 0.3 ms a token for its selection.

Against llama.cpp at the pull request's commit d7461c9 on the CPU, same file, teacher-forced over the last 200 or
so tokens of a prompt and then greedy: the most likely token is the same at 90% of 200 positions (1,216-token
prompt), 93% of 275 (6,259 tokens, selection active), 88% of 214 (22,104 tokens, block pool active) and 93% of 215
(32,799 tokens), and at all but one of the 215 positions where llama.cpp gives its token more than 0.9; the median
KL divergence is 0.012 to 0.023. Kolibri 1 measured the same way: 93 to 96% and 0.003 to 0.005. Both engines
multiply with 8-bit activations in different block layouts, and in this model a small difference can move a
value across an NVFP4 step or a key across the selection's cut, so the same noise shows more. A number hidden early
in each prompt is answered identically by both at every length.

## How does it work?

The diagram and how it works: [HOW_IT_WORKS_MODELS.md](../HOW_IT_WORKS_MODELS.md#kolibri-1).
