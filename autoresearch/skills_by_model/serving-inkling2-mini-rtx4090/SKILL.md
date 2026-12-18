---
name: megakernel-online
description: How this run is scored and where it starts: turn the Inkling-2-Mini decode megakernel on one RTX 4090 into an engine that serves a production request trace (requests arriving and leaving, 1,536-token prompts, shared prefixes), measured through `mk`. Read before writing code, before every `mk submit`, and whenever a result surprises you.
---

# From a decode kernel to a serving engine, on one RTX 4090

## Where this starts

`engine/` is the fastest decode engine an earlier 12-hour run built for **thinkingmachines/Inkling-2-Mini** on **one
RTX 4090** (sm_89, 24 GB, 1008 GB/s, 99 KB of shared memory per block): one persistent cooperative kernel, 128 blocks,
the checkpoint's own formats (BF16, NVFP4 experts, MXFP8), greedy loop on the device. Steady decode over HTTP
(64-token prompt, 1,024 new tokens): **6.89 ms per token at batch 1, 16.36 ms per step at batch 8**, 1.26x the
5.49 ms bandwidth bound. `notes/journal-rtx4090-decode.md` is that run's journal: read it before changing the kernel.

Its serving side is the weakest part, and that is this run's target:

- **Prefill is one token per step.** The prompt is fed through the decode kernel position by position: a 64-token
  prompt takes 0.48 s to the first token, a 1,536-token prompt about 11 s.
- **Cohorts, not continuous batching.** `poll()` gathers up to 8 pending requests *with the same prompt length*,
  launches one kernel for the whole cohort (prompt + all new tokens) and admits nothing until every row of it has
  finished. Requests of different lengths never share a step; a request that arrives while a cohort decodes waits
  for all of it.
- **K/V is one fixed slot of up to 2,048 positions per batch row** (8 rows). No paging, no prefix reuse.
  `kv_pages()` / `drop_cache()` / `idle()` were added for the evaluator and report slots.
- The weights and buffers take 22.2 GB of the card's 24 GB: there is room for K/V of about 8 x 2,048 positions and
  little else. Only one engine process fits on the card (see the team rules on the GPU).

## The workload (what `mk submit` replays)

The Mooncake tool & agent trace (Kimi, FAST'25), as `eval/online_eval.py` replays it, with the inputs cut to
**1,536 tokens** and the outputs to **512** (`Engine(model_dir, max_batch=8, max_context=2048)`), 120 s of arrivals:

| rate | requests | input mean | output mean / median | prompt tokens per s | new tokens per s |
|---|---|---|---|---|---|
| 1 req/s (headline) | 103 | 1,504 (96 cut to 1,536) | 205 / 98 | 1,291 | 176 |
| 0.5 req/s | 53 | 1,515 (51 cut) | 192 / 36 | 669 | 85 |

Prompts are synthesized so that requests sharing leading 512-token block hashes share exactly those tokens: about
**62% of the first three blocks repeat an earlier request's prefix**. Prefix reuse is worth up to two thirds of the
prefill work.

Service levels: first token within **5 s** and mean time between a request's tokens at most **0.1 s**. The headline
is `slo_share_r1`: the share of the replay's requests (at 1 req/s) within both. Higher is better. The general engines
do not run this checkpoint on sm_89 (vLLM: needs capability 9.0; SGLang: NVFP4 experts need SM100), so the reference
lines on the board are the starting engine's own numbers.

## The online contract (`engine/api.py`)

```python
submit(rid: int, prompt: list[int], max_new_tokens: int) -> None
    # a request arrives; return at once. Greedy; exactly max_new_tokens tokens, no early stop.
poll() -> list[tuple[int, list[int], bool]]
    # tokens produced since the last poll: (rid, tokens, finished). May do work, must return within a few steps.
idle() -> bool                    # nothing queued, nothing running
kv_pages() -> tuple[int, int]     # (free, total) pages of the KV store right now
drop_cache() -> None              # forget retained prefixes; an idle engine then has free == total
stats() -> dict                   # your counters: cache hits, evictions, recomputes, queue lengths ...
```

The offline `reset` / `step` / `generate` stay and are still evaluated. The driver calls `submit` at the arrival
times and `poll` in a tight loop; a token's time is when `poll` first returns it. Admission, batching, prefill, where
K/V lives, what is shared, evicted or recomputed: all yours.

## What `mk submit` checks

1. The **offline** evaluation, short form: float64 check under teacher forcing, batch gate, long-context gate,
   steady-decode timing. The engine must still compute the model, exactly as track A requires.
2. The **replay** through `submit` / `poll` at 1 and 0.5 req/s, then the invariants:
   - `liveness`: every request finishes with exactly the tokens it asked for, within 90 s of the last arrival; the
     engine is idle afterwards. An engine that cannot keep up fails this gate, but its numbers are still recorded;
   - `schedule`: probe requests give the same tokens in the replay as alone on an idle engine with an empty cache.
     Batching, prefix reuse, chunked prefill and eviction must not change a result;
   - `online_vs_step`: the offline reference prompts through `submit` / `poll`, alone and together, give the same
     tokens as step-by-step greedy;
   - `kv_conservation`: idle and after `drop_cache`, free pages == total pages.
   The token gates tolerate rare near-tie divergences (75% of sequences identical, mean matching prefix 0.9). Aim
   for all identical: keep every row's arithmetic independent of what else is in the batch, of where a prompt is
   cut into chunks and of whether its prefix came from a cache.
3. **Headline** `slo_share_r1`, with TTFT, time between tokens (p50 / p99) and the longest stall at both rates.

`mk submit --quick` replays 40 s instead of 120 s (logged, never ranked): use it to see whether a change helps.

## Where to look

- `engines/qwen3-8b_h100/online-a/` in this repository: an engine that does all of this on an H100 for
  Qwen3-8B (README: passes that mix decode rows and prefill chunks, device-side scheduler, paged K/V, prefix cache,
  0.95 of the trace within the service levels where vLLM and SGLang reach 0.64 / 0.67). Its run's records are in
  `runs/`. What worked there is a hypothesis here: this card has 99 KB of shared memory, no TMA multicast of the
  Hopper kind, no wgmma, and 128 SMs.
- The contract above is all the evaluator relies on. The evaluator itself is not yours: do not read, edit or work
  around it or its reference data.
