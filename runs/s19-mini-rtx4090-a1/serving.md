# Serving the s0018 engine on one RTX 4090

The run optimized steady decode (`http_step_us_b1`). These are measurements of the same engine (`s0018`, registered as
`engines/inkling-2-mini_rtx4090/offline-a`) in serving workloads, made after the run with
[`scripts/serving_suite.sh`](../../scripts/serving_suite.sh) and the evaluator's client (`eval/client.py`), through the
evaluator's server (`eval/serve_engine.py`: an engine process that owns the GPU, an HTTP front end, a Unix socket between
them) with the Python front end and with the Rust one ([`mkfront`](../../mkfront)). Server on cores 0-5, client on 6-11,
2026-12-18. Every number is end to end on the client's clock.

## Where the engine stands

| workload | Python front end | Rust front end |
|---|---|---|
| steady, 64-token prompt, 1,024 tokens, 1 stream (the run's headline) | 6,904 us per token | 6,909 us per token |
| the same, 8 streams | 16,362 us per step | 16,363 us per step |
| time to first token, 1 stream, prompt 64 / 512 / 1,536 | 0.48 / 3.53 / 10.73 s | 0.48 / 3.53 / 10.73 s |
| time to first token, 8 streams, prompt 64 / 512 / 1,536 | 0.77 / 6.18 / 19.65 s | 0.77 / 6.18 / 19.67 s |
| 1 / 2 / 4 / 8 streams, prompt 64, 512 tokens: us per step | 6,805 / 9,033 / 11,535 / 15,597 | 6,807 / 9,040 / 11,539 / 15,601 |
| 16 streams: time to first token | 5.12 s (8 of them wait for the first 8 to finish) | 5.12 s |
| a 1,536-token prompt every 10 s while 7 streams decode | its first token 1.41x as late as alone (15 s); the 7 streams keep 30% of their speed while it is prefilled, longest gap 11.6 s | the same: 1.41x, 30%, 11.6 s |
| 8 clients, 64-token prompts, 64 tokens each, one after another | 4.67 requests/s, 301 tokens/s, first token 0.78 s | the same: 4.67 requests/s, 301 tokens/s, 0.78 s |
| Mooncake tool & agent trace, inputs cut to 1,536, outputs to 512, 0.25 / 0.5 / 1 req/s nominal | 0 / 0 / 0 requests within the service levels (TTFT <= 5 s, mean gap <= 0.1 s); TTFT p50 44 / 50 / 113 s; at 1 req/s 8 of 103 unfinished 240 s after the last arrival | not measured (the front end cannot change it) |

What limits serving is the engine, not the server around it:

- **The prompt is fed one token per step** through the decode kernel: about 7 ms per prompt token with one stream,
  13 ms with eight.
- **Cohorts**: requests of the same prompt length that arrive together decode together; nothing joins a cohort that
  has started, and requests of different lengths never share a step.
- **K/V is a fixed slot per row** (8 rows of up to 2,048 positions), with no prefix reuse.

## The front end

The Rust front end gives the same numbers as the Python one within 0.1% in every workload above: at 145 tokens per
second (one stream) or 490 (eight) the front end is idle almost all of the time. On a stand-in engine that never waits
(`mkfront/fake_engine.py`, CPU only), the Rust front end streams 1.6 to 1.9 times as many tokens per second as the Python
one (about 145,000 against 80,000 to 96,000), with byte-identical text, token ids and usage chunks.

The gap between the engine's own loop (`generate`: 6,761 us per token at batch 1) and the HTTP headline (6,894 us) is
about 2%, and the Rust front end does not close it: it lies in what both front ends share, the engine process (its
Python poll loop and the JSON it writes to the socket) and the online path's token hand-off to host memory, not in the
HTTP server, the stream or detokenization. Which of these it is was not measured.

## mkserve

`mkserve serve thinkingmachines/Inkling-2-Mini` finds this engine on an RTX 4090 (registry key `rtx4090`) and
serves it in step mode (sampling works; the prompt is fed one token per step). `scripts/mkserve_check.py` passes
all 12 checks on the card (2026-12-18): a completion in 0.11 s, a chat, streaming equal to the unstreamed text, a
stop string, four chats of mixed lengths at once, seeded sampling, 6.94 ms per token at batch 1 (144 tokens/s),
a 1,630-token prompt (first token after 11.5 s), and refusals of a request beyond the 2,048-token context and of
invalid inputs.
