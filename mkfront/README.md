# mkfront: the HTTP front end in Rust

    cargo build --release                       # target/release/mkfront (axum, tokio, Hugging Face tokenizers)
    mkfront --model-dir D --sock S --port 8000  # instead of: python eval/serve_engine.py frontend --model-dir D --sock S --port 8000

A drop-in for the Python front end of `eval/serve_engine.py` (`frontend`): the same routes (`GET /v1/models`,
`POST /v1/completions` streaming, `GET /mk/bursts`), the same Unix-socket protocol to the engine process
(`serve_engine.py engine`) and the same stream: one SSE chunk per token, text detokenized incrementally and released
when it is whole. The engine process still owns the GPU and the batching; this process parses requests, tokenizes text
prompts, detokenizes and writes the stream. `MK_FRONTEND=target/release/mkfront` makes the evaluator's HTTP stage
(`eval/http_stage.py`) serve through it.

## What it changes, measured

Checked on a CPU machine against the Python front end with `fake_engine.py` (a stand-in engine that speaks the same
protocol): the streamed text is byte for byte the same, and so are the token ids (`mk_return_ids`) and the usage
chunk. The Rust front end streams about 1.6 to 1.9 times as many tokens per second when the engine is never the
bottleneck (about 145,000 against 80,000 to 96,000 tokens per second); at 7 ms per step both deliver exactly the
engine's rate.

On the engine it serves (Inkling-2-Mini on one RTX 4090, `engines/inkling-2-mini_rtx4090/offline-a`), the front end is
not where the time goes: the steady decode over HTTP is 6.89 ms per token at batch 1, of which the engine's own loop
takes 6.76 ms; the GPU is busy 100% of the time. The numbers of both front ends on that card are in
`runs/s19-mini-rtx4090-a1/serving.md`.
