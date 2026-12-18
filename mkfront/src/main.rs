//! mkfront: the HTTP front end of a megakernel engine, in Rust.
//!
//!     mkfront --model-dir D --sock S [--port 8000] [--model m] [--wait-s 900] [--threads 2]
//!
//! A drop-in for `eval/serve_engine.py frontend`: the same routes, the same Unix-socket protocol to the engine
//! process (`serve_engine.py engine`), the same stream. The engine process owns the GPU; this process parses
//! requests, tokenizes text prompts, detokenizes incrementally and writes one SSE chunk per token.
//!
//! Socket protocol (one JSON document per line):
//!   front end -> engine  {"rid": 7, "ids": [..], "n": 1024}
//!   engine -> front end  [[rid, [tokens], finished], ...]
//!
//! Routes: GET /v1/models, POST /v1/completions (streaming only; prompt text or token ids; max_tokens;
//! stream_options.include_usage; mk_return_ids), GET /mk/bursts (?reset=1).
//! Every request produces exactly max_tokens tokens (greedy); the engine decides batching and prefill.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};
use tokenizers::Tokenizer;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

type Tokens = (Vec<i64>, bool);

#[derive(Default)]
struct Bursts {
    events: u64,
    tokens: u64,
    hist: BTreeMap<usize, u64>,
}

struct Shared {
    tok: Tokenizer,
    model: String,
    to_engine: mpsc::UnboundedSender<Vec<u8>>,
    queues: Mutex<HashMap<u64, mpsc::UnboundedSender<Tokens>>>,
    next_rid: AtomicU64,
    bursts: Mutex<Bursts>,
}

struct Args {
    model_dir: PathBuf,
    sock: PathBuf,
    port: u16,
    model: String,
    wait_s: f64,
    threads: usize,
}

fn parse_args() -> Args {
    let mut a = Args { model_dir: PathBuf::new(), sock: PathBuf::new(), port: 8000, model: "m".into(), wait_s: 900.0, threads: 2 };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let v = argv.get(i + 1).cloned().unwrap_or_default();
        match argv[i].as_str() {
            "--model-dir" => a.model_dir = v.into(),
            "--sock" => a.sock = v.into(),
            "--port" => a.port = v.parse().expect("--port"),
            "--model" => a.model = v,
            "--wait-s" => a.wait_s = v.parse().expect("--wait-s"),
            "--threads" => a.threads = v.parse().expect("--threads"),
            "-h" | "--help" => {
                println!("mkfront --model-dir D --sock S [--port 8000] [--model m] [--wait-s 900] [--threads 2]");
                std::process::exit(0);
            }
            other => {
                eprintln!("mkfront: unknown argument {other}");
                std::process::exit(2);
            }
        }
        i += 2;
    }
    if a.model_dir.as_os_str().is_empty() || a.sock.as_os_str().is_empty() {
        eprintln!("mkfront: --model-dir and --sock are required");
        std::process::exit(2);
    }
    a
}

fn bad_request(message: &str) -> Response {
    (StatusCode::BAD_REQUEST, axum::Json(json!({"error": {"message": message}}))).into_response()
}

async fn models(State(s): State<Arc<Shared>>) -> Response {
    axum::Json(json!({"object": "list", "data": [{"id": s.model, "object": "model"}]})).into_response()
}

async fn bursts(State(s): State<Arc<Shared>>, Query(q): Query<HashMap<String, String>>) -> Response {
    let mut b = s.bursts.lock().unwrap();
    let hist: serde_json::Map<String, Value> = b.hist.iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
    let per = if b.events > 0 { json!(b.tokens as f64 / b.events as f64) } else { Value::Null };
    let report = json!({"events": b.events, "tokens": b.tokens, "tokens_per_event": per, "hist": hist});
    if q.get("reset").map(|v| !v.is_empty()).unwrap_or(false) {
        *b = Bursts::default();
    }
    axum::Json(report).into_response()
}

/// Python's truthiness for the JSON values a request may carry.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        Some(Value::String(t)) => !t.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn sse(chunk: &Value) -> Bytes {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"data: ");
    serde_json::to_writer(&mut out, chunk).expect("json");
    out.extend_from_slice(b"\n\n");
    Bytes::from(out)
}

async fn completions(State(s): State<Arc<Shared>>, raw: Bytes) -> Response {
    let body: Value = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(_) => return bad_request("the body is not JSON"),
    };
    if !truthy(body.get("stream")) {
        return bad_request("only streaming requests are served");
    }
    let ids: Vec<i64> = match body.get("prompt") {
        Some(Value::String(text)) => match s.tok.encode(text.as_str(), false) {
            Ok(enc) => enc.get_ids().iter().map(|&x| x as i64).collect(),
            Err(e) => return bad_request(&format!("tokenizer: {e}")),
        },
        Some(Value::Array(list)) if !list.is_empty() && list.iter().all(|x| x.is_i64()) => list.iter().map(|x| x.as_i64().unwrap()).collect(),
        _ => return bad_request("prompt must be text or a list of token ids"),
    };
    let n = match body.get("max_tokens") {
        Some(v) if truthy(Some(v)) => v.as_f64().map(|x| x as i64).unwrap_or(16),
        _ => 16,
    };
    let with_ids = truthy(body.get("mk_return_ids"));
    let include_usage = truthy(body.get("stream_options").and_then(|o| o.get("include_usage")));

    let rid = s.next_rid.fetch_add(1, Ordering::Relaxed);
    let (tx, mut rx) = mpsc::unbounded_channel::<Tokens>();
    s.queues.lock().unwrap().insert(rid, tx); // registered before the engine can answer
    let mut line = serde_json::to_vec(&json!({"rid": rid, "ids": ids, "n": n})).expect("json");
    line.push(b'\n');
    if s.to_engine.send(line).is_err() {
        s.queues.lock().unwrap().remove(&rid);
        return (StatusCode::SERVICE_UNAVAILABLE, "engine gone").into_response();
    }

    let (out_tx, out_rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(256);
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let shared = s.clone();
    tokio::spawn(async move {
        let head_id = format!("cmpl-{rid}");
        let mut out: Vec<u32> = Vec::with_capacity(n.max(0) as usize);
        let (mut prefix, mut read) = (0usize, 0usize); // incremental detokenization: text is released when it is whole
        let mut done = false;
        'stream: while !done {
            let Some((tokens, finished)) = rx.recv().await else { break };
            done = finished;
            let count = tokens.len();
            for (i, token) in tokens.into_iter().enumerate() {
                out.push(token as u32);
                let last = done && i == count - 1;
                let before = shared.tok.decode(&out[prefix..read], false).unwrap_or_default();
                let now = shared.tok.decode(&out[prefix..], false).unwrap_or_default();
                let (nb, nn) = (before.chars().count(), now.chars().count());
                let mut piece = String::new();
                if nn > nb && (last || !now.ends_with('\u{FFFD}')) {
                    piece = now.chars().skip(nb).collect();
                    prefix = read;
                    read = out.len();
                }
                let mut choice = json!({"index": 0, "text": piece, "logprobs": null,
                                        "finish_reason": if last { json!("length") } else { Value::Null }});
                if with_ids {
                    choice["mk_token_ids"] = json!([token]);
                }
                let chunk = json!({"id": head_id, "object": "text_completion", "created": created, "model": shared.model, "choices": [choice]});
                if out_tx.send(Ok(sse(&chunk))).await.is_err() {
                    break 'stream; // the client went away
                }
            }
        }
        if done {
            if include_usage {
                let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len()});
                let chunk = json!({"id": head_id, "object": "text_completion", "created": created, "model": shared.model, "choices": [], "usage": usage});
                let _ = out_tx.send(Ok(sse(&chunk))).await;
            }
            let _ = out_tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
        }
        shared.queues.lock().unwrap().remove(&rid);
    });
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(ReceiverStream::new(out_rx)))
        .unwrap()
}

fn main() {
    let args = parse_args();
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(args.threads.max(1))
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(serve(args));
}

async fn serve(args: Args) {
    let tok = Tokenizer::from_file(args.model_dir.join("tokenizer.json")).expect("tokenizer.json");
    let t0 = std::time::Instant::now();
    while !args.sock.exists() && t0.elapsed().as_secs_f64() < args.wait_s {
        tokio::time::sleep(Duration::from_millis(100)).await; // the engine process may still be loading
    }
    let stream = UnixStream::connect(&args.sock).await.expect("engine socket");
    let (rd, mut wr) = stream.into_split();
    let (to_engine, mut engine_rx) = mpsc::unbounded_channel::<Vec<u8>>();
    tokio::spawn(async move {
        while let Some(line) = engine_rx.recv().await {
            if wr.write_all(&line).await.is_err() {
                std::process::exit(3);
            }
        }
    });
    let shared = Arc::new(Shared { tok, model: args.model.clone(), to_engine, queues: Mutex::new(HashMap::new()),
                                   next_rid: AtomicU64::new(1), bursts: Mutex::new(Bursts::default()) });
    let pump = shared.clone();
    tokio::spawn(async move {
        let mut lines = BufReader::with_capacity(1 << 20, rd).lines();
        loop {
            let line = match lines.next_line().await {
                Ok(Some(l)) => l,
                _ => std::process::exit(3), // the engine process died: a server that answers nothing must not stay up
            };
            let events: Vec<(u64, Vec<i64>, bool)> = match serde_json::from_str(&line) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("mkfront: bad line from the engine: {e}");
                    continue;
                }
            };
            for (rid, tokens, finished) in events {
                if !tokens.is_empty() {
                    let mut b = pump.bursts.lock().unwrap();
                    b.events += 1;
                    b.tokens += tokens.len() as u64;
                    *b.hist.entry(tokens.len()).or_insert(0) += 1;
                }
                if let Some(q) = pump.queues.lock().unwrap().get(&rid) {
                    let _ = q.send((tokens, finished));
                }
            }
        }
    });
    let app = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/completions", post(completions))
        .route("/mk/bursts", get(bursts))
        .layer(axum::extract::DefaultBodyLimit::max(1 << 26))
        .with_state(shared);
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", args.port)).await.expect("bind");
    println!("MK_SERVE frontend ready on port {} (rust)", args.port);
    axum::serve(listener, app).tcp_nodelay(true).await.expect("serve");
}
