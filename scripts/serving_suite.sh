#!/bin/bash
# WS=DIR MK_MODEL_DIR=D bash scripts/serving_suite.sh FRONT OUT [WORKLOADS]: serve the engine in WS (a directory with
# engine/) behind FRONT (python | rust: mkfront/, MKFRONT=binary) and run serving workloads with eval/client.py: time to
# first token by prompt length (steady), 1 to 16 streams (concurrency), the evaluator's HTTP workload (over), a long
# prompt arriving while 7 streams decode (arrivals), short requests one after another (churn) and the Mooncake trace cut
# to a 2,048-token context (replay). One JSON per workload in OUT; server logs in OUT/logs; scripts/serving_summary.py
# prints them side by side. Server and client are pinned to SERVER_CPUS / CLIENT_CPUS (default 0-5 / 6-11).
set -u
: "${MK_ROOT:?MK_ROOT (scripts/env.sh)}"
FRONT=$1; OUT=$2; WL=${3:-"steady concurrency over arrivals churn replay"}
ZOO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; WS=${WS:?WS: a directory with engine/}; MD=${MK_MODEL_DIR:?MK_MODEL_DIR}
EPY=$MK_ROOT/venvs/eval/bin/python; TPY=$MK_ROOT/tools/bin/python
TRACE=$MK_ROOT/ref/toolagent_trace.jsonl
SRV="taskset -c ${SERVER_CPUS:-0-5}"; CLI="taskset -c ${CLIENT_CPUS:-6-11}"
mkdir -p $OUT/logs; SOCK=/tmp/mk-serve-$$.sock; PORT=18000
echo "$(date -u +%FT%TZ) suite front=$FRONT workloads='$WL'" | tee -a $OUT/suite.log
$SRV $EPY $ZOO/eval/serve_engine.py engine --workspace $WS --model-dir $MD --sock $SOCK --max-batch 8 --max-context 2048 \
  > $OUT/logs/engine.log 2>&1 &
EPID=$!
case $FRONT in
  python) $SRV $TPY $ZOO/eval/serve_engine.py frontend --model-dir $MD --sock $SOCK --port $PORT > $OUT/logs/frontend.log 2>&1 & ;;
  rust)   $SRV ${MKFRONT:-$ZOO/mkfront/target/release/mkfront} --model-dir $MD --sock $SOCK --port $PORT > $OUT/logs/frontend.log 2>&1 & ;;
esac
FPID=$!
trap 'kill $FPID $EPID 2>/dev/null; sleep 2; kill -9 $FPID $EPID 2>/dev/null; rm -f $SOCK' EXIT
for i in $(seq 600); do curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break; kill -0 $EPID 2>/dev/null || { echo "engine died"; tail -20 $OUT/logs/engine.log; exit 1; }; sleep 1; done
curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "server not up"; exit 1; }
echo "$(date -u +%FT%TZ) server up" | tee -a $OUT/suite.log
C() { local name=$1; shift; echo "$(date -u +%FT%TZ) $name" | tee -a $OUT/suite.log
  $CLI $TPY $ZOO/eval/client.py "$@" --base http://127.0.0.1:$PORT --model m --model-dir $MD --label $name --out $OUT/$name.json > $OUT/logs/$name.log 2>&1
  echo "  rc=$? $(tail -c 300 $OUT/logs/$name.log | tr '\n' ' ' | cut -c1-300)" | tee -a $OUT/suite.log; }
for w in $WL; do case $w in
  steady)      # time to first token and decode speed by prompt length
    for B in 1 8; do for P in 64 512 1536; do C steady_b${B}_p${P} steady --batch $B --prompt-tokens $P --max-tokens 256 --repeats 3 --nvml; done; done ;;
  concurrency) # how speed scales with the number of streams (engine batch limit 8)
    for B in 1 2 4 8 16; do C conc_b$B steady --batch $B --prompt-tokens 64 --max-tokens 512 --repeats 3 --nvml; done ;;
  over)        # the HTTP headline workload: prompt 64, 1024 tokens (same as the evaluation's http stage)
    for B in 1 8; do C head_b$B steady --batch $B --prompt-tokens 64 --max-tokens 1024 --repeats 3 --nvml; done ;;
  arrivals)    # a new 1536-token request every 10 s while 7 streams decode
    C arrivals arrivals --streams 7 --prompt-tokens 64 --max-tokens 256 --arrival-tokens 1536 --arrival-max-tokens 16 --period-s 10 --duration-s 90 --warmup-s 10 ;;
  churn)       # short requests one after another from 8 clients
    C churn churn --batch 8 --prompt-tokens 64 --max-tokens 64 --duration-s 60 --warmup-s 10 ;;
  replay)      # the Mooncake tool & agent trace, inputs cut to 1536 and outputs to 512 (context 2048)
    for R in 0.25 0.5 1; do C replay_r$R replay --trace $TRACE --rate-scale $(python3 -c "print($R/6.67)") --duration-s 120 --drain-s 240 \
      --max-input-tokens 1536 --max-output-tokens 512 --read-timeout 900; done ;;
esac; done
echo "$(date -u +%FT%TZ) done" | tee -a $OUT/suite.log
