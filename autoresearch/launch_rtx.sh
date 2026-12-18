#!/usr/bin/env bash
# bash autoresearch/launch_rtx.sh RUN_DIR CARD [HOURS=12] [TRACK=A]: an Inkling-2-Mini autoresearch run on one consumer card
# (CARD: rtx4090 | rtx5090). launch_mac.sh's loop for CUDA: start.py makes the run from START (a directory with engine/),
# the agent (MODEL) runs in RUN_DIR/workspace and is resumed while the board has time left. A session that ends within
# 5 minutes (a usage limit, an API error) is followed by a 10 minute pause. POWEROFF=1 shuts the machine down at the end.
# Logs: RUN_DIR/agent-N.jsonl and RUN_DIR/launch.log.
set -uo pipefail
zoo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
run="${1:?run dir}"; card="${2:?card}"; hours="${3:-12}"; track="${4:-A}"
model="${MODEL:-claude-fable-5-2}"; resumes="${MAX_RESUMES:-120}"
export MK_ROOT="${MK_ROOT:-$HOME/mk}" MK_HW="$card"
export MK_MODEL_DIR="${MK_MODEL_DIR:-$HOME/models/Inkling-2-Mini}" MK_REF_DIR="${MK_REF_DIR:-$MK_ROOT/ref/thinkingmachines-inkling-2-mini}"
export MK_PY="$MK_ROOT/venvs/eval/bin/python" MK_EVAL_PY="$MK_ROOT/venvs/eval/bin/python" MK_TOOLS_PY="$MK_ROOT/tools/bin/python"
export CUDA_HOME=/usr/local/cuda HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$run/bin:$MK_ROOT/venvs/eval/bin:/usr/local/cuda/bin:$PATH"
[ -s "$MK_REF_DIR/meta.json" ] || { echo "no reference in $MK_REF_DIR"; exit 2; }
[ -d "$run" ] || python "$zoo/autoresearch/start.py" "$run" --model thinkingmachines/Inkling-2-Mini --card "$card" --track "$track" \
  --hours "$hours" --model-dir "$MK_MODEL_DIR" --ref-dir "$MK_REF_DIR" ${START:+--engine "$START"} || exit 3
[ -n "${EXTRA_PROMPT:-}" ] && [ -f "$EXTRA_PROMPT" ] && { echo; cat "$EXTRA_PROMPT"; } >> "$run/PROMPT.md"
[ -n "${PREPARE_ONLY:-}" ] && exit 0
exec >> "$run/launch.log" 2>&1
log() { echo "$(date -u '+%F %TZ') $*"; }
time_left() { mk board 2>/dev/null | sed -n 's/.* \([0-9.]*\) left;.*/\1/p' | head -1; }
log "run $run on $card, $hours h, track $track, agent $model"
cd "$run/workspace" || exit 4
for i in $(seq 0 "$resumes"); do
  left="$(time_left)"; awk -v l="${left:-0}" 'BEGIN { exit !(l > 0.1) }' || break
  limit="$(awk -v l="$left" 'BEGIN { printf "%d", l * 3600 + 900 }')"; t=$(date +%s)
  log "agent session $i, $left h left"
  if [ "$i" = 0 ]; then
    timeout "$limit" claude -p "$(cat ../PROMPT.md)" --model "$model" --dangerously-skip-permissions --output-format stream-json --verbose > "$run/agent-$i.jsonl" 2>&1 < /dev/null
  else
    timeout "$limit" claude -p --continue "You stopped, but the run still has ${left} hours on the board. Continue the run as PROMPT.md says: read your notes and \`mk board\`, decide the next experiment, and keep going until the time is used up." \
      --model "$model" --dangerously-skip-permissions --output-format stream-json --verbose > "$run/agent-$i.jsonl" 2>&1 < /dev/null
  fi
  log "session $i ended with $? after $(( $(date +%s) - t )) s"
  [ $(( $(date +%s) - t )) -lt 300 ] && sleep 600
done
log "run finished: $(mk board 2>/dev/null | head -1)"
[ "${POWEROFF:-0}" = 1 ] && { sync; sudo poweroff; }
