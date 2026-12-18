#!/usr/bin/env bash
# bash autoresearch/launch_swarm.sh RUN_DIR CARD [HOURS=12]: several agents on one run, one board and one GPU.
#
#   AGENTS="fable-1:claude-fable-5-2 opus-1:claude-opus-5-5 opus-2:claude-opus-5-5"   name:model, space separated
#   START=DIR          the engine they start from (a directory with engine/)
#   EVAL=online|kernel the evaluator (default online);  EVAL_ARGS="--rates 0.5 ..." appended to its command line
#   TEMPLATE=FILE      the prompt template (default autoresearch/prompts/swarm_online.md); FOCUS_<name>="..." per agent
#   SKILL=FILE         an extra skill, copied as .claude/skills/megakernel-online/SKILL.md
#   REFS=FILE          JSON list of reference lines for the board ({"name", "value", "note"})
#   STOP_AT=0.9        autoresearch/swarm_watchdog.py: an agent stops when its model's own weekly window in its log
#                      reaches this share, every agent when the all-models weekly window does
#   POWEROFF=1         shut the machine down when every agent has stopped
#
# What it builds (once): start.py's run, then RUN/repo.git (the workspace as the first commit) and for every agent
# RUN/agents/NAME/{workspace (a clone on branch NAME), bin/mk (MK_AGENT, MK_WORKSPACE), PROMPT.md}. Each agent runs
# in its own loop as launch_rtx.sh does (resumed while the board has time), with CUDA_VISIBLE_DEVICES empty: the GPU
# is reached through `mk gpu` and `mk submit`, one at a time. Logs: RUN/agents/NAME/agent-N.jsonl, RUN/launch.log.
set -uo pipefail
zoo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
run="${1:?run dir}"; card="${2:?card}"; hours="${3:-12}"
agents="${AGENTS:-fable-1:claude-fable-5-2 opus-1:claude-opus-5-5 opus-2:claude-opus-5-5}"
resumes="${MAX_RESUMES:-120}"; stop_at="${STOP_AT:-0.9}"
export MK_ROOT="${MK_ROOT:-$HOME/mk}" MK_HW="$card"
export MK_MODEL_DIR="${MK_MODEL_DIR:-$HOME/models/Inkling-2-Mini}" MK_REF_DIR="${MK_REF_DIR:-$MK_ROOT/ref/thinkingmachines-inkling-2-mini}"
export MK_PY="$MK_ROOT/venvs/eval/bin/python" MK_EVAL_PY="$MK_ROOT/venvs/eval/bin/python" MK_TOOLS_PY="$MK_ROOT/tools/bin/python"
export MK_TRACE="${MK_TRACE:-$MK_ROOT/ref/toolagent_trace.jsonl}"
export CUDA_HOME=/usr/local/cuda HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$MK_ROOT/venvs/eval/bin:/usr/local/cuda/bin:$PATH"
[ -s "$MK_REF_DIR/meta.json" ] || { echo "no reference in $MK_REF_DIR"; exit 2; }

if [ ! -d "$run" ]; then
  python3 "$zoo/autoresearch/start.py" "$run" --model thinkingmachines/Inkling-2-Mini --card "$card" --hours "$hours" \
    --eval "${EVAL:-online}" --model-dir "$MK_MODEL_DIR" --ref-dir "$MK_REF_DIR" ${START:+--engine "$START"} || exit 3
  ws="$run/workspace"
  [ -n "${START:-}" ] && [ -d "$START/notes" ] && cp -r "$START/notes/." "$ws/notes/"
  [ -n "${SKILL:-}" ] && mkdir -p "$ws/.claude/skills/megakernel-online" && cp "$SKILL" "$ws/.claude/skills/megakernel-online/SKILL.md"
  printf '__pycache__/\n*.so\nbuild/\n' > "$ws/.gitignore"
  git -C "$ws" init -q -b main && git -C "$ws" add -A && git -C "$ws" -c user.name=mk -c user.email=mk@localhost commit -qm "start: the engine the swarm starts from"
  git clone -q --bare "$ws" "$run/repo.git"
  python3 - "$run" "$agents" "${EVAL_ARGS:-}" "${REFS:-}" <<'PY'
import json, shlex, sys
from pathlib import Path
run, agents, eval_args, refs = Path(sys.argv[1]), sys.argv[2].split(), shlex.split(sys.argv[3]), sys.argv[4]
c = json.loads((run / "run.json").read_text())
c["swarm"] = {"agents": [{"name": a.split(":")[0], "model": a.split(":")[1]} for a in agents]}
c["eval_args"] = eval_args
if refs:
    c["reference_lines"] = json.loads(Path(refs).read_text())
(run / "run.json").write_text(json.dumps(c, indent=1) + "\n")
PY
  template="${TEMPLATE:-$zoo/autoresearch/prompts/swarm_online.md}"
  team="$(for a in $agents; do printf '%s (%s), ' "${a%%:*}" "${a#*:}"; done | sed 's/, $//')"
  for a in $agents; do
    name="${a%%:*}"; model="${a#*:}"; d="$run/agents/$name"
    mkdir -p "$d/bin"
    git clone -q "$run/repo.git" "$d/workspace"
    git -C "$d/workspace" checkout -q -b "$name"
    git -C "$d/workspace" config user.name "$name"; git -C "$d/workspace" config user.email "$name@swarm"
    printf '#!/bin/sh\nMK_RUN="%s" MK_AGENT="%s" MK_WORKSPACE="%s" exec python3 "%s/autoresearch/mk.py" "$@"\n' "$run" "$name" "$d/workspace" "$zoo" > "$d/bin/mk"
    chmod +x "$d/bin/mk"
    focus_var="FOCUS_${name//-/_}"; focus="${!focus_var:-}"
    sed -e "s|<agent>|$name|g" -e "s|<agent_model>|$model|g" -e "s|<team>|$team|g" -e "s|<mk>|$d/bin/mk|g" \
        -e "s|<hours>|$hours|g" -e "s|<card>|$card|g" -e "s|<run>|$run|g" "$template" > "$d/PROMPT.md"
    [ -n "$focus" ] && printf '\n## Your first focus\n\n%s\n' "$focus" >> "$d/PROMPT.md"
    [ -n "${EXTRA_PROMPT:-}" ] && [ -f "$EXTRA_PROMPT" ] && { echo; cat "$EXTRA_PROMPT"; } >> "$d/PROMPT.md"
  done
fi
[ -n "${PREPARE_ONLY:-}" ] && exit 0
exec >> "$run/launch.log" 2>&1
log() { echo "$(date -u '+%F %TZ') $*"; }
time_left() { MK_RUN="$run" python3 "$zoo/autoresearch/mk.py" board 2>/dev/null | sed -n 's/.* \([0-9.]*\) left;.*/\1/p' | head -1; }
rm -f "$run/STOP"

agent_loop() {  # name model
  local name=$1 model=$2 d="$run/agents/$1" i left limit t rc
  cd "$d/workspace" || return
  for i in $(seq 0 "$resumes"); do
    [ -e "$run/STOP" ] || [ -e "$d/STOP" ] && break
    left="$(time_left)"; awk -v l="${left:-0}" 'BEGIN { exit !(l > 0.1) }' || break
    limit="$(awk -v l="$left" 'BEGIN { printf "%d", l * 3600 + 900 }')"; t=$(date +%s)
    log "$name session $i, $left h left"
    if [ "$i" = 0 ]; then
      CUDA_VISIBLE_DEVICES= MK_GPU_DEVICES=0 PATH="$d/bin:$PATH" timeout "$limit" claude -p "$(cat "$d/PROMPT.md")" --model "$model" \
        --dangerously-skip-permissions --output-format stream-json --verbose > "$d/agent-$i.jsonl" 2>&1 < /dev/null &
    else
      CUDA_VISIBLE_DEVICES= MK_GPU_DEVICES=0 PATH="$d/bin:$PATH" timeout "$limit" claude -p --continue "You stopped, but the run still has ${left} hours on the board. Run \`mk inbox\` and \`mk board\`, read your notes, decide the next experiment with the team, and keep going until the time is used up." \
        --model "$model" --dangerously-skip-permissions --output-format stream-json --verbose > "$d/agent-$i.jsonl" 2>&1 < /dev/null &
    fi
    echo $! > "$d/session.pid"; wait $!; rc=$?
    log "$name session $i ended with $rc after $(( $(date +%s) - t )) s"
    [ $(( $(date +%s) - t )) -lt 300 ] && ! [ -e "$run/STOP" ] && sleep 600
  done
  log "$name stopped"
}

log "swarm $run on $card, $hours h: $agents; eval ${EVAL:-online} ${EVAL_ARGS:-}"
python3 "$zoo/autoresearch/swarm_watchdog.py" "$run" --stop-at "$stop_at" & wpid=$!
pids=()
for a in $agents; do
  agent_loop "${a%%:*}" "${a#*:}" & pids+=($!)
  sleep 45  # do not all reach for the GPU at once
done
wait "${pids[@]}"
kill $wpid 2>/dev/null
log "swarm finished: $(MK_RUN="$run" python3 "$zoo/autoresearch/mk.py" board 2>/dev/null | head -1)"
[ "${POWEROFF:-0}" = 1 ] && { sync; sudo poweroff; }
