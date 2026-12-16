#!/usr/bin/env bash
# Evidence next to the live view: titled tmux panes that the page does not feed.
#
#   1. load and power of every GPU, once a second, as nvidia-smi prints them; the title says which
#      GPU serves which replica (only on a host with a GPU)
#   2. prefix cache counters of every replica: each request on both paths (a Service has no log)
#   3. the router's access log: the replica the router chose for each request (llm-d path only)
#   4. a question from the audience: a real document, a real answer (scripts/llmd_ask.py)
#
# How they read together: the page names a replica and a miss, the counters of that replica show
# the prompt read with 0% from the cache, and its GPU works for those seconds while the other idles.
# Panes 2 and 3 look the same on a simulator; only 1 and 4 show that the GPU and the model are real.
#
# The mouse is off in this session: a turn of the wheel would put a pane into copy mode, where it
# stands still ([0/0] in its corner; q leaves it). The terminal then sends the wheel as arrow keys,
# so the panes do not echo what is typed, except the question pane, which starts selected.
#
# Usage: scripts/llmd-demo-panes.sh [kube context]     Titles are ASCII, so any VM locale shows them;
# questions may be in any language: the panes run in UTF-8. From inside tmux, start that one with tmux -u.
# Close: tmux kill-session -t llmd-proof
# Leave: Ctrl-b d; if started inside tmux, Ctrl-b L goes back to the previous session.
set -euo pipefail
export LC_ALL=C.UTF-8

S=llmd-proof
HERE=$(cd "$(dirname "$0")" && pwd)
E="python3 $(printf %q "$HERE/llmd_evidence.py")"
A="python3 $(printf %q "$HERE/llmd_ask.py")"
context=""
if [ -n "${1:-}" ]; then
  context="--context $(printf %q "$1")"
fi
command -v tmux >/dev/null || { echo "missing: tmux" >&2; exit 1; }

if [ -n "${TMUX:-}" ] && [ "$(tmux display-message -p '#S')" = "$S" ]; then
  echo "already inside $S: go back with Ctrl-b L and run it from there" >&2
  exit 1
fi
tmux kill-session -t "=$S" 2>/dev/null || true

# pane <title> <command> [keys]: the title sits in a pane option, so no program inside can change it.
pane() {
  local id run="export LC_ALL=C.UTF-8; $2"
  [ "${3:-}" = keys ] || run="stty -echo; $run"
  if tmux has-session -t "=$S" 2>/dev/null; then
    id=$(tmux split-window -P -F '#{pane_id}' -t "$S" "$run")
  else
    id=$(tmux new-session -d -P -F '#{pane_id}' -s "$S" "$run")
    tmux set-option -t "$S" mouse off
    tmux set-option -w -t "$S" remain-on-exit on # a failed command keeps its error on screen
    tmux set-option -w -t "$S" pane-border-status top
    tmux set-option -w -t "$S" pane-border-format ' #[bold]#{@title} '
  fi
  tmux set-option -p -t "$id" @title "$1"
  tmux select-layout -t "$S" tiled >/dev/null
}
gpu=$(command -v nvidia-smi || true)
if [ -n "$gpu" ]; then
  owners=$(eval "$E gpus $context" || echo "GPU of each replica: unknown")
  pane "nvidia-smi: load and power. $owners" \
    "nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,power.draw --format=csv -l 1"
fi
pane "Replica cache counters, both paths (time: the replica took the request)" "$E counters $context"
pane "Router access log, llm-d path only (time: the request was sent)" "$E router $context"
pane "Your question to the model, through llm-d" "$A $context" keys
[ -n "$gpu" ] || tmux select-layout -t "$S" even-vertical >/dev/null # wide panes read better than narrow ones

# tmux refuses to attach from inside tmux, so switch the current client there.
if [ -n "${TMUX:-}" ]; then
  exec tmux switch-client -t "$S"
fi
exec tmux -u attach -t "$S"
