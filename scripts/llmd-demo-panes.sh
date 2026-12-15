#!/usr/bin/env bash
# Evidence next to the live view: four titled tmux panes that the page does not feed.
#
#   1. GPU load and power of every card, once a second (nvidia-smi; skipped without a GPU)
#   2. the model servers' own logs
#   3. the router's access log: the replica the router chose for each request (llm-d path only)
#   4. prefix cache counters of every replica: each request on both paths (a Service has no log)
#
# Usage: scripts/llmd-demo-panes.sh [kube context]     Titles are ASCII, so any VM locale shows them.
# Close: tmux kill-session -t llmd-proof
# Leave: Ctrl-b d; if started inside tmux, Ctrl-b L goes back to the previous session.
set -euo pipefail

S=llmd-proof
K="kubectl -n llm-d-lab"
E="python3 $(printf %q "$(cd "$(dirname "$0")" && pwd)/llmd_evidence.py")"
context=""
if [ -n "${1:-}" ]; then
  K="kubectl --context $1 -n llm-d-lab"
  context="--context $1"
fi
command -v tmux >/dev/null || { echo "missing: tmux" >&2; exit 1; }

titles=("GPU load and power" "Model server logs" "Router access log: llm-d path only"
  "Replica cache counters: both paths, llm-d and Service")

if command -v nvidia-smi >/dev/null; then
  gpu="nvidia-smi dmon -s pu -d 1"
else
  gpu="echo 'no GPU on this host: the model servers are simulators'; exec sleep infinity"
fi

if [ -n "${TMUX:-}" ] && [ "$(tmux display-message -p '#S')" = "$S" ]; then
  echo "already inside $S: go back with Ctrl-b L and run it from there" >&2
  exit 1
fi
tmux kill-session -t "=$S" 2>/dev/null || true

# pane <title> <command>: the title sits in a pane option, so no program inside can change it.
pane() {
  local id
  if tmux has-session -t "=$S" 2>/dev/null; then
    id=$(tmux split-window -P -F '#{pane_id}' -t "$S" "$2")
  else
    id=$(tmux new-session -d -P -F '#{pane_id}' -s "$S" "$2")
    tmux set-option -w -t "$S" remain-on-exit on # a failed command keeps its error on screen
    tmux set-option -w -t "$S" pane-border-status top
    tmux set-option -w -t "$S" pane-border-format ' #[bold]#{@title} '
  fi
  tmux set-option -p -t "$id" @title "$1"
  tmux select-layout -t "$S" tiled >/dev/null
}
pane "${titles[0]}" "$gpu"
pane "${titles[1]}" "$K logs -f --prefix --tail=0 --max-log-requests=20 -l app=llmd-model"
pane "${titles[2]}" "$E router $context"
pane "${titles[3]}" "$E counters $context"

# tmux refuses to attach from inside tmux, so switch the current client there.
if [ -n "${TMUX:-}" ]; then
  exec tmux switch-client -t "$S"
fi
exec tmux attach -t "$S"
