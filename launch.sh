#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
session=simrec_course
python_bin="${SIMREC_PYTHON:-$HOME/.conda/envs/BabelRS/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=$(command -v python); fi
mkdir -p experiments
if [[ "${1-}" != "--worker" ]]; then
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo "Session $session exists. Inspect with tmux attach -t $session"; exit 1
    fi
    printf -v command '%q ' env "SIMREC_PYTHON=$python_bin" bash ./launch.sh --worker "$@"
    tmux new-session -d -s "$session" -c "$PWD" "$command"
    echo "tmux attach -t $session   |   detach with Ctrl+B then D"
    exit
fi
shift
: "${TMUX:?Run bash launch.sh without --worker}"
{
    echo "==== $(date -Is) session=$session owner=$(id -un) ===="
    "$python_bin" -u gpu_guard.py "$@"
    if [[ -f summarize.py ]]; then
        "$python_bin" -u summarize.py
    fi
} 2>&1 | tee -a experiments/queue.log
