#!/usr/bin/env bash
# Only use with explicit authorization to share the two specified devices.
set -euo pipefail
cd "$(dirname "$0")"
session=simrec_ideas
mkdir -p experiments/ideas
if [[ "${1-}" != "--worker" ]]; then
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo "Session $session already exists"; exit 1
    fi
    [[ "${1-}" == screen || "${1-}" == confirm || "${1-}" == ablation ]] || exit 2
    tmux new-session -d -s "$session" -c "$PWD" -n grocery6 "bash launch_ideas.sh --worker 6 $1"
    tmux new-window -d -t "$session:" -c "$PWD" -n movie7 "bash launch_ideas.sh --worker 7 $1"
    echo "tmux attach -t $session   |   detach with Ctrl+B then D"
    exit
fi
: "${TMUX:?Start with bash launch_ideas.sh}"
case "$2" in
    6) dataset=Grocery_and_Gourmet_Food ;;
    7) dataset=MovieLens_1M ;;
    *) exit 2 ;;
esac
py="${SIMREC_PYTHON:-$HOME/.conda/envs/BabelRS/bin/python}"
if [[ ! -x "$py" ]]; then py=$(command -v python); fi
{
    echo "==== $(date -Is) session=$session owner=$(id -un) physical=$2 dataset=$dataset ===="
    nvidia-smi -i "$2" --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu --format=csv
    nvidia-smi -i "$2" --query-compute-apps=pid,used_memory --format=csv
    for pid in $(nvidia-smi -i "$2" --query-compute-apps=pid --format=csv,noheader); do
        ps -o user:24=,pid=,comm= -p "$pid" || true
    done
    available=$(nvidia-smi -i "$2" --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ "$available" -ge 12288 ]] || { echo "Insufficient free GPU memory"; exit 1; }
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$2" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER=PCI_BUS_ID SIMREC_SESSION="$session" SIMREC_GPU="$2" SIMREC_SHARED=1
    export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
    "$py" -u run_ideas.py "$3" --dataset "$dataset"
} 2>&1 | tee -a "experiments/ideas/${3}_gpu$2.log"
