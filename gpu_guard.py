"""Pick one idle physical device from live host data or fail closed."""
import argparse
import getpass
import os
from pathlib import Path
import subprocess
import sys
import time


def query(kind, fields):
    raw = subprocess.check_output(["nvidia-smi", f"--query-{kind}={fields}",
                                   "--format=csv,noheader,nounits"], text=True)
    return [[s.strip() for s in line.split(",")] for line in raw.splitlines() if line.strip()]


def inspect():
    cards = query("gpu", "index,uuid,memory.used,utilization.gpu")
    apps = query("compute-apps", "gpu_uuid,pid,used_memory")
    busy = {row[0] for row in apps}
    print(time.strftime("%F %T"), "index, uuid, MiB, utilization%", cards, flush=True)
    print("compute UUID/PID/MiB", apps, flush=True)
    for _, pid, _ in apps:
        if pid.isdigit():
            subprocess.run(["ps", "-o", "user=,pid=,comm=", "-p", pid], check=False)
    return {uid: idx for idx, uid, used, util in cards
            if uid not in busy and used.isdigit() and int(used) < 512
            and util.isdigit() and int(util) <= 2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--physical", type=int)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2024])
    args = parser.parse_args()
    if not os.environ.get("TMUX"):
        raise SystemExit("Start inside a named, detached tmux session.")
    session = subprocess.check_output(["tmux", "display-message", "-p", "-t",
                                       os.environ["TMUX_PANE"], "#S"], text=True).strip()
    print("session", session, "owner", getpass.getuser(), "pid", os.getpid(), flush=True)
    while True:
        first = inspect()
        if args.check:
            return
        if first:
            time.sleep(3)
            second = inspect()
            for uid, idx in second.items():
                if first.get(uid) != idx or (args.physical is not None and int(idx) != args.physical):
                    continue
                os.environ.update(CUDA_VISIBLE_DEVICES=uid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                                  OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2",
                                  SIMREC_GPU=idx, SIMREC_SESSION=session, PYTHONUNBUFFERED="1")
                print("selected", idx, uid, flush=True)
                os.execv(sys.executable, [sys.executable, str(Path(__file__).with_name("run.py")),
                                          "--seeds", *map(str, args.seeds)])
        print("WAITING for an idle GPU, no training started", flush=True)
        time.sleep(max(args.interval, 30))


if __name__ == "__main__":
    main()
