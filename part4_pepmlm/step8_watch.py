"""Progress checkpoint watcher for step8: every 300 s, scan poses_full logs,
write out/docking_full_progress.csv, and commit+push it to the PR branch."""
import csv
import glob
import os
import subprocess
import sys
import time

REPO = "/workspace/github__elpollodiablo2nd__Diffusion"
OUT = os.path.join(REPO, "out")
DOCK = os.path.join(OUT, "dock")
PROG = os.path.join(OUT, "docking_full_progress.csv")
BRANCH = "vibe/bhrf1-pepmlm-5c9065"


def best_from_log(log):
    for line in open(log):
        parts = line.strip().split()
        if parts and parts[0].isdigit():
            return float(parts[1])
    return None


def snapshot():
    rows = {}
    for log in glob.glob(os.path.join(DOCK, "poses_full", "*.log")):
        name = os.path.basename(log)[:-4]  # PEPxxxx_vina
        pid, sc = name.rsplit("_", 1)
        rows.setdefault(pid, {})[sc] = best_from_log(log)
    with open(PROG, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["peptide_id", "vina_best", "smina_best"])
        for pid in sorted(rows):
            w.writerow([pid, rows[pid].get("vina", ""), rows[pid].get("smina", "")])
    return len(rows)


def main():
    while True:
        n = snapshot()
        subprocess.run(["git", "-C", REPO, "add", "out/docking_full_progress.csv"], check=False)
        subprocess.run(["git", "-C", REPO, "commit", "-q", "-m",
                        f"Checkpoint full-dock progress: {n} peptides scored"], check=False)
        subprocess.run(["git", "-C", REPO, "push", "-q", "origin", BRANCH], check=False)
        print(f"checkpointed {n} peptides", flush=True)
        if os.path.exists(os.path.join(OUT, "docking_full.csv")):
            print("final CSV present, stopping watcher", flush=True)
            return
        time.sleep(300)


if __name__ == "__main__":
    main()
