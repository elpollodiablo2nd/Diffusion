"""Step 8: dock ALL 300 peptides with both scorings (vina + smina default) to close the
scope gap vs the original prompt. Same receptor/box/seed/exhaustiveness as step3.
Resumable: skips peptides whose pose logs already exist. Writes out/docking_full.csv."""
import concurrent.futures as cf
import csv
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "out")
DOCK = os.path.join(OUT, "dock")

import step3_dock as s3


def best_from_log(log):
    if not os.path.exists(log):
        return None
    for line in open(log):
        parts = line.strip().split()
        if parts and parts[0].isdigit():
            return float(parts[1])
    return None


def main():
    t0 = time.time()
    raw = pd.read_csv(os.path.join(OUT, "peptides_raw.csv"))
    os.makedirs(os.path.join(DOCK, "ligands_full"), exist_ok=True)
    os.makedirs(os.path.join(DOCK, "poses_full"), exist_ok=True)

    ligands = {}
    for _, r in raw.iterrows():
        pid = r["peptide_id"]
        pdbqt = os.path.join(DOCK, "ligands_full", pid + ".pdbqt")
        if not os.path.exists(pdbqt):
            s3.peptide_to_pdbqt(r["sequence"], pdbqt)
        ligands[pid] = pdbqt
    print(f"prepared {len(ligands)} ligands in {time.time()-t0:.0f} s", flush=True)

    def job(args):
        pid, lig, sc = args
        log = os.path.join(DOCK, "poses_full", f"{pid}_{sc}.log")
        best = best_from_log(log)
        if best is not None:
            return pid, sc, best
        cx, cy, cz = s3.BOX_CENTER
        sx, sy, sz = s3.BOX_SIZE
        cmd = [os.path.join(s3.BIN, "smina"), "--receptor", os.path.join(DOCK, "receptor.pdbqt"),
               "--ligand", lig, "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
               "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz),
               "--exhaustiveness", "16", "--num_modes", "9", "--seed", str(s3.SEED), "--cpu", "1"]
        if sc == "vina":
            cmd += ["--scoring", "vina"]
        pdbqt_out = os.path.join(DOCK, "poses_full", f"{pid}_{sc}.pdbqt")
        cmd += ["--out", pdbqt_out, "--log", log]
        s3.run_cmd(cmd)
        return pid, sc, best_from_log(log)

    jobs = [(pid, lig, sc) for pid, lig in ligands.items() for sc in ("vina", "smina")]
    results = {}
    t1 = time.time()
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        for i, (pid, sc, best) in enumerate(ex.map(job, jobs)):
            results.setdefault(pid, {})[sc] = best
            if i % 50 == 0:
                print(f"{i+1}/{len(jobs)} docked, {time.time()-t1:.0f} s", flush=True)
    print(f"all docking done in {time.time()-t1:.0f} s", flush=True)

    with open(os.path.join(OUT, "docking_full.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["peptide_id", "sequence", "ppl", "vina_best", "smina_best"])
        for _, r in raw.iterrows():
            pid = r["peptide_id"]
            w.writerow([pid, r["sequence"], r["ppl"],
                        results.get(pid, {}).get("vina", ""),
                        results.get(pid, {}).get("smina", "")])
    print("wrote out/docking_full.csv", flush=True)


if __name__ == "__main__":
    main()
