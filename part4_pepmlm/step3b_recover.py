"""Recovery for step 3: '--scoring smina' is not a valid smina scoring name, so the
smina-default runs failed. This reruns docking WITHOUT --scoring (smina default
DFIRE-based function), reuses the completed vina-scoring logs, reruns the BID redock
control, runs LightDock-DFIRE, and writes out/docking.csv + out/control.json."""
import csv
import json
import os
import time
import concurrent.futures as cf

import step3_dock as s3
from step3_dock import (DOCK, OUT, SEED, BOX_CENTER, BOX_SIZE, log_time, run_cmd,
                        dock_one, extract_model1_rmsd, interface_residues,
                        run_lightdock, peptide_to_pdbqt, extract_chain)


def parse_log_best(path):
    if not os.path.exists(path):
        return None
    for line in open(path):
        parts = line.strip().split()
        if parts and parts[0].isdigit():
            return float(parts[1])
    return None


def main():
    t0 = time.time()
    with open(os.path.join(OUT, "peptides_raw.csv")) as f:
        rows = list(csv.DictReader(f))
    rows_sorted = sorted(rows, key=lambda r: float(r["ppl"]))
    top_dock = rows_sorted[:40]

    results = {}
    for row in top_dock:
        pid = row["peptide_id"]
        v = parse_log_best(os.path.join(DOCK, "poses", f"{pid}_vina.log"))
        if v is None:
            v = parse_log_best(os.path.join(DOCK, "poses", f"{pid}_vina.pdbqt"))
        results.setdefault(pid, {})["vina"] = v

    ligands = {}
    for row in top_dock:
        pdbqt = os.path.join(DOCK, "ligands", row["peptide_id"] + ".pdbqt")
        if not os.path.exists(pdbqt):
            peptide_to_pdbqt(row["sequence"], pdbqt)
        if os.path.exists(pdbqt):
            ligands[row["peptide_id"]] = pdbqt

    t2 = time.time()
    jobs = [(pid, lig, "default") for pid, lig in ligands.items()]
    with cf.ThreadPoolExecutor(max_workers=5) as ex:
        for pid, sc, best, rc in ex.map(s3_dock_default, jobs):
            results.setdefault(pid, {})["smina"] = best
    log_time("step3_docking_smina_default", time.time() - t2)
    print(f"smina-default docking done in {time.time()-t2:.1f} s", flush=True)

    t3 = time.time()
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1
    bid_seq = "".join(seq1(r.get_resname()) for r in
                      PDBParser(QUIET=True).get_structure("s", os.path.join(s3.DATA, "8SM5.pdb"))[0]["B"]
                      if r.id[0] == " ")
    extract_chain(os.path.join(s3.DATA, "8SM5.pdb"), "B", os.path.join(DOCK, "bid_ref.pdb"))
    bid_pdbqt = os.path.join(DOCK, "bid.pdbqt")
    peptide_to_pdbqt(bid_seq, bid_pdbqt)
    ctrl = {}
    for sc in ("vina", "default"):
        _, _, best, _ = s3_dock_default(("BIDCTRL", bid_pdbqt, sc))
        out = os.path.join(DOCK, "poses", f"BIDCTRL_{sc}.pdbqt")
        rmsd, n = (None, 0)
        if os.path.exists(out):
            rmsd, n = extract_model1_rmsd(out, os.path.join(DOCK, "bid_ref.pdb"))
        ctrl[sc] = best
        ctrl[sc + "_rmsd"] = rmsd
        ctrl[sc + "_n_atoms"] = n
    log_time("step3_redock_control", time.time() - t3)
    print("redock control:", ctrl, flush=True)

    t4 = time.time()
    rec_res = interface_residues(os.path.join(s3.DATA, "8SM5.pdb"), "A", "B")
    ld_scores = run_lightdock(rows_sorted[:25], os.path.join(DOCK, "receptor.pdb"), rec_res, 4)
    log_time("step3_lightdock", time.time() - t4)
    print(f"lightdock done in {time.time()-t4:.1f} s on {len(ld_scores)} peptides", flush=True)

    with open(os.path.join(OUT, "docking.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["peptide_id", "sequence", "ppl", "vina_best", "smina_best", "lightdock_best"])
        for row in rows:
            pid = row["peptide_id"]
            w.writerow([pid, row["sequence"], row["ppl"],
                        results.get(pid, {}).get("vina", ""),
                        results.get(pid, {}).get("smina", ""),
                        ld_scores.get(pid, "")])
    with open(os.path.join(OUT, "control.json"), "w") as f:
        json.dump({"bid_redock": ctrl, "box_center": BOX_CENTER, "box_size": BOX_SIZE,
                   "docked_peptides": len(ligands)}, f, indent=2)
    log_time("step3_total", time.time() - t0)
    print("wrote out/docking.csv and out/control.json", flush=True)


def s3_dock_default(args):
    """dock_one variant: scoring 'default' means no --scoring flag (smina builtin)."""
    pid, lig_pdbqt, scoring = args
    base = os.path.join(DOCK, "poses", pid)
    out = base + f"_{scoring}.pdbqt"
    log = base + f"_{scoring}.log"
    cx, cy, cz = BOX_CENTER
    sx, sy, sz = BOX_SIZE
    cmd = [os.path.join(s3.BIN, "smina"), "--receptor", os.path.join(DOCK, "receptor.pdbqt"),
           "--ligand", lig_pdbqt, "--center_x", str(cx), "--center_y", str(cy),
           "--center_z", str(cz), "--size_x", str(sx), "--size_y", str(sy),
           "--size_z", str(sz), "--exhaustiveness", "16", "--num_modes", "9",
           "--seed", str(SEED), "--cpu", "1"]
    if scoring == "vina":
        cmd += ["--scoring", "vina"]
    cmd += ["--out", out, "--log", log]
    r = run_cmd(cmd)
    best = parse_log_best(log)
    if best is None and os.path.exists(out):
        for line in open(out):
            if line.startswith("REMARK VINA RESULT"):
                best = float(line.split()[3])
                break
    return pid, "smina" if scoring == "default" else scoring, best, r.returncode


if __name__ == "__main__":
    main()
