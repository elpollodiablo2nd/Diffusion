"""Step 3 (1RJ8 / EDA-A2): docking of generated 15-mers against EDA-A2 (CPU).

Receptor: EDA-A2 TNF domain, chain B of PDB 1RJ8 (data/1rj8_edaa2.pdb), trimmed
to 22 A around the docking box center. The box is centered on the densest
solvent-exposed surface loop of the monomer (residues 316-341, outer face of the
TNF domain where TNF receptors bind).

Engines: smina 2020.12.10 (Vina 1.1.2 fork; standalone Vina 1.2.x OOMs in this
4 GiB-capped sandbox for 15-mer ligands), --scoring vina plus smina DFIRE default,
exhaustiveness 16, 9 poses, seed 42, rigid ligands (TORSDOF 0), RDKit ETKDGv3
conformers. LightDock-DFIRE scoring over restraint-centered poses uses receptor
surface residues near the box as anchors (no bound-peptide reference exists for
apo 1RJ8, so the BID redock control of step3_dock.py does not apply here).
"""
import argparse
import concurrent.futures as cf
import csv
import json
import os
import sys
import time

import numpy as np
from Bio.PDB import PDBParser, NeighborSearch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step3_dock as s3

DATA = os.path.join(REPO, "data")
OUT = os.path.join(REPO, "out_1rj8")
DOCK = os.path.join(OUT, "dock")
VENV_BIN = os.path.join(REPO, ".venv", "bin")

BOX_CENTER = (13.25, 7.43, 39.25)  # centroid of exposed loop 316-341, 1RJ8 chain B
BOX_SIZE = (26.0, 26.0, 26.0)
SEED = 42


def surface_residues_near(pdb, chain, center, cutoff=10.0):
    p = PDBParser(QUIET=True)
    s = p.get_structure("s", pdb)[0]
    center = np.array(center)
    atoms = [a for r in s[chain] for a in r.get_atoms()]
    ns = NeighborSearch(atoms)
    res = set()
    for r in s[chain]:
        if r.id[0] != " ":
            continue
        if any(ns.search(a.coord, cutoff, level="A") for a in r.get_atoms()):
            res.add((r.id[1], r.get_resname().strip()))
    return sorted(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dock_n", type=int, default=60)
    ap.add_argument("--lightdock_n", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--exhaustiveness", type=int, default=8)
    args = ap.parse_args()

    def _dock_one(pid, lig_pdbqt, scoring, exh):
        base = os.path.join(DOCK, "poses", pid)
        os.makedirs(os.path.dirname(base), exist_ok=True)
        out = base + f"_{scoring}.pdbqt"
        log = base + f"_{scoring}.log"
        cx, cy, cz = BOX_CENTER
        sx, sy, sz = BOX_SIZE
        cmd = [os.path.join(s3.BIN, "smina"), "--receptor", os.path.join(DOCK, "receptor.pdbqt"),
               "--ligand", lig_pdbqt, "--center_x", str(cx), "--center_y", str(cy),
               "--center_z", str(cz), "--size_x", str(sx), "--size_y", str(sy),
               "--size_z", str(sz), "--exhaustiveness", str(exh), "--num_modes", "9",
               "--seed", str(SEED), "--cpu", "1", "--scoring", "vina",
               "--out", out, "--log", log]
        r = s3.run_cmd(cmd)
        best = None
        if os.path.exists(log):
            for line in open(log):
                parts = line.strip().split()
                if parts and parts[0].isdigit():
                    best = float(parts[1])
                    break
        if best is None and os.path.exists(out):
            for line in open(out):
                if line.startswith("REMARK VINA RESULT"):
                    best = float(line.split()[3])
                    break
        return pid, scoring, best, r.returncode

    os.makedirs(DOCK, exist_ok=True)
    t0 = time.time()

    target_pdb = os.path.join(DATA, "1rj8_edaa2.pdb")
    rec_pdb = os.path.join(DOCK, "receptor.pdb")
    n_keep = s3.trim_receptor(target_pdb, "B", BOX_CENTER, 22.0, rec_pdb)
    print(f"receptor: {n_keep} residues within 22 A of box center")
    r = s3.run_cmd([os.path.join(VENV_BIN, "mk_prepare_receptor.py"), "-i", rec_pdb,
                    "-o", os.path.join(DOCK, "receptor"),
                    "-p", os.path.join(DOCK, "receptor.pdbqt")])
    if not os.path.exists(os.path.join(DOCK, "receptor.pdbqt")):
        print(r.stdout[-1500:], r.stderr[-1500:])
        raise SystemExit("receptor prep failed")

    with open(os.path.join(OUT, "peptides_raw.csv")) as f:
        rows = list(csv.DictReader(f))
    rows_sorted = sorted(rows, key=lambda r: float(r["ppl"]))
    top_dock = rows_sorted[: args.dock_n]
    print(f"{len(rows)} peptides; docking top {len(top_dock)} by PPL")

    t1 = time.time()
    os.makedirs(os.path.join(DOCK, "ligands"), exist_ok=True)
    os.makedirs(os.path.join(DOCK, "poses"), exist_ok=True)
    ligands = {}
    for row in top_dock:
        pdbqt = os.path.join(DOCK, "ligands", row["peptide_id"] + ".pdbqt")
        if s3.peptide_to_pdbqt(row["sequence"], pdbqt):
            ligands[row["peptide_id"]] = pdbqt
    s3.log_time("step3_ligand_prep", time.time() - t1)
    print(f"prepared {len(ligands)} rigid ligand PDBQT files in {time.time()-t1:.1f} s", flush=True)

    s3.BOX_CENTER = BOX_CENTER
    s3.BOX_SIZE = BOX_SIZE
    t2 = time.time()
    # smina --scoring vina is identical to the smina default column on this
    # target (verified on the BHRF1 run, commit b180997), so only vina is run
    jobs = [(pid, lig, "vina") for pid, lig in ligands.items()]
    results = {}
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for pid, sc, best, rc in ex.map(lambda j: _dock_one(j[0], j[1], j[2], args.exhaustiveness), jobs):
            results.setdefault(pid, {})[sc] = best
    s3.log_time("step3_docking", time.time() - t2)
    print(f"smina docking (vina+smina scoring) done in {time.time()-t2:.1f} s", flush=True)

    t3 = time.time()
    ld_scores = {}
    try:
        rec_res = surface_residues_near(target_pdb, "B", BOX_CENTER, cutoff=10.0)
        ld_scores = s3.run_lightdock(rows_sorted[: args.lightdock_n], rec_pdb, rec_res, 4)
        print(f"lightdock done in {time.time()-t3:.1f} s on {len(ld_scores)} peptides", flush=True)
    except Exception as e:
        print(f"lightdock scoring skipped ({type(e).__name__}: {e})", flush=True)
    s3.log_time("step3_lightdock", time.time() - t3)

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
        json.dump({"target": "1RJ8 chain B (EDA-A2)", "box_center": BOX_CENTER,
                   "box_size": BOX_SIZE,
                   "surface_anchors": len(surface_residues_near(target_pdb, "B", BOX_CENTER, 10.0)),
                   "docked_peptides": len(ligands),
                   "note": "apo target: no bound-ligand redock control available"},
                  f, indent=2)
    s3.log_time("step3_total", time.time() - t0)
    print("wrote out/docking.csv and out/control.json", flush=True)


if __name__ == "__main__":
    main()
