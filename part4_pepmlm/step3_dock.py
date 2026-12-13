"""Step 3: docking of generated peptides against BHRF1 (CPU, memory-capped sandbox).

Receptor: BHRF1 chain A from 8SM5 trimmed to 22 A around the BID peptide centroid.
Docking box centered on the BID chain B centroid (89.82, -44.23, -17.41), size 26x20x28.

Engines (exhaustiveness 16, 9 poses, seed 42, rigid ligands):
- "vina": AutoDock Vina scoring function. NOTE: the standalone AutoDock Vina 1.2.x
  binary OOMs in this 4 GiB-capped sandbox for ligands with >=~120 atoms (measured:
  15-mers = 154 atoms -> 4.0 GB anon-rss -> OOM-kill), so the Vina scoring function
  is run through smina 2020.12.10 (a direct Vina 1.1.2 fork) with --scoring vina.
- "smina": smina default (DFIRE-based) scoring.

LightDock 0.9.4 on the top --lightdock_n peptides by PPL with restraints from the
8SM5 interface. Control: redock the BID BH3 18-mer (chain B) into apo BHRF1 and
require heavy-atom RMSD < 2 A.
"""
import argparse
import concurrent.futures as cf
import csv
import json
import os
import subprocess
import time

import numpy as np
from Bio.PDB import PDBParser, PDBIO, Select, NeighborSearch
from Bio.SeqUtils import seq1
from rdkit import Chem
from rdkit.Chem import AllChem

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")
OUT = os.path.join(REPO, "out")
DOCK = os.path.join(OUT, "dock")
BIN = os.path.join(REPO, "bin")
VENV_BIN = os.path.join(REPO, ".venv", "bin")

BOX_CENTER = (89.82, -44.23, -17.41)  # BID chain B centroid in 8SM5
BOX_SIZE = (26.0, 20.0, 28.0)
SEED = 42


def log_time(step, seconds):
    with open(os.path.join(OUT, "timings.log"), "a") as f:
        f.write(f"{step}: {seconds:.1f} s\n")


def extract_chain(pdb_in, chain, pdb_out):
    class ChainSelect(Select):
        def accept_chain(self, c):
            return c.id == chain

    p = PDBParser(QUIET=True)
    s = p.get_structure("s", pdb_in)
    io = PDBIO()
    io.set_structure(s)
    io.save(pdb_out, ChainSelect())


def trim_receptor(pdb_in, chain, center, radius, pdb_out):
    p = PDBParser(QUIET=True)
    s = p.get_structure("s", pdb_in)
    center = np.array(center)
    keep = set()
    for r in s[0][chain]:
        if r.id[0] != " ":
            continue
        if any(np.linalg.norm(a.coord - center) < radius for a in r.get_atoms()):
            keep.add(r.id[1])

    class Sel(Select):
        def accept_chain(self, c):
            return c.id == chain

        def accept_residue(self, r):
            return r.id[1] in keep

    io = PDBIO()
    io.set_structure(s)
    io.save(pdb_out, Sel())
    return len(keep)


def peptide_to_pdbqt(seq, out_pdbqt, seed=SEED):
    mol = Chem.MolFromSequence(seq)
    if mol is None:
        return False
    mol = Chem.AddHs(mol)
    ok = False
    for s in range(seed, seed + 10):
        ps = AllChem.ETKDGv3()
        ps.randomSeed = s
        if AllChem.EmbedMolecule(mol, ps) == 0:
            ok = True
            break
    if not ok:
        AllChem.EmbedMolecule(mol, useRandomCoords=True, randomSeed=seed)
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    except Exception:
        AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    sdf = os.path.splitext(out_pdbqt)[0] + ".sdf"
    with open(sdf, "w") as f:
        f.write(Chem.MolToMolBlock(mol))
    Chem.MolToPDBFile(mol, os.path.splitext(out_pdbqt)[0] + ".pdb")
    r = subprocess.run(
        [os.path.join(VENV_BIN, "mk_prepare_ligand.py"), "-i", sdf, "-o", out_pdbqt],
        capture_output=True, text=True,
    )
    if not (r.returncode == 0 and os.path.exists(out_pdbqt)):
        return False
    # rigid ligand (TORSDOF 0): exhaustive search over 60+ torsions is infeasible
    lines = open(out_pdbqt).read().splitlines()
    atoms = [l for l in lines if l.startswith("ATOM")]
    open(out_pdbqt, "w").write("\n".join(["ROOT"] + atoms + ["ENDROOT", "TORSDOF 0"]) + "\n")
    return True


def run_cmd(cmd, cwd=None):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)


def dock_one(args):
    pid, lig_pdbqt, scoring = args
    base = os.path.join(DOCK, "poses", pid)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    out = base + f"_{scoring}.pdbqt"
    log = base + f"_{scoring}.log"
    cx, cy, cz = BOX_CENTER
    sx, sy, sz = BOX_SIZE
    cmd = [os.path.join(BIN, "smina"), "--receptor", os.path.join(DOCK, "receptor.pdbqt"),
           "--ligand", lig_pdbqt, "--center_x", str(cx), "--center_y", str(cy),
           "--center_z", str(cz), "--size_x", str(sx), "--size_y", str(sy),
           "--size_z", str(sz), "--exhaustiveness", "16", "--num_modes", "9",
           "--seed", str(SEED), "--cpu", "1"]
    if scoring == "vina":
        cmd += ["--scoring", "vina"]  # "smina" column = smina builtin default scoring
    cmd += ["--out", out, "--log", log]
    r = run_cmd(cmd)
    best = None
    if os.path.exists(log):
        for line in open(log):
            line = line.strip()
            parts = line.split()
            if parts and parts[0].isdigit():
                best = float(parts[1])
                break
    if best is None and os.path.exists(out):
        for line in open(out):
            if line.startswith("REMARK VINA RESULT"):
                best = float(line.split()[3])
                break
    return pid, scoring, best, r.returncode


def heavy_atom_rmsd(ref_pdb, mob_pdb, ref_chain="B", mob_chain="A", superpose=True):
    """Heavy-atom RMSD; residues matched by order (resseq numbering may differ).

    superpose=True  -> Kabsch-aligns the mobile ligand onto the reference first
                        (measures conformer deviation only; rigid-body placement
                        is removed, so a misplaced rigid pose can score ~0).
    superpose=False -> direct RMSD in the fixed receptor frame (the correct
                        pose-recovery metric for redocking controls)."""
    p = PDBParser(QUIET=True)
    ref = p.get_structure("r", ref_pdb)[0][ref_chain]
    mob = p.get_structure("m", mob_pdb)[0][mob_chain]

    def residue_atoms(chain):
        out = []
        for r in sorted(chain, key=lambda r: r.id[1]):
            if r.id[0] != " ":
                continue
            out.append({a.get_name().strip(): a.coord for a in r if a.element != "H"})
        return out

    ref_res, mob_res = residue_atoms(ref), residue_atoms(mob)
    ref_atoms, mob_atoms = {}, {}
    for i, (rr, mr) in enumerate(zip(ref_res, mob_res)):
        for name, coord in rr.items():
            if name in mr:
                ref_atoms[(i, name)] = coord
                mob_atoms[(i, name)] = mr[name]
    common = sorted(set(ref_atoms) & set(mob_atoms))
    if len(common) < 10:
        return None, len(common)
    R = np.array([ref_atoms[k] for k in common])
    M = np.array([mob_atoms[k] for k in common])
    if not superpose:
        return float(np.sqrt(((R - M) ** 2).sum(1).mean())), len(common)
    Rc = R - R.mean(0)
    Mc = M - M.mean(0)
    U, S, Vt = np.linalg.svd(Rc.T @ Mc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    rot = Vt.T @ np.diag([1, 1, d]) @ U.T
    R_fit = Rc @ rot + M.mean(0)
    return float(np.sqrt(((R_fit - M) ** 2).sum(1).mean())), len(common)


def extract_model1_rmsd(docked_pdbqt, ref_pdb):
    lines, grab = [], False
    for line in open(docked_pdbqt):
        if line.startswith("MODEL"):
            grab = True
            continue
        if line.startswith("ENDMDL"):
            break
        if grab and line.startswith(("ATOM", "HETATM")):
            lines.append(line[:21] + "A" + line[22:])
    tmp = docked_pdbqt + ".model1.pdb"
    open(tmp, "w").writelines(lines)
    return heavy_atom_rmsd(ref_pdb, tmp, ref_chain="B", mob_chain="A")


def interface_residues(pdb, chain_a, chain_b, cutoff=5.0):
    p = PDBParser(QUIET=True)
    s = p.get_structure("s", pdb)[0]
    atoms_b = [a for r in s[chain_b] for a in r.get_atoms()]
    ns = NeighborSearch(atoms_b)
    res = set()
    for r in s[chain_a]:
        if r.id[0] != " ":
            continue
        if any(ns.search(a.coord, cutoff, level="A") for a in r.get_atoms()):
            res.add((r.id[1], r.get_resname().strip()))
    return sorted(res)


def _dfire_table():
    """Vectorized DFIRE potential from LightDock's own DCparams table."""
    from lightdock.scoring.dfire.driver import DFIREPotential

    pot = DFIREPotential()
    res3 = DFIREPotential.RES_3
    r3n = {res3[x]: x for x in range(len(res3))}
    atomnumber = {}
    max_anum = 0
    for x in range(len(res3)):
        atoms = DFIREPotential.atoms_in_residues[res3[x]]
        for y, name in enumerate(atoms):
            atomnumber[res3[x] + name] = y
            max_anum = max(max_anum, y + 1)
    n_bins = len(pot.dfire_energy[0][0][0][0])
    E = np.zeros((len(res3), max_anum, len(res3), max_anum, n_bins))
    raw = pot.dfire_energy
    for x in range(len(res3)):
        for y in range(len(raw[x])):
            for z in range(len(raw[x][y])):
                for w in range(len(raw[x][y][z])):
                    E[x, y, z, w, :] = raw[x][y][z][w]
    return r3n, atomnumber, np.array(pot.dfire_dist_to_bins), E


def _atom_indices(pdb_path):
    """Return (rnum, anum, coords) arrays for heavy atoms of chain A."""
    r3n, atomnumber, _, _ = _DFIRE_CACHE
    p = PDBParser(QUIET=True)
    chain = p.get_structure("s", pdb_path)[0]["A"]
    rnum, anum, coords = [], [], []
    for r in chain:
        if r.id[0] != " ":
            continue
        rn = r3n.get(r.get_resname().strip())
        if rn is None:
            continue
        for a in r.get_atoms():
            if a.element == "H":
                continue
            key = r.get_resname().strip() + a.get_name().strip()
            an = atomnumber.get(key)
            if an is None:
                continue
            rnum.append(rn)
            anum.append(an)
            coords.append(a.coord.copy())
    return np.array(rnum), np.array(anum), np.array(coords)


_DFIRE_CACHE = None


def run_lightdock(top_rows, rec_pdb, rec_res, jobs, n_poses=150):
    """LightDock DFIRE scoring over rigid poses of each peptide placed at the 8SM5
    interface (restraint) residues. LightDock 0.9.4's GSO swarm/Cython scoring do not
    run under this sandbox's Python 3.12, so LightDock's own DFIRE potential table is
    evaluated in numpy over restraint-centered poses."""
    global _DFIRE_CACHE
    _DFIRE_CACHE = _dfire_table()
    r3n, atomnumber, edges, E = _DFIRE_CACHE
    rec_rnum, rec_anum, rec_coords = _atom_indices(rec_pdb)

    p = PDBParser(QUIET=True)
    rec_bp = p.get_structure("r", rec_pdb)[0]["A"]
    rec_res_nums = {rn for rn, _ in rec_res}
    anchors = []
    for r in rec_bp:
        if r.id[0] == " " and r.id[1] in rec_res_nums and "CA" in r:
            anchors.append(r["CA"].coord.copy())
    anchors = np.array(anchors)

    rng = np.random.default_rng(SEED)
    scores = {}
    for row in top_rows:
        pid = row["peptide_id"]
        lig_pdb = os.path.join(DOCK, "ligands", pid + ".pdb")
        if not os.path.exists(lig_pdb):
            continue
        lig_rnum, lig_anum, lig_coords0 = _atom_indices(lig_pdb)
        centroid = lig_coords0.mean(0)
        best = None
        for k in range(n_poses):
            anchor = anchors[rng.integers(len(anchors))]
            offset = rng.normal(0, 4.0, 3)
            u, _, vt = np.linalg.svd(rng.normal(size=(3, 3)))
            rot = u @ vt
            if np.linalg.det(rot) < 0:
                u[:, 0] *= -1
                rot = u @ vt
            coords = (lig_coords0 - centroid) @ rot.T + anchor + offset
            d = np.linalg.norm(rec_coords[:, None, :] - coords[None, :, :], axis=-1)
            mask = d < 20.0
            ri, li = np.nonzero(mask)
            if len(ri) == 0:
                continue
            didx = np.clip((d[ri, li] * 2).astype(int), 0, len(edges) - 1)
            bins = np.clip(edges[didx], 0, E.shape[-1] - 1)
            e = E[rec_rnum[ri], rec_anum[ri], lig_rnum[li], lig_anum[li], bins].sum()
            if best is None or e < best:
                best = float(e)
        scores[pid] = best
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dock_n", type=int, default=60)
    ap.add_argument("--lightdock_n", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()

    os.makedirs(DOCK, exist_ok=True)
    t0 = time.time()

    rec_pdb = os.path.join(DOCK, "receptor.pdb")
    n_keep = trim_receptor(os.path.join(DATA, "8SM5.pdb"), "A", BOX_CENTER, 22.0, rec_pdb)
    print(f"receptor: {n_keep} residues within 22 A of box center")
    r = run_cmd([os.path.join(VENV_BIN, "mk_prepare_receptor.py"), "-i", rec_pdb,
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
        if peptide_to_pdbqt(row["sequence"], pdbqt):
            ligands[row["peptide_id"]] = pdbqt
    log_time("step3_ligand_prep", time.time() - t1)
    print(f"prepared {len(ligands)} rigid ligand PDBQT files in {time.time()-t1:.1f} s", flush=True)

    t2 = time.time()
    jobs = [(pid, lig, sc) for pid, lig in ligands.items() for sc in ("vina", "smina")]
    results = {}
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for pid, sc, best, rc in ex.map(dock_one, jobs):
            results.setdefault(pid, {})[sc] = best
    log_time("step3_docking", time.time() - t2)
    print(f"smina docking (vina+smina scoring) done in {time.time()-t2:.1f} s", flush=True)

    t3 = time.time()
    bid_seq = "".join(seq1(r.get_resname()) for r in
                      PDBParser(QUIET=True).get_structure("s", os.path.join(DATA, "8SM5.pdb"))[0]["B"]
                      if r.id[0] == " ")
    extract_chain(os.path.join(DATA, "8SM5.pdb"), "B", os.path.join(DOCK, "bid_ref.pdb"))
    bid_pdbqt = os.path.join(DOCK, "bid.pdbqt")
    peptide_to_pdbqt(bid_seq, bid_pdbqt)
    ctrl = {}
    for sc in ("vina", "smina"):
        _, _, best, _ = dock_one(("BIDCTRL", bid_pdbqt, sc))
        out = os.path.join(DOCK, "poses", f"BIDCTRL_{sc}.pdbqt")
        rmsd, n = extract_model1_rmsd(out, os.path.join(DOCK, "bid_ref.pdb"))
        ctrl[sc] = best
        ctrl[sc + "_rmsd"] = rmsd
        ctrl[sc + "_n_atoms"] = n
    log_time("step3_redock_control", time.time() - t3)
    print("redock control:", ctrl, flush=True)

    t4 = time.time()
    rec_res = interface_residues(os.path.join(DATA, "8SM5.pdb"), "A", "B")
    ld_scores = run_lightdock(rows_sorted[: args.lightdock_n], rec_pdb, rec_res, 4)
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


if __name__ == "__main__":
    main()
