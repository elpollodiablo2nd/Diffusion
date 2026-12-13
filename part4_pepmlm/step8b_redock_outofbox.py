"""Redock the peptides whose first conformer fell outside the box: re-embed with
retries, center on the box, redock with vina scoring."""
import concurrent.futures as cf
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step3_dock as s3

OUT = "out"
f = pd.read_csv(os.path.join(OUT, "docking_full.csv"))
miss = f[f.vina_best.isna()]
print("redocking", len(miss), flush=True)


def embed_centered(seq):
    for seed in (42, 7, 1234, 999):
        mol = Chem.MolFromSequence(seq)
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        if AllChem.EmbedMolecule(mol, params) != 0:
            continue
        AllChem.MMFFOptimizeMolecule(mol)
        conf = mol.GetConformer()
        c = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
        shift = np.array(s3.BOX_CENTER) - c.mean(0)
        for i in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, (p.x + shift[0], p.y + shift[1], p.z + shift[2]))
        return mol
    return None


def fix(row):
    pid, seq = row.peptide_id, row.sequence
    mol = embed_centered(seq)
    if mol is None:
        return pid, None
    pdb = f"out/dock/ligands_full/{pid}_ctr.pdb"
    Chem.MolToPDBFile(mol, pdb)
    m2 = Chem.MolFromPDBFile(pdb, removeHs=False, sanitize=False)
    Chem.SanitizeMol(m2)
    AllChem.ComputeGasteigerCharges(m2)
    lines = [l for l in open(pdb) if l.startswith("ATOM")]
    out = ["ROOT"]
    for atom, line in zip(m2.GetAtoms(), lines):
        q = atom.GetDoubleProp("_GasteigerCharge")
        el = line[76:78].strip() or atom.GetSymbol()
        out.append(f"HETATM{atom.GetIdx()+1:5d} {line[12:16]} UNL A   1    "
                   f"{float(line[30:38]):8.3f}{float(line[38:46]):8.3f}{float(line[46:54]):8.3f}"
                   f"  1.00  0.00    {q:6.3f} {el:>2s}")
    out += ["ENDROOT", "TORSDOF 0"]
    lig = f"out/dock/ligands_full/{pid}.pdbqt"
    open(lig, "w").write("\n".join(out) + "\n")
    log = f"out/dock/poses_full/{pid}_vina.log"
    if os.path.exists(log):
        os.remove(log)
    cx, cy, cz = s3.BOX_CENTER
    cmd = [os.path.join(s3.BIN, "smina"), "--receptor", "out/dock/receptor.pdbqt", "--ligand", lig,
           "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
           "--size_x", "44", "--size_y", "44", "--size_z", "44",
           "--exhaustiveness", "16", "--num_modes", "9", "--seed", "42", "--cpu", "1",
           "--scoring", "vina", "--out", f"out/dock/poses_full/{pid}_vina.pdbqt", "--log", log]
    subprocess.run(cmd, capture_output=True)
    best = None
    if os.path.exists(log):
        for line in open(log):
            parts = line.strip().split()
            if parts and parts[0].isdigit():
                best = float(parts[1])
                break
    return pid, best


with cf.ThreadPoolExecutor(max_workers=4) as ex:
    res = dict(ex.map(fix, [r for _, r in miss.iterrows()]))
ok = sum(v is not None for v in res.values())
print("redocked with score:", ok, "/", len(res), flush=True)
f.loc[f.vina_best.isna(), "vina_best"] = f[f.vina_best.isna()].peptide_id.map(res)
f.to_csv(os.path.join(OUT, "docking_full.csv"), index=False)
print("final scored:", f.vina_best.notna().sum(), "/", len(f))
