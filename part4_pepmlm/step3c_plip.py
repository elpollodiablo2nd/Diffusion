"""Interface contacts for the top-20 docked peptides (pose model 1 vs BHRF1).

PLIP requires OpenBabel python bindings (unavailable for py3.12 here), so contacts
are counted directly: heavy-atom pairs across chains within 4.5 A (PLIP's contact cutoff).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "out")
DOCK = os.path.join(OUT, "dock")

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, NeighborSearch


def build_complex(pid):
    rec = os.path.join(DOCK, "receptor.pdb")
    pose = os.path.join(DOCK, "poses", f"{pid}_vina.pdbqt")
    if not os.path.exists(pose):
        return None
    lines, grab = [], False
    for line in open(pose):
        if line.startswith("MODEL"):
            grab = True
            continue
        if line.startswith("ENDMDL"):
            break
        if grab and line.startswith(("ATOM", "HETATM")):
            lines.append(line[:21] + "B" + line[22:])
    rec_lines = [l for l in open(rec) if l.startswith("ATOM")]
    out = os.path.join(DOCK, "complexes", pid + ".pdb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.writelines(rec_lines)
        f.writelines(lines)
        f.write("END\n")
    return out


def count_contacts(pdb_path, cutoff=4.5):
    p = PDBParser(QUIET=True)
    s = p.get_structure("c", pdb_path)[0]
    a_atoms = [a for r in s["A"] for a in r.get_atoms() if a.element != "H"]
    b_atoms = [a for r in s["B"] for a in r.get_atoms() if a.element != "H"]
    ns = NeighborSearch(a_atoms)
    pairs = set()
    for b in b_atoms:
        for a in ns.search(b.coord, cutoff, level="A"):
            pairs.add((a.get_serial_number(), b.get_serial_number()))
    return len(pairs)


def main():
    raw = pd.read_csv(os.path.join(OUT, "peptides_raw.csv"))
    dock = pd.read_csv(os.path.join(OUT, "docking.csv"))
    df = raw.merge(dock[["peptide_id", "vina_best", "smina_best", "lightdock_best"]],
                   on="peptide_id", how="left")

    def rs(r):
        vals = [(r["ppl"] - df["ppl"].min()) / (df["ppl"].max() - df["ppl"].min() + 1e-9)]
        for c in ("vina_best", "smina_best", "lightdock_best"):
            v = r.get(c)
            if pd.notna(v):
                vals.append((v - df[c].min()) / (df[c].max() - df[c].min() + 1e-9))
        return float(np.mean(vals))

    df["cr"] = df.apply(lambda r: rs(r) if pd.notna(r.get("vina_best")) else 1.0, axis=1)
    top = df.sort_values("cr").head(20)

    rows = []
    for _, r in top.iterrows():
        pid = r["peptide_id"]
        cplx = build_complex(pid)
        n = count_contacts(cplx) if cplx else ""
        rows.append({"peptide_id": pid, "interface_contacts": n})
        print(pid, n, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "plip.csv"), index=False)
    print("wrote out/plip.csv")


if __name__ == "__main__":
    main()
