"""Step 11: full-spectrum H-2Kb run. Take 20 mid-ranked (PPL ranks 140-159) and
20 worst-ranked (281-300) peptides from the 300 generated, dock them (Vina), then
ColabFold+MSA all 40. Combined with the existing top 20 + test binder this gives a
60-point spectrum."""
import concurrent.futures as cf
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

REPO = "/workspace/github__elpollodiablo2nd__Diffusion"
OUT = os.path.join(REPO, "out_h2kb")
VVENV = os.path.join(REPO, ".venv")
DATA = os.path.join(REPO, "data_h2kb")
sys.path.insert(0, os.path.join(REPO, "part4_pepmlm"))
import step3_dock as s3
from step4_colabfold import parse_metrics
from Bio.PDB import PDBParser


def main():
    t0 = time.time()
    gen = pd.read_csv(os.path.join(OUT, "peptides_raw.csv")).sort_values("ppl").reset_index(drop=True)
    docked = pd.read_csv(os.path.join(OUT, "docking.csv"))
    already = set(docked.peptide_id)
    mid = gen.iloc[139:159]
    bad = gen.iloc[280:300]
    sel = pd.concat([mid, bad])
    sel = sel[~sel.peptide_id.isin(already)]
    print("to dock:", len(sel), flush=True)

    s = PDBParser(QUIET=True).get_structure("x", os.path.join(DATA, "2OI9.pdb"))[0]["Q"]
    center = np.array([a.coord for r in s if r.id[0] == " " for a in r]).mean(0)

    os.makedirs(os.path.join(OUT, "dock", "ligands"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "dock", "poses"), exist_ok=True)

    def dock_one(r):
        pid, seq = r["peptide_id"], r["sequence"]
        lig = os.path.join(OUT, "dock", "ligands", pid + ".pdbqt")
        if not os.path.exists(lig):
            s3.peptide_to_pdbqt(seq, lig)
        log = os.path.join(OUT, "dock", "poses", pid + "_vina.log")
        best = None
        if os.path.exists(log):
            for line in open(log):
                p = line.strip().split()
                if p and p[0].isdigit():
                    best = float(p[1]); break
        if best is None:
            cmd = [os.path.join(s3.BIN, "smina"), "--receptor", os.path.join(OUT, "dock", "receptor.pdbqt"),
                   "--ligand", lig, "--center_x", str(center[0]), "--center_y", str(center[1]),
                   "--center_z", str(center[2]), "--size_x", "30", "--size_y", "30", "--size_z", "30",
                   "--exhaustiveness", "16", "--num_modes", "9", "--seed", "42", "--cpu", "1",
                   "--scoring", "vina", "--out", os.path.join(OUT, "dock", "poses", pid + "_vina.pdbqt"),
                   "--log", log]
            subprocess.run(cmd, capture_output=True)
            for line in open(log):
                p = line.strip().split()
                if p and p[0].isdigit():
                    best = float(p[1]); break
        return {"peptide_id": pid, "sequence": seq, "ppl": r["ppl"], "vina_best": best}

    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(dock_one, [r for _, r in sel.iterrows()]))
    new = pd.DataFrame(rows)
    all_dock = pd.concat([docked, new]).drop_duplicates("peptide_id")
    all_dock.to_csv(os.path.join(OUT, "docking.csv"), index=False)
    print("docked total:", len(all_dock), flush=True)

    # ColabFold+MSA the 40 new ones
    target = "".join(l.strip() for l in open(os.path.join(DATA, "h2kb_chainA.fasta")) if not l.startswith(">"))
    os.makedirs(os.path.join(OUT, "cf_fasta"), exist_ok=True)
    cf_rows = []
    for i, (_, r) in enumerate(new.iterrows(), 1):
        pid, seq = r["peptide_id"], r["sequence"]
        fasta = os.path.join(OUT, "cf_fasta", f"{pid}.fasta")
        open(fasta, "w").write(f">{pid}\n{target}:{seq}\n")
        outdir = os.path.join(OUT, "cf_results", pid)
        done = os.path.join(outdir, f"{pid}.done.txt")
        if not os.path.exists(done):
            subprocess.run([os.path.join(VVENV, "bin", "colabfold_batch"), fasta, outdir,
                            "--model-type", "alphafold2_multimer_v3", "--num-recycle", "3",
                            "--num-models", "1", "--model-order", "2", "--compile-mode", "fast"],
                           capture_output=True)
        p, iptm, ipae = parse_metrics(outdir, pid, len(target))
        cf_rows.append({"peptide_id": pid, "sequence": seq, "vina_best": r["vina_best"],
                        "plddt": p, "iptm": iptm, "interface_pae": ipae})
        print(f"cf {i}/{len(new)} {pid} iptm={iptm}", flush=True)
    pd.DataFrame(cf_rows).to_csv(os.path.join(OUT, "colabfold_spectrum_new.csv"), index=False)
    # merged full spectrum
    old = pd.read_csv(os.path.join(OUT, "colabfold.csv"))
    full = pd.concat([old, pd.DataFrame(cf_rows)]).drop_duplicates("peptide_id")
    full = full.merge(all_dock[["peptide_id", "ppl"]], on="peptide_id", how="left")
    full.to_csv(os.path.join(OUT, "colabfold_full_spectrum.csv"), index=False)
    print(f"full spectrum: {len(full)} peptides; took {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
