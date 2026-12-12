"""Step 9: take the top 20 peptides by Vina score from the full 300 docking sweep
(out/docking_full.csv) and fold each BHRF1:peptide complex with ColabFold
paper settings (UniRef30+Env MSA via API, 3 recycles, model 2 only, JAX CPU).
Writes out/colabfold_vina20.csv."""
import glob
import json
import os
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "out")
VVENV = os.path.join(REPO, ".venv")

from step4_colabfold import read_fasta, parse_metrics


def main():
    t0 = time.time()
    target = read_fasta(os.path.join(REPO, "data", "P03182.fasta"))
    fd = pd.read_csv(os.path.join(OUT, "docking_full.csv")).dropna(subset=["vina_best"])
    top = fd.nsmallest(20, "vina_best")
    os.makedirs(os.path.join(OUT, "cf_fasta_vina20"), exist_ok=True)
    rows = []
    for i, (_, r) in enumerate(top.iterrows(), 1):
        pid, seq = r["peptide_id"], r["sequence"]
        fasta = os.path.join(OUT, "cf_fasta_vina20", f"{pid}.fasta")
        open(fasta, "w").write(f">{pid}\n{target}:{seq}\n")
        outdir = os.path.join(OUT, "cf_results_vina20", pid)
        done = os.path.join(outdir, f"{pid}.done.txt")
        if not os.path.exists(done):
            cmd = [os.path.join(VVENV, "bin", "colabfold_batch"), fasta, outdir,
                   "--model-type", "alphafold2_multimer_v3", "--num-recycle", "3",
                   "--num-models", "1", "--model-order", "2", "--compile-mode", "fast"]
            r2 = subprocess.run(cmd, capture_output=True, text=True)
            if r2.returncode != 0:
                print(pid, "FAILED", r2.stderr[-300:], flush=True)
        p, iptm, ipae = parse_metrics(outdir, pid, len(target))
        rows.append({"vina_rank": i, "peptide_id": pid, "sequence": seq,
                     "vina_best": r["vina_best"], "plddt": p, "iptm": iptm, "interface_pae": ipae})
        print(f"{i}/20 {pid} vina={r['vina_best']:.1f} plddt={p} iptm={iptm} ipae={ipae}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "colabfold_vina20.csv"), index=False)
    hit = (df.iptm >= 0.8) & (df.interface_pae < 10) & (df.plddt >= 70)
    print(f"hits: {hit.sum()}/20 = {hit.mean()*100:.1f}%  (took {time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()
