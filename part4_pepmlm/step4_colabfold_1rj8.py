"""Step 4 (1RJ8 / EDA-A2): ColabFold AF2-multimer validation of top 15-mers (JAX CPU).

Folds the top --top peptides by combined PPL+vina rank (out_1rj8/peptides.csv)
as two-chain FASTAs (EDA-A2 1RJ8 chain B sequence : peptide) with
colabfold_batch, model-type alphafold2_multimer_v3, single-sequence MSA mode
(no MSA server), 3 recycles, 1 model. Collects mean pLDDT, ipTM (from PAE via
the AlphaFold predicted-TM formula when the scores JSON lacks iptm) and
interface PAE per complex into out_1rj8/colabfold.csv.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")
OUT = os.path.join(REPO, "out_1rj8")
VENV_BIN = os.path.join(REPO, ".venv", "bin")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step4_colabfold import parse_metrics, read_fasta, log_time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    target = read_fasta(os.path.join(DATA, "EDA_A2_1rj8.fasta"))
    df = pd.read_csv(os.path.join(OUT, "peptides.csv")).sort_values("rank")
    top = df.head(args.top)
    print(f"validating top {len(top)} of {len(df)} ranked peptides, target {len(target)} aa")

    fasta_dir = os.path.join(OUT, "cf_fasta")
    res_dir = os.path.join(OUT, "cf_results")
    os.makedirs(fasta_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    t0 = time.time()
    for i, (_, row) in enumerate(top.iterrows(), 1):
        pid = row["peptide_id"]
        fasta = os.path.join(fasta_dir, pid + ".fasta")
        with open(fasta, "w") as f:
            f.write(f">{pid}\n{target}:{row['sequence']}\n")
        outdir = os.path.join(res_dir, pid)
        os.makedirs(outdir, exist_ok=True)
        r = subprocess.run(
            [os.path.join(VENV_BIN, "colabfold_batch"), fasta, outdir,
             "--model-type", "alphafold2_multimer_v3", "--num-recycle", "3",
             "--num-models", "1", "--model-order", "2",
             "--msa-mode", "single_sequence", "--rank", "multimer"],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            print(pid, "FAILED", r.stderr[-400:], flush=True)
        else:
            print(f"{i}/{len(top)} {pid} done", flush=True)
    log_time("step4_colabfold_1rj8", time.time() - t0)
    print(f"colabfold_batch done in {time.time()-t0:.1f} s")

    with open(os.path.join(OUT, "colabfold.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["peptide_id", "sequence", "plddt", "iptm", "interface_pae"])
        for _, row in top.iterrows():
            pid = row["peptide_id"]
            plddt, iptm, ipae = parse_metrics(os.path.join(res_dir, pid), pid, len(target))
            w.writerow([pid, row["sequence"], plddt, iptm, ipae])
            print(f"{pid} {row['sequence']} plddt={plddt} iptm={iptm} ipae={ipae}", flush=True)
    print("wrote out_1rj8/colabfold.csv")


if __name__ == "__main__":
    main()
