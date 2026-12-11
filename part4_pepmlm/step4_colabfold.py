"""Step 4: complex validation of the top peptides with ColabFold (AF2-multimer, JAX CPU).

Runs colabfold_batch with model-type alphafold2_multimer_v3 on two-chain
FASTAs (BHRF1:peptide), single-sequence/minimal-MSA mode, 1 recycle, 1 model.
Collects mean pLDDT, ipTM and interface PAE per complex.
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")
OUT = os.path.join(REPO, "out")
VENV_BIN = os.path.join(REPO, ".venv", "bin")


def read_fasta(path):
    seq = []
    with open(path) as f:
        for line in f:
            if not line.startswith(">"):
                seq.append(line.strip())
    return "".join(seq)


def log_time(step, seconds):
    with open(os.path.join(OUT, "timings.log"), "a") as f:
        f.write(f"{step}: {seconds:.1f} s\n")


def iptm_from_pae(pae, chain_lens):
    """ipTM from PAE using the AlphaFold predicted-TM formula (PAE as expected distance error)."""
    import numpy as np
    pae = np.asarray(pae, dtype=float)
    L = pae.shape[0]
    asym = np.concatenate([np.full(l, k) for k, l in enumerate(chain_lens)])
    d0 = 1.24 * (max(L, 19) - 15) ** (1.0 / 3) - 1.8
    tm = 1.0 / (1.0 + (pae / d0) ** 2)
    mask = asym[:, None] != asym[None, :]
    tm = tm * mask
    w = mask.astype(float)
    per_alignment = (tm * w).sum(-1) / (w.sum(-1) + 1e-8)
    return float(per_alignment.max())


def parse_metrics(outdir, prefix, n_rec):
    import numpy as np
    plddt = iptm = ipae = None
    iptm_model = None
    for s in glob.glob(os.path.join(outdir, prefix + "*scores_rank_001*.json")):
        d = json.load(open(s))
        if "plddt" in d:
            plddt = float(np.mean(d["plddt"]))
        if "iptm" in d:
            iptm_model = float(d["iptm"])
        if "pae" in d and np.array(d["pae"]).shape[0] > n_rec:
            pae = np.array(d["pae"])
            L = pae.shape[0]
            n_lig = L - n_rec
            ipae = float((pae[:n_rec, n_rec:].mean() + pae[n_rec:, :n_rec].mean()) / 2)
            iptm = iptm_model if iptm_model is not None else iptm_from_pae(pae, [n_rec, n_lig])
        break
    return plddt, iptm, ipae


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    target = read_fasta(os.path.join(DATA, "P03182.fasta"))
    import pandas as pd
    raw = pd.read_csv(os.path.join(OUT, "peptides_raw.csv"))
    dock = pd.read_csv(os.path.join(OUT, "docking.csv"))
    df = raw.merge(dock[["peptide_id", "vina_best", "smina_best", "lightdock_best"]],
                   on="peptide_id", how="left")

    def rank_score(r):
        import numpy as np
        vals = []
        if pd.notna(r.get("ppl")):
            vals.append((r["ppl"] - df["ppl"].min()) / (df["ppl"].max() - df["ppl"].min() + 1e-9))
        for c in ("vina_best", "smina_best", "lightdock_best"):
            v = r.get(c)
            if pd.notna(v):
                vals.append((v - df[c].min()) / (df[c].max() - df[c].min() + 1e-9))
        return float(np.mean(vals)) if vals else 1.0

    df["combined_rank"] = df.apply(rank_score, axis=1)
    df = df.sort_values("combined_rank")
    top = [{"peptide_id": r["peptide_id"], "sequence": r["sequence"]}
           for _, r in df.head(args.top).iterrows()]

    fasta_dir = os.path.join(OUT, "cf_fasta")
    res_dir = os.path.join(OUT, "cf_results")
    os.makedirs(fasta_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    t0 = time.time()
    for row in top:
        pid = row["peptide_id"]
        fasta = os.path.join(fasta_dir, pid + ".fasta")
        with open(fasta, "w") as f:
            f.write(f">{pid}\n{target}:{row['sequence']}\n")
        outdir = os.path.join(res_dir, pid)
        os.makedirs(outdir, exist_ok=True)
        r = subprocess.run(
            [os.path.join(VENV_BIN, "colabfold_batch"), fasta, outdir,
             "--model-type", "alphafold2_multimer_v3", "--num-recycle", "3",
             "--num-models", "1", "--model-order", "2", "--compile-mode", "fast"],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            print(pid, "FAILED", r.stderr[-500:])
        else:
            print(pid, "done", flush=True)
    log_time("step4_colabfold", time.time() - t0)
    print(f"colabfold_batch done in {time.time()-t0:.1f} s")

    with open(os.path.join(OUT, "colabfold.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["peptide_id", "plddt", "iptm", "interface_pae"])
        for row in top:
            pid = row["peptide_id"]
            plddt, iptm, ipae = parse_metrics(os.path.join(res_dir, pid), pid, len(target))
            w.writerow([pid, plddt, iptm, ipae])
    print("wrote out/colabfold.csv")


if __name__ == "__main__":
    main()
